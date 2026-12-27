# SPDX-FileCopyrightText: 2026 Samudra Authors
#
# SPDX-License-Identifier: Apache-2.0

"""What the experiment's scripts share: the emulator every arm runs, the
stages, the command line, training, and the forecast.

Each script (memory.py, backbone.py, samudra_latent.py) defines networks:
plain modules that compute one call. None defines an emulator. Every arm is a
``Recurrent`` emulator around one of those networks, composed in the script's
``build``; the arms of a question differ only in the network's parts and in
whether memory carries from call to call. Python puts a script's directory on
its import path, so the scripts ``import common``.
"""

import argparse
import csv
import json
import logging
import os
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import torch
from torch import nn

import samudra as sam
from samudra.constants import Boundary
from samudra.emulator import Emulator, RolloutState, migrate_checkpoint
from samudra.utils.ctx import BatchGrid

logger = logging.getLogger(__name__)

HERE = Path(__file__).resolve().parent
STAGES = {
    "base": HERE / "configs" / "train.yaml",
    "finetune": HERE / "configs" / "finetune.yaml",
}
# A forecast reads the fine-tune's config.
CONFIG = STAGES["finetune"]

# Periodic in longitude, zeros in latitude, as the control pads.
PAD = sam.models.GlobePadding("circular")

# What a forecast calls after each step, if anything (``Emulator.forecast``).
OnStep = Callable[[sam.ForecastStep], None]
# Called with a forecast's loaded emulator and the rows of its ``--state-stats``
# CSV; it may hook the emulator to fill the rows, return an ``OnStep`` that
# does, or both.
Observe = Callable[[Emulator, list[dict[str, float]]], OnStep | None]


class Recurrent(Emulator):
    """An emulator whose network carries memory from one call to the next.

    The network is any module called as ``network(prognostic, boundary, ctx,
    memory)`` that returns ``(output, memory)``. With ``memory=None`` it starts
    fresh from the call's inputs. What memory holds is the network's business:
    a tensor or a tuple of them, so a rollout can detach it.

    The emulator owns memory's lifetime. A rollout starts with none, and
    ``carry`` says whether each call's memory goes on to the next. Without it,
    every call starts fresh, so the network computes from the newest history
    alone, as a Markovian emulator does. The target and the land mask are
    ``configured``'s, the emulator the config built.
    """

    def __init__(self, network: nn.Module, configured: Emulator, *, carry: bool):
        super().__init__(
            network,
            out_channels=configured.out_channels,
            input_steps=configured.input_steps,
            target=configured.target,
        )
        self.carry = carry

    def predict(
        self, state: RolloutState, forcing: Boundary, ctx: BatchGrid, **inputs: Any
    ) -> tuple[torch.Tensor, Any]:
        if inputs:
            raise TypeError(f"This emulator takes no step inputs, got {sorted(inputs)}")
        memory = state.memory if self.carry else None
        output, memory = self.network(state.history, forcing, ctx, memory)
        return output, (memory if self.carry else None)


def read_weights(path: str | os.PathLike) -> dict[str, torch.Tensor]:
    """The emulator weights in a checkpoint, in this code's layout."""
    checkpoint = migrate_checkpoint(
        torch.load(path, map_location="cpu", weights_only=False)
    )
    return dict(checkpoint["model"])


def fit(config: Path, overrides: list[str], **replace: Any) -> None:
    """Train as ``samudra train`` does, with ``replace``'s parts swapped in."""
    trainer = sam.Trainer.from_yaml(config, overrides, **replace)
    trainer.fit()
    if torch.cuda.is_available():
        peak = torch.cuda.max_memory_allocated() / 2**30
        logger.info("Peak GPU memory on %s: %.1f GiB", trainer.device, peak)


def run_forecast(
    build: Any,
    arm: str,
    weights: str,
    out: Path,
    steps: int | None,
    overrides: list[str],
    config: Path,
    *,
    ema: bool = False,
    state_stats: Path | None = None,
    observe: Observe | None = None,
    fields: Sequence[str] = (),
) -> None:
    """Forecast through the config's inference window with ``arm``'s
    emulator, which ``build`` makes, from ``weights``, into
    ``out/predictions.zarr``.

    With ``state_stats``, ``observe`` fills that CSV's rows, whose columns
    are ``fields``; without it, ``observe`` isn't called.
    """
    import dask

    from samudra.config import TrainConfig
    from samudra.train import build_data, load_emulator
    from samudra.utils.multiton import MultitonScope

    if state_stats is not None and observe is None:
        raise ValueError("This emulator has no state to log")
    cfg = TrainConfig.from_yaml_and_cli([str(config), *overrides])
    # As samudra train reads the data and picks cuDNN's algorithms: every
    # earlier forecast of this experiment ran inside a trainer, and with
    # PyTorch's default TF32 convolutions another algorithm moves a forecast by
    # a few hundredths of a std in 8 steps.
    dask.config.set(scheduler="synchronous")
    torch.backends.cudnn.benchmark = True
    rows: list[dict[str, float]] = []
    with MultitonScope():
        data = build_data(cfg, include_inference=True)
        model = load_emulator(cfg, data, weights, emulator=build, ema=ema)
        model.to("cuda" if torch.cuda.is_available() else "cpu")
        on_step = observe(model, rows) if observe and state_stats else None
        dataset = data.rollout("inference")
        steps = steps or len(dataset) * dataset.output_steps
        rollout = model.forecast(data, steps, split="inference", on_step=on_step)
    rollout.attrs.update(arm=arm, weights=str(weights), ema=int(ema))
    out.mkdir(parents=True, exist_ok=True)
    rollout.to_zarr(out / "predictions.zarr", mode="w-")
    logger.info("Wrote %d steps to %s", rollout.sizes["time"], out / "predictions.zarr")
    if state_stats is not None:
        _write_records(state_stats, rows, fields)


def _write_records(
    path: Path, rows: list[dict[str, float]], fields: Sequence[str]
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(fields))
        writer.writeheader()
        writer.writerows(rows)
    logger.info("Wrote %d state records to %s", len(rows), path)


def parser(
    doc: str, arms: Sequence[str], state_stats: str
) -> tuple[argparse.ArgumentParser, Any]:
    """The ``train`` and ``forecast`` commands every script takes, and the
    subparsers, for a script to add its own. ``state_stats`` describes what
    a forecast's ``--state-stats`` CSV logs.
    """
    parser = argparse.ArgumentParser(description=doc.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    t = commands.add_parser("train")
    t.add_argument("--stage", choices=STAGES, required=True)
    t.add_argument("--arm", choices=arms, required=True)
    t.add_argument("--init-from", help="Checkpoint whose weights the arm starts from")
    f = commands.add_parser("forecast")
    f.add_argument("--arm", choices=arms, required=True)
    f.add_argument("--weights", required=True, help="The arm's EMA checkpoint")
    f.add_argument("--out", type=Path, required=True)
    f.add_argument("--steps", type=int, help="Default: the whole inference window")
    f.add_argument(
        "--ema",
        action="store_true",
        help="Take the EMA's weights from a training checkpoint (ckpt_N.pt)",
    )
    f.add_argument(
        "--state-stats", type=Path, help=f"CSV to log {state_stats} to, at every call"
    )
    return parser, commands


def parse(parser: argparse.ArgumentParser) -> tuple[argparse.Namespace, list[str]]:
    """The command line's arguments, and the config overrides after ``--``.

    Logs what runs, with the commit, so a run's log records it.
    """
    logging.basicConfig(level=logging.INFO)
    args, overrides = parser.parse_known_args()
    overrides = [o for o in overrides if o != "--"]
    # A fine-tune starts from base weights; a base run starts fresh.
    if args.command == "train" and (
        (args.stage == "finetune") != (args.init_from is not None)
    ):
        parser.error("--init-from is required for --stage finetune, and only there")
    record = {
        "command": args.command,
        "stage": getattr(args, "stage", None),
        "arm": getattr(args, "arm", None),
        "commit": os.environ.get("CODE_COMMIT"),
    }
    logger.info("Experiment: %s", json.dumps(record))
    return args, overrides
