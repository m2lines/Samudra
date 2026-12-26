# SPDX-FileCopyrightText: 2026 Samudra Authors
#
# SPDX-License-Identifier: Apache-2.0

r"""Q1 of the LSTM experiment: does recurrent memory help the residual 2→1 recipe?

Three arms share one network and one training run's settings (see README.md):

- ``control``: the residual 2→1 Samudra U-Net, as configured.
- ``mem``: the same network with a min-gated ConvGRU cell at each of the
  decoder's three coarsest skip merges (1/8, 1/4 and 1/2 resolution). The cells'
  hidden state rides in the rollout state from one call to the next, for the
  whole rollout.
- ``reset``: ``mem``'s network with its hidden state reset every call, so the
  cells add parameters but no memory.

Every cell's readout starts at zero, so at initialization all three arms compute
exactly what the control does. Training comes in two stages, the same for every
arm: ``base`` (``configs/train.yaml``, the control's recipe, from fresh weights)
and ``finetune`` (``configs/finetune.yaml``, from base weights given by
``--init-from``). An arm trained with memory from the start takes both stages;
one that fine-tunes from the control's base weights takes only the second. The
arms differ only in the cells and in whether their state carries.

A cell's state is a gated running average of values in [-1, 1], so it stays in
[-1, 1] however long the rollout runs. DLWP-HPX's ConvGRU state, by contrast,
had to be reset every day to keep it from exploding.

Run inside the experiment branch's environment, from the repository root::

    python experiments/lstm-vs-samudra2/memory.py train --stage base --arm mem \\
        -- --experiment.name=NAME ...
    python experiments/lstm-vs-samudra2/memory.py train --stage finetune --arm mem \\
        --init-from BASE/saved_nets/ema_ckpt.pt -- --experiment.name=NAME ...
    python experiments/lstm-vs-samudra2/memory.py forecast --arm mem \\
        --weights RUN/saved_nets/ema_ckpt.pt --out DIR -- --experiment.name=NAME ...

A forecast can take the EMA's weights from a periodic training checkpoint
(``--ema``, e.g. with ``ckpt_12.pt``), and can log each memory cell's state at
every call (``--state-stats FILE.csv``). A memory arm's weights can be run as
another arm: ``--arm reset`` with ``mem``'s weights runs its network with the
state zeroed every call.

Arguments after ``--`` override fields of the stage's config (the forecast
reads ``configs/finetune.yaml``), in the ``samudra train`` syntax. Training runs under ``torchrun`` for several GPUs.
"""

import argparse
import csv
import dataclasses
import json
import logging
import os
from collections.abc import Sequence
from pathlib import Path
from typing import Any, cast

import numpy as np
import torch
import torch.nn.functional as F
import torch.utils.checkpoint
from torch import nn

import samudra as sam
from samudra.constants import Boundary, Prognostic
from samudra.emulator import Emulator, RolloutState, migrate_checkpoint
from samudra.models.modules.blocks import (
    BilinearUpsample,
    CoreBlock,
    TransposedConvUpsample,
    ZonallyPeriodicBilinearUpsample,
)
from samudra.models.modules.unet_backbone import UNetBackbone
from samudra.models.samudra import Samudra
from samudra.utils.ctx import BatchGrid
from samudra.utils.device import autocast

logger = logging.getLogger(__name__)

HERE = Path(__file__).resolve().parent
STAGES = {
    "base": HERE / "configs" / "train.yaml",
    "finetune": HERE / "configs" / "finetune.yaml",
}
CONFIG = STAGES["finetune"]


@dataclasses.dataclass(frozen=True)
class Arm:
    cells: bool  # Whether the network has memory cells.
    carry: bool  # Whether their state carries from one call to the next.


ARMS = {
    "control": Arm(cells=False, carry=False),
    "mem": Arm(cells=True, carry=True),
    "reset": Arm(cells=True, carry=False),
}

# Hidden channels per cell, and how many decoder merges get one, coarsest first.
HIDDEN = 128
LEVELS = 3
# The update gate's starting bias: sigmoid(-3) ≈ 0.05, so a new state at first
# replaces about 5% of the old each call, a memory of roughly 20 calls (100
# days). This is the role of the LSTM's initial forget bias in NeuralHydrology.
GATE_BIAS = -3.0

_UPSAMPLES = (BilinearUpsample, TransposedConvUpsample, ZonallyPeriodicBilinearUpsample)


def _pad_globe(x: torch.Tensor, n: int = 1) -> torch.Tensor:
    """Pad periodically in longitude and with zeros in latitude."""
    x = F.pad(x, (n, n, 0, 0), mode="circular")
    return F.pad(x, (0, 0, n, n), mode="constant")


class MinConvGRU(nn.Module):
    """A min-gated convolutional GRU cell with a residual readout.

    The gate and the candidate depend only on the input features ``x``, not on
    the state (minGRU; Feng et al. 2024):

        z = sigmoid(conv(x)),  h' = (1 - z) h + z tanh(conv(x)),  x' = x + W h'

    ``h'`` is a convex combination of ``h`` and a value in [-1, 1], so a state
    that starts at zero stays in [-1, 1]. ``W``, a 1x1 convolution, starts at
    zero, so the cell starts as the identity on ``x``.
    """

    def __init__(self, channels: int, hidden: int) -> None:
        super().__init__()
        self.hidden = hidden
        self.gates = nn.Conv2d(channels, 2 * hidden, kernel_size=3)
        assert self.gates.bias is not None
        with torch.no_grad():
            self.gates.bias[:hidden].fill_(GATE_BIAS)
        self.readout = nn.Conv2d(hidden, channels, kernel_size=1)
        assert self.readout.bias is not None
        nn.init.zeros_(self.readout.weight)
        nn.init.zeros_(self.readout.bias)

    def forward(
        self, x: torch.Tensor, h: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        gate, candidate = self.gates(_pad_globe(x)).chunk(2, dim=1)
        z = torch.sigmoid(gate)
        h = (1 - z) * h + z * torch.tanh(candidate)
        return x + self.readout(h), h


class RecurrentEmulator(Emulator):
    """A configured Samudra emulator, with memory cells at its decoder's merges.

    The configured network keeps its own weights and names, so a checkpoint of
    the control loads into it; only ``cells.*`` are new. ``predict`` runs the
    network's own layers in order, as ``Samudra.forward`` and
    ``UNetBackbone.forward`` do, and passes the features through a cell right
    after each of the first ``LEVELS`` skip merges.
    """

    def __init__(self, configured: Emulator, *, carry: bool) -> None:
        network = configured.network
        if not isinstance(network, Samudra):
            raise TypeError(
                f"Memory cells go in a Samudra U-Net, not {type(network).__name__}"
            )
        super().__init__(
            network,
            out_channels=configured.out_channels,
            input_steps=configured.input_steps,
            target=configured.target,
        )
        unet = network.unet
        widths: list[int] = [b.out_channels for b in _down_blocks(unet)]
        if len(widths) < LEVELS:
            raise ValueError(f"The U-Net has {len(widths)} levels, fewer than {LEVELS}")
        # The j-th merge adds skip num_steps - 1 - j: the coarsest first.
        self.cells = nn.ModuleList(
            MinConvGRU(widths[unet.num_steps - 1 - j], HIDDEN) for j in range(LEVELS)
        )
        self.carry = carry
        self._shapes: dict[tuple[int, int], list[tuple[int, int]]] = {}

    def initial_memory(self, history: Prognostic) -> tuple[torch.Tensor, ...]:
        """Zero state for each cell, at its merge's resolution."""
        height, width = history.shape[-2:]
        shapes = self._merge_shapes((height, width))
        return tuple(
            history.new_zeros(len(history), HIDDEN, *shape) for shape in shapes
        )

    def start(self, history: Prognostic, ctx: BatchGrid) -> RolloutState:
        return RolloutState(history, self.initial_memory(history))

    def predict(
        self, state: RolloutState, forcing: Boundary, ctx: BatchGrid, **inputs: Any
    ) -> tuple[torch.Tensor, Any]:
        if inputs:
            raise TypeError(f"This emulator takes no step inputs, got {sorted(inputs)}")
        memory = state.memory if self.carry else self.initial_memory(state.history)
        output, updated = self._forward(state.history, forcing, ctx, memory)
        return output, (updated if self.carry else state.memory)

    def _forward(
        self,
        prognostic: Prognostic,
        boundary: Boundary,
        ctx: BatchGrid,
        memory: Sequence[torch.Tensor],
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, ...]]:
        """``Samudra.forward``, with the U-Net replaced by ``_unet``."""
        net = cast(Samudra, self.network)
        fts = torch.cat((prognostic, boundary), dim=1)
        with autocast(enabled=net.use_bfloat16, dtype=torch.bfloat16):
            if net.positional_params is not None:
                pos = net.positional_params.unsqueeze(0).expand(
                    fts.shape[0], -1, -1, -1
                )
                fts = torch.cat([fts, pos], dim=1)
            if net.add_3d_coordinates is not None:
                fts = net.add_3d_coordinates(fts, ctx.input_resolution_cpu)
            fts, updated = self._unet(net.unet, fts, memory)
            fts = F.pad(fts, (net.N_pad, net.N_pad, 0, 0), mode=net.pad)
            fts = F.pad(fts, (0, 0, net.N_pad, net.N_pad), mode="constant")
        return net.decoder(fts.to(torch.float32)), updated

    def _unet(
        self, unet: UNetBackbone, fts: torch.Tensor, memory: Sequence[torch.Tensor]
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, ...]]:
        """``UNetBackbone.forward``, with a cell after each of the first merges."""

        def run(module: nn.Module, *args: torch.Tensor) -> Any:
            if unet.checkpoint_all:
                return torch.utils.checkpoint.checkpoint(
                    module, *args, use_reentrant=False
                )
            return module(*args)

        skips: list[torch.Tensor] = [torch.zeros_like(fts)] * unet.num_steps
        updated: list[torch.Tensor] = []
        count = 0
        for layer in unet.layers:
            if isinstance(layer, nn.Conv2d):
                fts = _pad_globe(fts, unet.N_pad)
            fts = run(layer, fts)
            if count < unet.num_steps:
                if isinstance(layer, CoreBlock):
                    skips[count] = fts
                    count += 1
            elif isinstance(layer, _UPSAMPLES):
                skip = skips[2 * unet.num_steps - count - 1]
                pads = np.array(skip.shape[2:]) - np.array(fts.shape[2:])
                fts = F.pad(
                    fts,
                    [
                        pads[1] // 2,
                        pads[1] - pads[1] // 2,
                        pads[0] // 2,
                        pads[0] - pads[0] // 2,
                    ],
                )
                fts = fts + unet.drop_path(skip)
                merge = count - unet.num_steps
                if merge < len(self.cells):
                    fts, h = run(self.cells[merge], fts, memory[merge])
                    updated.append(h)
                count += 1
        return fts, tuple(updated)

    def _merge_shapes(self, grid: tuple[int, int]) -> list[tuple[int, int]]:
        """Each cell's spatial shape: its skip's, after that many downsamplings."""
        if grid not in self._shapes:
            unet = cast(Samudra, self.network).unet
            down = _downsampler(unet)
            probe = torch.zeros(1, 1, *grid)
            sizes = []
            for _ in range(unet.num_steps):
                sizes.append(tuple(probe.shape[-2:]))
                probe = down(probe)
            self._shapes[grid] = [
                cast(tuple[int, int], sizes[unet.num_steps - 1 - j])
                for j in range(len(self.cells))
            ]
        return self._shapes[grid]


def _down_blocks(unet: UNetBackbone) -> list[CoreBlock]:
    """The core blocks of the U-Net's descent, finest first."""
    return [layer for layer in unet.layers if isinstance(layer, CoreBlock)][
        : unet.num_steps
    ]


def _downsampler(unet: UNetBackbone) -> nn.Module:
    """The layer after the first core block, which halves the grid."""
    layers = list(unet.layers)
    return layers[layers.index(_down_blocks(unet)[0]) + 1]


def read_weights(
    path: str | os.PathLike, *, ema: bool = False
) -> dict[str, torch.Tensor]:
    """The emulator weights in a checkpoint, in this code's layout.

    With ``ema``, the trained parameters are the EMA's, from a training
    checkpoint that carries them (``ckpt_N.pt``), as ``ema_ckpt.pt`` holds them;
    buffers, which the EMA doesn't track, stay the model's.
    """
    checkpoint = migrate_checkpoint(
        torch.load(path, map_location="cpu", weights_only=False)
    )
    weights = dict(checkpoint["model"])
    if not ema:
        return weights
    averaged = checkpoint.get("ema", {}).get("ema_params")
    if not averaged:
        raise ValueError(f"{path} holds no EMA weights; is it a training checkpoint?")
    used = set()
    for key in weights:
        name = key.removeprefix("module.").replace(".", "")
        if name in averaged:
            weights[key] = averaged[name]
            used.add(name)
    if unused := set(averaged) - used:
        raise ValueError(f"{path}'s EMA has weights the model lacks: {sorted(unused)}")
    return weights


def load_weights(
    emulator: Emulator, path: str | os.PathLike, *, ema: bool = False
) -> None:
    """Load ``path`` into ``emulator``. The control's weights leave only new cells unset."""
    missing, unexpected = emulator.load_state_dict(
        read_weights(path, ema=ema), strict=False
    )
    stray = [k for k in missing if not k.startswith("cells.")]
    if unexpected or stray:
        raise ValueError(
            f"{path} doesn't fit this emulator: unexpected {unexpected}, missing {stray}"
        )
    if missing:
        logger.info("Loaded %s; %d new cell tensors start fresh", path, len(missing))


def emulator_for(arm: Arm, init_from: str | None, *, ema: bool = False):
    """The function ``Trainer.from_config`` calls to build this arm's emulator."""

    def build(configured: Emulator, data: sam.OceanData) -> Emulator:
        emulator = (
            RecurrentEmulator(configured, carry=arm.carry) if arm.cells else configured
        )
        if init_from is not None:
            load_weights(emulator, init_from, ema=ema)
        return emulator

    return build


STATE_STATS = (
    "cell",
    "call",
    "h_rms",
    "h_mean",
    "h_saturated",
    "dh_rms",
    "gate_mean",
    "readout_rms",
    "features_rms",
)


def record_state_stats(model: nn.Module) -> list[dict[str, float]]:
    """Log each memory cell's state at every call, into the returned list.

    Per cell and call: the state's RMS and mean, the share of it beyond ±0.95,
    the RMS change from the state it got, the mean update gate, and the RMS of
    what the readout adds to the features beside the features' own RMS.
    """
    rows: list[dict[str, float]] = []
    cells = [m for m in model.modules() if isinstance(m, MinConvGRU)]
    if not cells:
        raise ValueError("This emulator has no memory cells to log")
    calls = [0] * len(cells)

    def rms(t: torch.Tensor) -> float:
        return t.float().pow(2).mean().sqrt().item()

    for i, cell in enumerate(cells):

        def hook(module: nn.Module, args: Any, output: Any, i: int = i) -> None:
            x, h_in = args
            x_out, h = output
            with torch.no_grad():
                gate, _ = cast(MinConvGRU, module).gates(_pad_globe(x)).chunk(2, dim=1)
                rows.append(
                    {
                        "cell": i,
                        "call": calls[i],
                        "h_rms": rms(h),
                        "h_mean": h.float().mean().item(),
                        "h_saturated": (h.abs() > 0.95).float().mean().item(),
                        "dh_rms": rms(h - h_in),
                        "gate_mean": torch.sigmoid(gate.float()).mean().item(),
                        "readout_rms": rms(x_out - x),
                        "features_rms": rms(x),
                    }
                )
            calls[i] += 1

        cell.register_forward_hook(hook)
    return rows


def train(
    arm_name: str,
    init_from: str | None,
    overrides: list[str],
    config: Path = CONFIG,
) -> None:
    arm = ARMS[arm_name]
    trainer = sam.Trainer.from_yaml(
        config, overrides, emulator=emulator_for(arm, init_from)
    )
    trainer.fit()
    if torch.cuda.is_available():
        peak = torch.cuda.max_memory_allocated() / 2**30
        logger.info("Peak GPU memory on %s: %.1f GiB", trainer.device, peak)


def forecast(
    arm_name: str,
    weights: str,
    out: Path,
    steps: int | None,
    overrides: list[str],
    config: Path = CONFIG,
    *,
    ema: bool = False,
    state_stats: Path | None = None,
) -> None:
    """The free-running forecast through the config's inference window."""
    rows = run_forecast(
        emulator_for(ARMS[arm_name], weights, ema=ema),
        out,
        steps,
        overrides,
        config,
        attrs={"arm": arm_name, "weights": str(weights), "ema": int(ema)},
        observe=record_state_stats if state_stats is not None else None,
    )
    if state_stats is not None:
        write_records(state_stats, rows, STATE_STATS)


def run_forecast(
    build: Any,
    out: Path,
    steps: int | None,
    overrides: list[str],
    config: Path,
    *,
    attrs: dict[str, Any],
    observe: Any = None,
) -> list[dict[str, float]]:
    """Forecast through the config's inference window with the emulator ``build`` makes.

    ``observe(model)``, if given, may return a list that the rollout fills
    (``record_state_stats``'s); it is returned.
    """
    from samudra.config import TrainConfig
    from samudra.utils.multiton import MultitonScope

    cfg = TrainConfig.from_yaml_and_cli([str(config), *overrides])
    if any(source.inference_time is None for source in cfg.data.sources):
        raise ValueError("The config has no inference window to forecast through")
    # Forecasts run through the data's validation split, so make that split the
    # inference window. A forecast is one process on one device: the auto
    # backend would try distributed mode wherever RANK is set, as it is in a
    # Beta job. The config is frozen, so this builds a changed copy.
    sources = [
        source.model_copy(update={"val_time": source.inference_time})
        for source in cfg.data.sources
    ]
    cfg = cfg.model_copy(
        update={
            "data": cfg.data.model_copy(update={"sources": sources}),
            "backend": "cuda" if torch.cuda.is_available() else "cpu",
        }
    )
    with MultitonScope():
        trainer = sam.Trainer.from_config(cfg, emulator=build)
        rows = observe(trainer.model) if observe else []
        dataset = trainer.data.validation_rollout()
        steps = steps or len(dataset) * dataset.output_steps
        rollout = trainer.model.forecast(trainer.data, steps=steps)
    rollout.attrs.update(attrs)
    out.mkdir(parents=True, exist_ok=True)
    rollout.to_zarr(out / "predictions.zarr", mode="w-")
    logger.info("Wrote %d steps to %s", rollout.sizes["time"], out / "predictions.zarr")
    return rows


def write_records(
    path: Path, rows: list[dict[str, float]], fields: Sequence[str]
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(fields))
        writer.writeheader()
        writer.writerows(rows)
    logger.info("Wrote %d state records to %s", len(rows), path)


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    t = commands.add_parser("train")
    t.add_argument("--stage", choices=STAGES, required=True)
    t.add_argument("--arm", choices=ARMS, required=True)
    t.add_argument("--init-from", help="Checkpoint whose weights the arm starts from")
    f = commands.add_parser("forecast")
    f.add_argument("--arm", choices=ARMS, required=True)
    f.add_argument("--weights", required=True, help="The arm's EMA checkpoint")
    f.add_argument("--out", type=Path, required=True)
    f.add_argument("--steps", type=int, help="Default: the whole inference window")
    f.add_argument(
        "--ema",
        action="store_true",
        help="Take the EMA's weights from a training checkpoint (ckpt_N.pt)",
    )
    f.add_argument(
        "--state-stats",
        type=Path,
        help="CSV to log each memory cell's state to, at every call",
    )
    args, overrides = parser.parse_known_args()
    overrides = [o for o in overrides if o != "--"]
    record = {
        "command": args.command,
        "stage": getattr(args, "stage", None),
        "arm": args.arm,
        "commit": os.environ.get("CODE_COMMIT"),
    }
    logger.info("Experiment: %s", json.dumps(record))
    if args.command == "train":
        # A fine-tune starts from base weights; a base run starts fresh.
        if (args.stage == "finetune") != (args.init_from is not None):
            parser.error("--init-from is required for --stage finetune, and only there")
        train(args.arm, args.init_from, overrides, config=STAGES[args.stage])
    else:
        forecast(
            args.arm,
            args.weights,
            args.out,
            args.steps,
            overrides,
            ema=args.ema,
            state_stats=args.state_stats,
        )


if __name__ == "__main__":
    main()
