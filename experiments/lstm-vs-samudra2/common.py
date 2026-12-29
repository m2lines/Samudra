# SPDX-FileCopyrightText: 2026 Samudra Authors
#
# SPDX-License-Identifier: Apache-2.0

"""What the experiment's plugins share: the emulator every arm runs, the model
config that builds it, and the forecast.

Each plugin (memory.py, backbone.py, samudra_latent.py) defines networks,
plain modules that compute one call, and registers a model type whose
``build_network`` composes them. None defines an emulator: every arm is a
``Recurrent`` emulator around its network, built by ``RecurrentConfig``. The
arms of a question differ only in their model's fields, such as ``carry``,
whether memory carries from call to call. Training runs through ``samudra
train``; ``forecast.py`` runs a trained arm from its run's saved config.
"""

import csv
import logging
import os
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, ClassVar

import torch
from pydantic import Field
from torch import nn

import samudra as sam
from samudra.config import BaseModelConfig, TrainConfig
from samudra.constants import Boundary
from samudra.data import OceanData
from samudra.emulator import Emulator, RolloutState, migrate_checkpoint
from samudra.utils.ctx import BatchGrid
from samudra.utils.ema import ema_parameter_name

logger = logging.getLogger(__name__)

# Periodic in longitude, zeros in latitude, as the control pads.
PAD = sam.models.GlobePadding("circular")

# What a forecast calls after each step, if anything (``Emulator.forecast``).
OnStep = Callable[[sam.ForecastStep], None]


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
    ``configured``'s, the emulator the stock build made.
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


class RecurrentConfig(BaseModelConfig):
    """A model whose network carries memory: the stock build's emulator,
    around ``build_network``'s network, made ``Recurrent``.

    Not registered itself. Each plugin's model subclasses it, with the config
    whose network it extends (``SamudraConfig``) or ``BaseModelConfig``.
    """

    carry: bool = Field(
        default=True,
        description="Whether the network's memory carries from call to call.",
    )
    init_from: str | None = Field(
        default=None,
        description=(
            "A checkpoint whose weights the emulator starts from, for a "
            "fine-tune from base weights. A model may take weights of another "
            "layout (see warm_start)."
        ),
    )
    # The columns of the CSV that ``observe`` fills in a forecast.
    STATE_FIELDS: ClassVar[tuple[str, ...]] = ()

    def build(self, data: OceanData) -> Emulator:
        emulator = Recurrent(
            (configured := super().build(data)).network, configured, carry=self.carry
        )
        if self.init_from is not None:
            self.warm_start(emulator, read_weights(self.init_from))
            logger.info("Started %s from %s", self.type, self.init_from)
        n = sum(p.numel() for p in emulator.parameters())
        logger.info("%s: %.1fM parameters", self.type, n / 1e6)
        return emulator

    def warm_start(self, emulator: Emulator, weights: dict[str, torch.Tensor]) -> None:
        """Load ``weights`` into a freshly built ``emulator``; they must fit."""
        emulator.load_state_dict(weights)

    def observe(
        self, emulator: Emulator, rows: list[dict[str, float]]
    ) -> OnStep | None:
        """Watch a forecast's state into ``rows``: hook ``emulator``, return an
        ``on_step``, or both.
        """
        raise ValueError(f"A {self.type} model has no state to log")


def read_weights(path: str | os.PathLike) -> dict[str, torch.Tensor]:
    """The emulator weights in a checkpoint, in this code's layout."""
    checkpoint = migrate_checkpoint(
        torch.load(path, map_location="cpu", weights_only=False)
    )
    return dict(checkpoint["model"])


def _forecast_weights(model: Emulator, path: str, *, ema: bool) -> dict[str, Any]:
    """``path``'s weights for ``model``; with ``ema``, the trained parameters
    from the EMA a training checkpoint (``ckpt_N.pt``) carries, as
    ``ema_ckpt.pt`` holds them.
    """
    saved = migrate_checkpoint(torch.load(path, map_location="cpu", weights_only=False))
    weights = dict(saved["model"])
    if not ema:
        return weights
    averaged = (saved.get("ema") or {}).get("ema_params")
    if not averaged:
        raise ValueError(f"{path} carries no EMA weights; only training checkpoints do")
    names = {ema_parameter_name(key): key for key, _ in model.named_parameters()}
    if missing := set(names) - set(averaged):
        raise ValueError(f"{path}'s EMA lacks {sorted(missing)}")
    for name, key in names.items():
        weights[key] = averaged[name]
    return weights


def _data(cfg: TrainConfig) -> OceanData:
    """The config's data, with the held-out inference window."""
    assert isinstance(cfg.data_stride, list)
    return OceanData(
        cfg.data.build(
            data_root=cfg.experiment.resolved_data_root, include_inference=True
        ),
        cfg.data.loading,
        input_steps=cfg.data.input_steps,
        output_steps=cfg.data.output_steps,
        strides=cfg.data_stride,
        normalize_before_mask=cfg.data.normalize_before_mask,
        masked_fill_value=cfg.data.masked_fill_value,
    )


def run_forecast(
    config: Path,
    weights: str,
    out: Path,
    steps: int | None,
    overrides: Sequence[str] = (),
    *,
    ema: bool = False,
    state_stats: Path | None = None,
) -> None:
    """Forecast through the inference window with the model ``config``
    describes (a run's saved ``config.yaml``), from ``weights``, into
    ``out/predictions.zarr``.

    With ``state_stats``, the model's ``observe`` logs its state there.
    """
    import dask

    from samudra.utils.multiton import MultitonScope

    cfg = TrainConfig.from_yaml_and_cli([str(config), *overrides])
    model_cfg = cfg.model
    if "init_from" in type(model_cfg).model_fields:
        # The weights come from the checkpoint, not the run's starting point.
        model_cfg = model_cfg.model_copy(update={"init_from": None})
    if state_stats is not None and not isinstance(model_cfg, RecurrentConfig):
        raise ValueError(f"A {model_cfg.type} model has no state to log")
    # As samudra train reads the data and picks cuDNN's algorithms: every
    # earlier forecast of this experiment ran inside a trainer, and with
    # PyTorch's default TF32 convolutions another algorithm moves a forecast by
    # a few hundredths of a std in 8 steps.
    dask.config.set(scheduler="synchronous")
    torch.backends.cudnn.benchmark = True
    rows: list[dict[str, float]] = []
    with MultitonScope():
        data = _data(cfg)
        model = model_cfg.build(data)
        model.load_state_dict(_forecast_weights(model, weights, ema=ema))
        model.to("cuda" if torch.cuda.is_available() else "cpu")
        on_step = None
        if state_stats is not None:
            assert isinstance(model_cfg, RecurrentConfig)
            on_step = model_cfg.observe(model, rows)
        dataset = data.rollout("inference")
        steps = steps or len(dataset) * dataset.output_steps
        rollout = model.forecast(data, steps, split="inference", on_step=on_step)
    rollout.attrs.update(
        model=model_cfg.type, config=str(config), weights=str(weights), ema=int(ema)
    )
    out.mkdir(parents=True, exist_ok=True)
    rollout.to_zarr(out / "predictions.zarr", mode="w-")
    logger.info("Wrote %d steps to %s", rollout.sizes["time"], out / "predictions.zarr")
    if state_stats is not None:
        assert isinstance(model_cfg, RecurrentConfig)
        _write_records(state_stats, rows, model_cfg.STATE_FIELDS)


def _write_records(
    path: Path, rows: list[dict[str, float]], fields: Sequence[str]
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(fields))
        writer.writeheader()
        writer.writerows(rows)
    logger.info("Wrote %d state records to %s", len(rows), path)
