# SPDX-FileCopyrightText: 2027 Samudra Authors
# SPDX-License-Identifier: Apache-2.0
"""Observation training on Samudra's public API: the six-hour LLC + observation task.

This is the first runnable step of porting ``samudra.observations`` to the library
(the paper port in ``obs_task.py`` was written before the API existed). It
reproduces the latest six-hour recipe, on ``experiment/llc-obs-multistep-finetune``
(3951a48a5), which grew out of #1037: a learned initializer infers two full ocean
states from 29 six-hour frames of sea surface temperature and height, where they
were seen, plus ERA5 forcing; the evolution network then steps those states
forward six hours at a time. Coarsened LLC4320 windows are scored on every field
at every step; observation windows are scored on SST and SSH once a day, at
midnight, the only times the daily products exist.

The recipe's parts, each a setting here as there:

- the evolution network predicts whole states, or increments in units of each
  channel's typical six-hour change (``model.residual: increment_rms``, the
  library's ``Increments`` target);
- forecast errors are compared in normalized state units, or in the increments'
  units (``forecast_loss_units``);
- replay: some examples of each update continue a trajectory from the model's own
  stored states, the next training window on, up to 21 days out;
- the training window may be any whole number of days (multi-step fine-tuning
  lengthens it stage by stage); validation always scores three days;
- a run may start from another run's averaged (EMA) weights, and may end with a
  post-training phase that changes the source mix, cools the learning rate and
  restarts the EMA.

The pieces, in the order the file defines them:

- the networks, reused from ``samudra.models.surface_initialized`` with a
  configurable history and tasks;
- ``ObsContext``, a ``sam.StepContext`` extension carrying the batch's task and
  each channel's wet-area weights;
- ``ObservationEmulator``, a ``sam.Emulator`` whose network is the evolution
  network and which owns the initializer that makes a rollout's first state;
- ``SnapshotBatch`` and ``ReplaySlot``, the data's own ``TrainBatch`` types;
- ``SnapshotEvidence``, the objective, written from the rollout recipe
  (``docs/concepts/rollout-recipe.md``), which also keeps the replay pools;
- ``SnapshotArchive`` and ``SnapshotData``, which read the prepared archive and
  hand the trainer a stage's loaders;
- callbacks for validation, the post-training phase and logs;
- ``build_trainer`` and ``main``, which assemble a ``sam.Trainer``.

Run it as ``python train_obs.py config.yaml``, under ``torchrun`` for several
GPUs; ``configs/six-hour/`` has the base recipe, a fine-tune stage and a short
debug run. ``export_reference.py`` writes a checkpoint the reference's 30-day
scoring reads. ``check_m0.py`` compares its loss
with the reference code's on one checkpoint and a few windows.
"""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import functools
import hashlib
import io
import json
import logging
import math
import os
import time
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path
from typing import Any, ClassVar, Literal

import numpy as np
import pandas as pd
import pydantic
import torch
import xarray as xr
import yaml
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint

import samudra as sam
from samudra.backend import init_train_backend
from samudra.callbacks import Checkpoint
from samudra.config import DistributedConfig, UNetBackboneConfig
from samudra.config_base import BaseConfig
from samudra.models.surface_initialized import Evolution, HistoryInitializer, make_unet
from samudra.objective import TrainBatchOutput, Window
from samudra.observations.archive import context_planes
from samudra.observations.constants import (
    CONTEXT_CHANNELS,
    FORECAST_STEPS,
    MODEL_VARIABLES,
    OBSERVATION_FORCING_CHANNELS,
    STATE_HISTORY_STEPS,
    SURFACE_NAMES,
)
from samudra.observations.losses import structured_visibility
from samudra.observations.model_data import normalize_physical_fields
from samudra.observations.replay import ReplayEntry, ReplayPool
from samudra.utils.data import CanonicalReadRequest, LoadStats, XarrayCanonicalReader
from samudra.utils.train import CheckpointPaths

logger = logging.getLogger(__name__)

Source = Literal["llc", "obs"]
SOURCES: tuple[Source, ...] = ("llc", "obs")
TASK: dict[Source, str] = {"llc": "llc", "obs": "observation"}
LLC_LEVELS = 51
LLC_STATE_NAMES = tuple(
    f"{variable}_{level}" for variable in MODEL_VARIABLES for level in range(LLC_LEVELS)
) + ("zos",)
# ERA5's eight fields, in the order the preparation wrote them. Only their count
# reaches the networks; the names label the forcing channels.
ERA5_NAMES = tuple(f"era5_{i}" for i in range(OBSERVATION_FORCING_CHANNELS))
ARCHIVE_VERSION = "llc-obs-six-hour-v1"
VALIDATION_STEPS = 12  # In-training validation scores 24, 48 and 72 h.
# Replay continues a trajectory by whole training windows, while the window's
# start stays below this many steps (the reference's monthly horizon, reused).
REPLAY_HORIZON = FORECAST_STEPS


# ---------------------------------------------------------------------------
# Networks
# ---------------------------------------------------------------------------


def identity_adapters(channels: int, tasks: Sequence[str]) -> nn.ModuleDict:
    """One identity 1x1 projection per task (``surface_initialized``'s
    ``identity_adapters`` fixes the tasks).
    """
    with torch.random.fork_rng(devices=[]):
        adapters = nn.ModuleDict()
        for task in tasks:
            layer = nn.Conv2d(channels, channels, 1)
            nn.init.dirac_(layer.weight)
            assert layer.bias is not None
            nn.init.zeros_(layer.bias)
            adapters[task] = layer
    return adapters


class SurfaceInitializer(HistoryInitializer):
    """``HistoryInitializer`` with a history length and tasks of its own.

    The library's fixes its history at 19 five-day steps and its tasks at OM4
    and observations; the six-hour task takes 29 steps and LLC. ``forward``
    is the library's. Parameter names match, so the reference's checkpoints
    load.
    """

    def __init__(
        self,
        names: Sequence[str],
        backbone: UNetBackboneConfig,
        pad: Literal["circular", "constant", "reflect", "replicate"],
        forcing_channels: int,
        kernel_size: int,
        *,
        history: int,
        tasks: Sequence[str],
    ) -> None:
        nn.Module.__init__(self)
        self.history = history
        self.channels = len(names)
        self.surface = [list(names).index(name) for name in SURFACE_NAMES]
        per_step = 2 * len(SURFACE_NAMES) + forcing_channels
        inputs = history * per_step + CONTEXT_CHANNELS
        self.net = make_unet(
            inputs, STATE_HISTORY_STEPS * self.channels, backbone, pad, kernel_size
        )
        self.input_adapters = identity_adapters(inputs, tasks)


class NetworkConfig(BaseConfig):
    """The reference's ``model:`` block, less what this task fixes (shared
    ERA5 forcing).
    """

    backbone: UNetBackboneConfig
    initializer_backbone: UNetBackboneConfig | None = None
    evolution_backbone: UNetBackboneConfig | None = None
    pad: Literal["circular", "constant", "reflect", "replicate"] = "circular"
    output_kernel_size: Literal[1, 3] = 1
    activation_checkpointing: bool = True
    history_steps: int = 29
    tasks: tuple[str, ...] = ("llc", "observation")
    forcing_mode: Literal["shared_era5"] = "shared_era5"
    residual: Literal["increment_rms"] | None = None
    precision: Literal["fp32", "bf16"] = "fp32"

    def build(self, increment_scale: Tensor | None = None) -> ObservationEmulator:
        """``increment_scale`` is q, each channel's typical six-hour change in
        normalized units; required exactly when ``residual`` is set.
        """
        if (self.residual is None) != (increment_scale is None):
            raise ValueError(
                "model.residual: increment_rms needs the data's increment scale, "
                "and only it does"
            )
        names = LLC_STATE_NAMES
        forcing = OBSERVATION_FORCING_CHANNELS
        # The reference builds the initializer under a forked RNG when it has its
        # own backbone, so the evolution network's initial weights don't depend
        # on it. Kept, so a run from scratch starts where the reference's does.
        fork = (
            torch.random.fork_rng(devices=[])
            if self.initializer_backbone is not None
            else contextlib.nullcontext()
        )
        with fork:
            initializer = SurfaceInitializer(
                names,
                self.initializer_backbone or self.backbone,
                self.pad,
                forcing,
                self.output_kernel_size,
                history=self.history_steps,
                tasks=self.tasks,
            )
        evolution = Evolution(
            len(names),
            self.evolution_backbone or self.backbone,
            self.pad,
            forcing,
            self.output_kernel_size,
        )
        evolution.input_adapters = identity_adapters(
            STATE_HISTORY_STEPS * len(names) + CONTEXT_CHANNELS + forcing,
            self.tasks,
        )
        target = (
            None
            if increment_scale is None
            else sam.targets.Increments(
                scale=increment_scale, output_steps=1, scale_kind="increment_rms"
            )
        )
        return ObservationEmulator(
            evolution,
            initializer,
            names=names,
            tasks=self.tasks,
            target=target,
            activation_checkpointing=self.activation_checkpointing,
            precision=self.precision,
        )


# ---------------------------------------------------------------------------
# Context and emulator
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True, kw_only=True)
class ObsContext(sam.StepContext):
    """What every step of a batch shares, for this task.

    - ``task``: which input adapters the batch's windows go through,
      ``"llc"`` or ``"observation"``. A batch comes from one source.
    - ``wet_area``: each state channel's wet area, scaled so the largest is 1,
      ``(1, channels, y, x)``. The losses weight by it, and its support is
      each channel's wet mask.

    ``label_mask`` is that support. The library's derives it from the
    geometry's masks by depth level, which can't say that LLC's velocity
    and tracer cells differ at the same level.
    """

    task: str
    wet_area: Tensor

    @functools.cached_property
    def label_mask(self) -> Tensor:
        return self.wet_area > 0


class ObservationEmulator(sam.Emulator):
    """The evolution network as an emulator, with the initializer that makes
    a rollout's first state.

    A state is two six-hour frames of the 205 LLC fields. ``initialize``
    infers it from surface history, in place of ``start``, which takes a
    history of states the observations don't have. ``predict`` runs one
    six-hour step; each step needs the position and season planes at its
    time, passed as the keyword input ``context``. With an ``Increments``
    target the network's output is each step's change in units of q.
    """

    inputs: ClassVar[tuple[str, ...]] = ("context",)

    def __init__(
        self,
        evolution: Evolution,
        initializer: SurfaceInitializer,
        *,
        names: Sequence[str],
        tasks: Sequence[str],
        target: sam.targets.Target | None,
        activation_checkpointing: bool,
        precision: Literal["fp32", "bf16"] = "fp32",
    ) -> None:
        super().__init__(
            evolution,
            out_channels=len(names),
            input_steps=STATE_HISTORY_STEPS,
            output_steps=1,
            target=target,
            precision=precision,
        )
        self.initializer = initializer
        self.names = tuple(names)
        self.tasks = tuple(tasks)
        self.surface = [self.names.index(name) for name in SURFACE_NAMES]
        self.activation_checkpointing = activation_checkpointing

    def _call(self, function: Callable[..., Tensor], *args: Any) -> Tensor:
        """Call a network, keeping activations for backward or recomputing them."""
        if self.training and self.activation_checkpointing and torch.is_grad_enabled():
            return checkpoint(function, *args, use_reentrant=False)
        return function(*args)

    def _check_task(self, ctx: ObsContext) -> None:
        if ctx.task not in self.tasks:
            raise ValueError(f"task {ctx.task!r} is not one of {self.tasks}")

    def initialize(
        self,
        surface: Tensor,
        forcing: Tensor,
        context: Tensor,
        visible: Tensor,
        ctx: ObsContext,
    ) -> sam.RolloutState:
        """The first state, inferred from ``surface`` history where ``visible``.

        ``surface`` and ``visible`` are ``(batch, history, 2, y, x)`` (SST,
        SSH), ``forcing`` ``(batch, history, 8, y, x)`` and ``context`` the
        position and season planes at the last history frame, ``(batch, 5, y,
        x)``. Returns a rollout state whose history is the two inferred
        frames, time-major.
        """
        self._check_task(ctx)
        with self.autocast():
            states = self._call(
                self.initializer,
                surface,
                forcing,
                context,
                ctx.label_mask[0],
                visible,
                ctx.task,
            )
        return sam.RolloutState(states.flatten(1, 2))

    def start(self, history: Tensor, ctx: sam.StepContext) -> sam.RolloutState:
        raise TypeError(
            "ObservationEmulator starts from surface history: call initialize"
        )

    def predict(
        self,
        state: sam.RolloutState,
        forcing: Tensor,
        ctx: sam.StepContext,
        **inputs: Any,
    ) -> tuple[Tensor, Any]:
        assert isinstance(ctx, ObsContext)
        self._check_task(ctx)
        output = self._call(
            self.network,
            self.states(state),
            forcing,
            inputs["context"],
            ctx.label_mask[0],
            ctx.task,
        )
        return output, state.memory

    def states(self, state: sam.RolloutState) -> Tensor:
        """A rollout state's frames, ``(batch, 2, channels, y, x)``."""
        return state.history.unflatten(1, (self.input_steps, len(self.names)))

    def loss_scale(self) -> Tensor | None:
        """Divisor that puts forecast errors in the increments' units: q over
        its geometric mean, so channels are weighted as q weights them while
        the loss keeps a whole-state loss's size. None for whole states.
        """
        target = self.target
        if not isinstance(target, sam.targets.Increments):
            return None
        return target.scale / target.scale.log().mean().exp()


def load_reference_checkpoint(
    emulator: ObservationEmulator,
    path: Path,
    *,
    weights: Literal["model", "ema"] = "model",
) -> None:
    """Load a checkpoint of the reference's ``SurfaceInitializedModel``.

    ``weights`` picks the trained weights or their exponential moving
    average, which fine-tunes start from. The evolution network becomes the
    emulator's ``network``; the initializer keeps its name; the residual
    head's saved scale must equal the emulator's q. The shared-ERA5 forcing
    adapter is an identity, with no weights. Raises on any other missing or
    extra key.
    """
    saved = torch.load(path, map_location="cpu", weights_only=False)
    state = dict(saved.get("model", saved))
    if weights == "ema":
        averaged = saved["ema"]["ema_params"]
        parameters = [
            key for key in state if not key.endswith("_extra_state")
        ]  # buffers would also appear; the EMA covers parameters only
        found = {
            key: averaged[key.replace(".", "")]
            for key in parameters
            if key.replace(".", "") in averaged
        }
        if len(found) != len(averaged):
            raise ValueError(
                f"{path}: {len(averaged)} averaged weights, {len(found)} matched by name"
            )
        state.update(found)
    residual = state.pop("residual._extra_state", None)
    scale = emulator.loss_scale()
    if (residual is None) != (scale is None):
        raise ValueError(
            f"{path} was trained with {'no' if residual is None else 'a'} residual "
            "head, unlike this emulator"
        )
    if residual is not None:
        assert isinstance(emulator.target, sam.targets.Increments)
        if residual["scale_kind"] != emulator.target.scale_kind or not torch.allclose(
            residual["scale"].float(), emulator.target.scale.cpu(), rtol=1e-6, atol=0
        ):
            raise ValueError(f"{path}'s increment scale differs from the data's")
    renamed = {
        ("network." + key.removeprefix("evolution."))
        if key.startswith("evolution.")
        else key: value
        for key, value in state.items()
    }
    renamed["target._extra_state"] = emulator.target.get_extra_state()
    emulator.load_state_dict(renamed, strict=True)


# ---------------------------------------------------------------------------
# Batches and the objective
# ---------------------------------------------------------------------------


@dataclasses.dataclass
class SnapshotBatch:
    """Windows from one source, history then forecast frames, normalized.

    - ``surface``, ``validity``: SST and SSH at every frame and where they
      were seen, ``(batch, history + steps, 2, y, x)``; 0 where unseen.
    - ``forcing``: ERA5 over the six hours before each frame,
      ``(batch, frames, 8, y, x)``.
    - ``contexts``: position and season planes at each frame,
      ``(batch, frames, 5, y, x)``.
    - ``initial_fields``, ``target_fields``: LLC's full state at the last two
      history frames and at each forecast frame; None for observations.
    - ``seed``: seeds the blocks hidden from the initializer's inputs.
    - ``steps``: the number of forecast frames, the model calls it makes.
    - ``origin``, ``window``: the trajectory's first window (an index into
      the archive's six-hourly times) and this window's place in it: 0 for a
      fresh window, k for the k-th continuation, ``window * steps`` steps on.
    - ``cached``: for a continuation, the two states the trajectory's
      previous window ended in, which the forecast starts from.
    - ``origin_update``: the optimizer update the trajectory started at.
    """

    source: Source
    surface: Tensor
    validity: Tensor
    forcing: Tensor
    contexts: Tensor
    ctx: ObsContext
    seed: int
    steps: int
    origin: int
    window: int = 0
    initial_fields: Tensor | None = None
    target_fields: Tensor | None = None
    cached: Tensor | None = None
    origin_update: int | None = None
    load_stats: LoadStats | None = None

    def to(self, device: torch.device) -> SnapshotBatch:
        def move(tensor: Tensor) -> Tensor:
            return tensor.to(device, non_blocking=True)

        def maybe(tensor: Tensor | None) -> Tensor | None:
            return None if tensor is None else move(tensor)

        return dataclasses.replace(
            self,
            surface=move(self.surface),
            validity=move(self.validity),
            forcing=move(self.forcing),
            contexts=move(self.contexts),
            ctx=self.ctx.to(device),
            initial_fields=maybe(self.initial_fields),
            target_fields=maybe(self.target_fields),
            cached=maybe(self.cached),
        )

    def counts(self, world_size: int) -> sam.BatchCounts:
        return _counts(
            self.source,
            self.surface.shape[0] * world_size,
            self.steps,
            self.ctx.label_mask.shape[-2:],
        )


@dataclasses.dataclass
class ReplaySlot:
    """A micro-batch the objective fills itself: the next window of a
    trajectory from its replay pool, or a fresh window if the pool is empty.
    The objective holds the pool, so the loader can't read the window ahead.
    """

    source: Source
    seed: int
    steps: int
    grid: tuple[int, int]
    load_stats: LoadStats | None = None

    def counts(self, world_size: int) -> sam.BatchCounts:
        return _counts(self.source, world_size, self.steps, self.grid)


def _counts(
    source: Source, windows: int, steps: int, grid: Sequence[int]
) -> sam.BatchCounts:
    cells = int(np.prod(grid))
    examples = windows * steps
    channels = len(LLC_STATE_NAMES) if source == "llc" else len(SURFACE_NAMES)
    return sam.BatchCounts(
        sample_windows=windows,
        model_examples=examples,
        output_grid_cells=examples * cells,
        target_values=examples * cells * channels,
    )


def masked_mse(
    prediction: Tensor,
    target: Tensor,
    valid: Tensor,
    wet_area: Tensor,
    *,
    allow_empty: bool = False,
) -> Tensor:
    """Each channel's wet-area-weighted MSE over the cells and slots it was
    seen in, averaged over channels (the reference's ``snapshot.masked_mse``).

    Each channel is averaged over its (batch, time) slots with any valid
    cell, then the channels are averaged. A missing slot never contributes
    a zero error. ``wet_area`` broadcasts to ``(channels, y, x)``.
    """
    if prediction.shape != target.shape or valid.shape != target.shape:
        raise ValueError("Prediction, target and validity shapes must agree")
    support = valid.bool() & (wet_area > 0)
    if not torch.isfinite(target[support]).all():
        raise ValueError("Nonfinite target on declared valid support")
    if not torch.isfinite(prediction[support]).all():
        raise FloatingPointError("Nonfinite prediction on scored support")
    error = torch.where(support, prediction.float() - target.float(), 0).square()
    weight = support * wet_area
    denominator = weight.sum((-2, -1))
    present = denominator > 0
    mse = (error * weight).sum((-2, -1)) / denominator.clamp_min(1e-12)
    count = present.sum((0, 1))
    if not allow_empty and (count == 0).any():
        raise ValueError("Every scored channel needs at least one target slot")
    channels = (mse * present).sum((0, 1)) / count.clamp_min(1)
    return channels[count > 0].mean() if (count > 0).any() else error.sum() * 0


@dataclasses.dataclass(frozen=True)
class Rollout:
    """What one window's rollout produced: the initializer's two frames, every
    step's prediction, the history's hidden and available surface masks, and
    the two states it ended in.
    """

    initial: Tensor
    prediction: Tensor
    visible: Tensor
    available: Tensor
    final: Tensor


class SnapshotEvidence:
    """The six-hour task's loss, written from the rollout recipe.

    The rollout starts from the initializer's two inferred frames
    (``emulator.initialize``, where the recipe calls ``start``), or, for a
    trajectory's later window, from the states its previous window ended in;
    then it steps as the recipe does. Each source has its own observation
    operator:

    - LLC: every field at every step, averaged within each variable (u, v,
      T, S, SSH), then across variables; and ``reconstruction``, the
      initializer's inferred subsurface against LLC's at the two initial
      frames.
    - observations: SST and SSH every ``observation_stride`` steps
      (midnights), where seen.

    Both add ``completion``: the initializer's SST and SSH at the two
    initial frames, on the cells hidden from its inputs but observed. The
    initializer runs, and keeps both terms, on a continued window too.

    ``forecast_loss_units`` is ``"state"`` to compare forecasts in normalized
    state units, or ``"head"`` to divide errors by the emulator's
    ``loss_scale`` (increments only).

    With ``replay``, the objective keeps a pool of trajectories per source.
    It stores the states each window ended in, if the trajectory's next
    window is a training window, and a ``ReplaySlot`` draws from the pool.
    ``archive`` reads those windows. As in the reference, which plans each
    update's examples one update ahead, update N's states can first be drawn
    in update N + 2. Each rank keeps its own pools (the reference keeps one);
    ``rank`` seeds the draws of fresh windows for empty pools.
    """

    metric_names: ClassVar[tuple[str, ...]] = ("forecast", "completion")
    reports_loss_per_channel: ClassVar[bool] = False

    def __init__(
        self,
        archive: SnapshotArchive,
        *,
        history_steps: int = 29,
        forecast_steps: int = 12,
        observation_stride: int = 4,
        completion_weight: float = 0.1,
        reconstruction_weight: float = 0.1,
        forecast_loss_units: Literal["state", "head"] = "state",
        replay: bool = False,
        replay_per_month: int = 2,
        replay_max_age: int = 250,
        seed: int = 0,
        rank: int = 0,
    ) -> None:
        self.archive = archive
        self.history_steps = history_steps
        self.forecast_steps = forecast_steps
        self.observation_stride = observation_stride
        self.completion_weight = completion_weight
        self.reconstruction_weight = reconstruction_weight
        self.forecast_loss_units = forecast_loss_units
        self.replay = replay
        self.pools = {
            source: ReplayPool(
                source,
                seed + i + 1,
                per_month=replay_per_month,
                max_age=replay_max_age,
            )
            for i, source in enumerate(SOURCES)
        }
        self.rng = np.random.default_rng([seed, 7, rank])
        self.updates = 0
        # This update's trajectories, and the previous update's, not yet drawable.
        self._pending: list[ReplayEntry] = []
        self._waiting: list[ReplayEntry] = []

    def window(self, stage: sam.TrainStage) -> Window:
        return Window(steps=self.forecast_steps)

    def loss(
        self, emulator: sam.Emulator, batch: SnapshotBatch | ReplaySlot
    ) -> TrainBatchOutput:
        # Objective.loss takes any Emulator: the protocol can't name the
        # emulator subclass an objective needs.
        assert isinstance(emulator, ObservationEmulator)
        if isinstance(batch, ReplaySlot):
            batch = self.fill(batch, emulator.device)
        rollout = self.rollout(emulator, batch)
        parts = self.parts(emulator, batch, rollout)
        loss = self.combine(batch.source, parts)
        if self.replay:
            self._remember(batch, rollout.final)
        return TrainBatchOutput(
            loss,
            metrics={name: parts[name].detach() for name in self.metric_names},
        )

    def combine(self, source: Source, parts: dict[str, Tensor]) -> Tensor:
        loss = parts["forecast"] + self.completion_weight * parts["completion"]
        if source == "llc":
            loss = loss + self.reconstruction_weight * parts["reconstruction"]
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite snapshot objective")
        return loss

    # -- replay ---------------------------------------------------------------

    def continuation(self, source: Source, origin: int, window: int) -> int | None:
        """Where window ``window`` of a trajectory from ``origin`` starts, if it
        is a training window within the replay horizon; else None.
        """
        if not 0 <= window <= (REPLAY_HORIZON - 1) // self.forecast_steps:
            return None
        shifted = origin + window * self.forecast_steps
        train = self.archive.origins[source, "train"]
        position = int(np.searchsorted(train, shifted))
        if position == len(train) or train[position] != shifted:
            return None
        return shifted

    def fill(self, slot: ReplaySlot, device: torch.device) -> SnapshotBatch:
        """Read the window a replay slot stands for, on ``device``."""
        entry = self.pools[slot.source].draw(self.updates)
        if entry is None:
            train = self.archive.origins[slot.source, "train"]
            origin = int(train[self.rng.integers(len(train))])
            return self.archive.batch(
                slot.source, origin, slot.seed, steps=self.forecast_steps
            ).to(device)
        assert isinstance(entry.origin, int)
        start = self.continuation(slot.source, entry.origin, entry.month)
        assert start is not None, "the pool stores only continuations"
        batch = self.archive.batch(
            slot.source, start, slot.seed, steps=self.forecast_steps
        )
        return dataclasses.replace(
            batch,
            origin=entry.origin,
            window=entry.month,
            cached=entry.states,
            origin_update=entry.origin_update,
        ).to(device)

    def _remember(self, batch: SnapshotBatch, final: Tensor) -> None:
        window = batch.window + 1
        if self.continuation(batch.source, batch.origin, window) is None:
            return
        self._pending.append(
            ReplayEntry(
                batch.source,
                batch.origin,
                window,
                window * self.forecast_steps,
                self.updates if batch.origin_update is None else batch.origin_update,
                final.detach(),
            )
        )

    def after_batch(
        self,
        emulator: sam.Emulator,
        batch: SnapshotBatch | ReplaySlot,
        output: TrainBatchOutput,
        progress: sam.TrainBatchProgress,
    ) -> None:
        """After an update, make the previous update's trajectories drawable."""
        if not progress.optimizer_stepped:
            return
        for entry in self._waiting:
            self.pools[entry.source].add(entry)  # type: ignore[index]
        self._waiting, self._pending = self._pending, []
        self.updates += 1

    def state_dict(self) -> dict[str, Any]:
        return {
            "updates": self.updates,
            "rng": self.rng.bit_generator.state,
            "pools": {name: pool.state_dict() for name, pool in self.pools.items()},
            "waiting": list(self._waiting),
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.updates = state["updates"]
        self.rng.bit_generator.state = state["rng"]
        for name, pool in self.pools.items():
            pool.load_state_dict(state["pools"][name])
        self._waiting, self._pending = list(state["waiting"]), []

    # -- the rollout and its terms --------------------------------------------

    def rollout(self, emulator: ObservationEmulator, batch: SnapshotBatch) -> Rollout:
        history, ctx = self.history_steps, batch.ctx
        if batch.surface.shape[1] != history + batch.steps:
            raise ValueError(
                f"a window holds {history} history and {batch.steps} forecast "
                f"frames, got {batch.surface.shape[1]}"
            )
        available = batch.validity.bool() & ctx.label_mask[:, emulator.surface]
        visible = structured_visibility(available[:, :history], batch.seed).to(
            available.device
        )
        state = emulator.initialize(
            torch.where(visible, batch.surface[:, :history], 0),
            batch.forcing[:, :history],
            batch.contexts[:, history - 1],
            visible,
            ctx,
        )
        initial = emulator.states(state)
        if batch.cached is not None:
            # Continue the trajectory from its own detached states.
            state = sam.RolloutState(batch.cached.detach().to(initial).flatten(1, 2))
        predictions = []
        for step in range(history, history + batch.steps):
            prediction, state = emulator.step(
                state, batch.forcing[:, step], ctx, context=batch.contexts[:, step]
            )
            predictions.append(prediction)
        return Rollout(
            initial,
            torch.stack(predictions, 1),
            visible,
            available,
            emulator.states(state),
        )

    def parts(
        self, emulator: ObservationEmulator, batch: SnapshotBatch, rollout: Rollout
    ) -> dict[str, Tensor]:
        history, ctx = self.history_steps, batch.ctx
        initial, prediction = rollout.initial, rollout.prediction
        visible, available = rollout.visible, rollout.available
        surface = emulator.surface
        area = ctx.wet_area[0]
        scale = emulator.loss_scale() if self.forecast_loss_units == "head" else None
        if self.forecast_loss_units == "head" and scale is None:
            raise ValueError("forecast_loss_units: head needs an Increments target")

        def units(values: Tensor, channels: list[int]) -> Tensor:
            """Forecast values in the increments' units; initializer terms stay."""
            if scale is None:
                return values
            return values / scale[channels].view(1, 1, -1, 1, 1)

        parts = {
            "completion": masked_mse(
                initial[:, :, surface],
                batch.surface[:, history - 2 : history],
                available[:, history - 2 : history] & ~visible[:, -2:],
                area[surface],
                allow_empty=True,
            )
        }
        if batch.source == "obs":
            steps = torch.arange(
                self.observation_stride - 1,
                batch.steps,
                self.observation_stride,
                device=prediction.device,
            )
            parts["forecast"] = masked_mse(
                units(prediction[:, steps][:, :, surface], surface),
                units(batch.surface[:, history + steps], surface),
                available[:, history + steps],
                area[surface],
            )
            return parts
        assert batch.target_fields is not None and batch.initial_fields is not None
        groups, interior = [], []
        mask = ctx.label_mask[0]
        for variable in (*MODEL_VARIABLES, "zos"):
            indices = [
                i
                for i, name in enumerate(emulator.names)
                if name == variable or name.startswith(variable + "_")
            ]
            target = batch.target_fields[:, :, indices]
            groups.append(
                masked_mse(
                    units(prediction[:, :, indices], indices),
                    units(target, indices),
                    mask[indices].expand_as(target),
                    area[indices],
                )
            )
            inferred = [i for i in indices if i not in surface]
            if inferred:
                truth = batch.initial_fields[:, :, inferred]
                interior.append(
                    masked_mse(
                        initial[:, :, inferred],
                        truth,
                        mask[inferred].expand_as(truth),
                        area[inferred],
                    )
                )
        parts["forecast"] = torch.stack(groups).mean()
        parts["reconstruction"] = torch.stack(interior).mean()
        return parts


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class SnapshotArchive:
    """The prepared six-hour archive (``llc-obs-six-hour-v1``), and the
    coarsened LLC store it was prepared from.

    ``root`` holds ``COMPLETE.json`` (the preparation's record: version,
    splits, exclusions and every shard's checksum), ``grid.npz``,
    ``statistics.npz`` and the ERA5 shards; the daily SST and SSH shards
    are under the record's ``daily_root``. Every file read is checked
    against the record. Training windows have ``forecast_steps`` steps and
    validation windows ``validation_steps``; ``origins`` holds each split's
    complete windows of its length. ``increment_rms``, if given, is the
    ``.npz`` of each channel's typical six-hour change over wet cells, from
    which ``increment_scale`` (q) comes.
    """

    def __init__(
        self,
        root: Path,
        llc: Path,
        *,
        history_steps: int,
        forecast_steps: int,
        validation_steps: int = VALIDATION_STEPS,
        increment_rms: Path | None = None,
        step_hours: int = 6,
    ) -> None:
        self.root = root
        self.history_steps = history_steps
        self.forecast_steps = forecast_steps
        self.validation_steps = validation_steps
        self.step_hours = step_hours
        self.step = np.timedelta64(step_hours, "h")
        self.proof = json.loads((root / "COMPLETE.json").read_text())
        if self.proof["version"] != ARCHIVE_VERSION:
            raise ValueError(f"expected a {ARCHIVE_VERSION} archive at {root}")
        for name in ("grid.npz", "statistics.npz"):
            if _sha256(root / name) != self.proof["sha256"][name]:
                raise ValueError(f"{root / name} differs from its preparation")
        self.grid = dict(np.load(root / "grid.npz", allow_pickle=False))
        self.stats = dict(np.load(root / "statistics.npz", allow_pickle=False))
        if tuple(self.grid["names"].tolist()) != LLC_STATE_NAMES:
            raise ValueError("the archive's state channels aren't the 205 LLC fields")
        self.mean, self.std = self.stats["state_mean"], self.stats["state_std"]
        for key in ("state_std", "atmosphere_std"):
            if not (np.isfinite(self.stats[key]).all() and (self.stats[key] > 0).all()):
                raise ValueError(f"invalid {key}")
        self.increment_scale = (
            None if increment_rms is None else self._increment_scale(increment_rms)
        )
        self.daily = Path(self.proof["daily_root"])
        if _sha256(llc / ".zmetadata") != self.proof["llc_metadata_sha256"]:
            raise ValueError(
                f"{llc} differs from the store the archive was prepared from"
            )
        ds = xr.open_zarr(llc, chunks=None).swap_dims({"y": "lat", "x": "lon"})
        ds = ds.rename(
            {
                "k": "lev",
                "U": "uo",
                "V": "vo",
                "Theta": "thetao",
                "Salt": "so",
                "Eta": "zos",
            }
        )
        self.reader = XarrayCanonicalReader(
            ds, xr.Dataset(), xr.Dataset(), LLC_STATE_NAMES
        )
        np.testing.assert_allclose(ds.lat.values, self.grid["lat"], atol=1e-8)
        np.testing.assert_allclose(ds.lon.values, self.grid["lon"], atol=1e-8)
        self.thickness = self._thickness(ds)
        self.llc_times = pd.DatetimeIndex(ds.time.values)
        self.times = pd.date_range(
            self.proof["time_start"],
            self.proof["time_end"],
            freq=f"{step_hours}h",
            inclusive="left",
        ).to_numpy()
        self.origins = {
            (source, split): self._origins(source, split)
            for source in SOURCES
            for split in ("train", "validation")
        }

    def _increment_scale(self, path: Path) -> Tensor:
        """Q = tau / sigma, each channel's typical six-hour change in
        normalized units.
        """
        with np.load(path, allow_pickle=False) as saved:
            names = saved["names"].tolist()
            tau = saved["increment_rms"].astype(np.float64)
            over, step_hours = str(saved["over"]), int(saved["step_hours"])
        if tuple(names) != LLC_STATE_NAMES:
            raise ValueError(f"{path} channels differ from the snapshot state")
        if over != "wet" or step_hours != self.step_hours:
            raise ValueError(
                f"{path} must be an RMS over wet cells of {self.step_hours}-hour "
                f"changes, not over={over} of {step_hours}-hour changes"
            )
        scale = tau / self.std
        if not (np.isfinite(scale).all() and (scale > 0).all()):
            raise ValueError(f"{path} has a nonpositive or nonfinite increment RMS")
        return torch.as_tensor(scale, dtype=torch.float32)

    @staticmethod
    def _thickness(ds: xr.Dataset) -> np.ndarray:
        for name in ("drF", "dz", "thkcello"):
            if name in ds:
                values = np.asarray(ds[name].values, dtype=np.float64)
                if values.shape == (LLC_LEVELS,):
                    return values
        raise ValueError(
            "the LLC store has no per-level thickness (drF or dz) of "
            f"{LLC_LEVELS} levels, which the geometry needs"
        )

    def offsets(self, steps: int) -> np.ndarray:
        """Each frame's offset from the initialized time, history then forecast."""
        return np.arange(1 - self.history_steps, steps + 1) * self.step

    def _origins(self, source: Source, split: str) -> np.ndarray:
        """Indices of complete windows in the split (the reference's
        ``eligible_origins``).
        """
        steps = self.forecast_steps if split == "train" else self.validation_steps
        start, end = map(np.datetime64, self.proof["splits"][source][split])
        start = start + self.step  # the first frame's forcing starts 6 h earlier
        excluded = (
            [
                (np.datetime64(a), np.datetime64(b) + self.step)
                for a, b in self.proof["excluded"]
            ]
            if split == "train"
            else []
        )
        times = np.asarray(self.times, dtype="datetime64[ns]")
        offsets = self.offsets(steps)
        chosen = []
        for index in range(self.history_steps - 1, len(times) - steps):
            window = times[index - self.history_steps + 1 : index + steps + 1]
            if not np.array_equal(window, times[index] + offsets):
                continue
            if window[0] < start or window[-1] >= end:
                continue
            if source == "obs" and times[index] != times[index].astype("datetime64[D]"):
                continue
            if any(window[0] < b and window[-1] >= a for a, b in excluded):
                continue
            chosen.append(index)
        if not chosen:
            raise ValueError(f"no complete {source}/{split} windows")
        return np.asarray(chosen, dtype=np.int64)

    @functools.lru_cache(maxsize=24)
    def _shard(self, relative: str, product: str) -> np.ndarray:
        if product == "era5":
            path, expected = self.root / relative, self.proof["era5_shards"][relative]
        else:
            path = self.daily / relative
            expected = self.proof["surface_shards"][relative]
        payload = path.read_bytes()
        if hashlib.sha256(payload).hexdigest() != expected:
            raise ValueError(f"{path} differs from its preparation")
        with np.load(io.BytesIO(payload), allow_pickle=False) as saved:
            return saved["values"].astype(np.float32)

    @functools.lru_cache(maxsize=2)
    def context(self, source: Source) -> ObsContext:
        """The batch context for ``source``'s windows, on the CPU."""
        wet_area = self.grid["wet_area"]
        mask = wet_area > 0
        levels = [LLC_STATE_NAMES.index(f"thetao_{k}") for k in range(LLC_LEVELS)]
        lat, lon = torch.as_tensor(self.grid["lat"]), torch.as_tensor(self.grid["lon"])
        return ObsContext(
            geometry=sam.Geometry.from_grid(
                lat=lat,
                lon=lon,
                wet=torch.as_tensor(mask[levels]),
                thickness=torch.as_tensor(self.thickness),
                grid_type="gaussian",  # regular latitude-longitude: rectilinear
            ),
            variables=sam.Variables.of(
                prognostic=LLC_STATE_NAMES,
                forcing=ERA5_NAMES,
                input_steps=STATE_HISTORY_STEPS,
                output_steps=1,
            ),
            grid=sam.BatchGrid((lat, lon), (lat, lon)),
            task=TASK[source],
            wet_area=torch.as_tensor(wet_area / wet_area.max(), dtype=torch.float32)[
                None
            ],
        )

    def window(self, source: Source, origin: int, steps: int) -> dict[str, np.ndarray]:
        """One window's arrays, as the reference's ``SnapshotSources.load``
        builds them.
        """
        times = self.times[origin] + self.offsets(steps)
        stamps = pd.DatetimeIndex(times)
        wet_area = self.grid["wet_area"]
        surface_channels = [LLC_STATE_NAMES.index(name) for name in SURFACE_NAMES]
        shape = (len(times), 2, *wet_area.shape[-2:])
        if source == "obs":
            surface = np.full(shape, np.nan, dtype=np.float32)
            for i, stamp in enumerate(stamps):
                if stamp.hour == 0:
                    for channel, product in enumerate(("sst", "adt")):
                        surface[i, channel] = self._shard(
                            f"{product}/{stamp.year}/{stamp:%Y-%m-%d}.npz", product
                        )[0]
        else:
            indices = self.llc_times.get_indexer(times)
            if (indices < 0).any():
                raise ValueError("a window's LLC snapshot is missing")
            surface = self.reader.read(CanonicalReadRequest(indices, SURFACE_NAMES))
        validity = np.isfinite(surface) & wet_area[surface_channels].astype(bool)
        surface = np.where(
            validity,
            (surface - self.mean[surface_channels, None, None])
            / self.std[surface_channels, None, None],
            0,
        )
        frames = []
        for stamp in stamps:
            begin = stamp - pd.Timedelta(self.step)
            frames.append(
                self._shard(f"era5/{begin.year}/{begin:%Y-%m-%d}.npz", "era5")[
                    begin.hour // 6
                ]
            )
        atmosphere = np.stack(frames)
        if not np.isfinite(atmosphere).all():
            raise ValueError("nonfinite ERA5 forcing")
        atmosphere = (
            atmosphere - self.stats["atmosphere_mean"][None, :, None, None]
        ) / self.stats["atmosphere_std"][None, :, None, None]
        result = {
            "surface": surface.astype(np.float32),
            "validity": validity,
            "forcing": atmosphere.astype(np.float32),
            "contexts": context_planes(self.grid["lat"], self.grid["lon"], times),
        }
        if source == "llc":
            start = self.history_steps - STATE_HISTORY_STEPS
            indices = self.llc_times.get_indexer(times[start:])
            fields = normalize_physical_fields(
                self.reader.read(CanonicalReadRequest(indices, LLC_STATE_NAMES)),
                wet_area > 0,
                self.mean,
                self.std,
            )
            result["initial_fields"] = fields[:STATE_HISTORY_STEPS]
            result["target_fields"] = fields[STATE_HISTORY_STEPS:]
        return result

    def batch(
        self, source: Source, origin: int, seed: int, *, steps: int
    ) -> SnapshotBatch:
        """One fresh window of ``steps`` forecast frames as a batch of one,
        on the CPU.
        """
        begin = time.perf_counter()
        arrays = self.window(source, origin, steps)

        def tensor(name: str) -> Tensor:
            return torch.as_tensor(arrays[name])[None]

        def maybe(name: str) -> Tensor | None:
            return tensor(name) if name in arrays else None

        return SnapshotBatch(
            source=source,
            surface=tensor("surface"),
            validity=tensor("validity"),
            forcing=tensor("forcing"),
            contexts=tensor("contexts"),
            ctx=self.context(source),
            seed=seed,
            steps=steps,
            origin=origin,
            initial_fields=maybe("initial_fields"),
            target_fields=maybe("target_fields"),
            load_stats=LoadStats(time.perf_counter() - begin),
        )


@dataclasses.dataclass(frozen=True)
class PlannedWindow:
    source: Source
    origin: int  # unused by a replay slot
    seed: int
    steps: int
    replay: bool = False


class _PlanDataset(torch.utils.data.Dataset):
    def __init__(self, archive: SnapshotArchive, plan: Sequence[PlannedWindow]) -> None:
        self.archive, self.plan = archive, list(plan)

    def __len__(self) -> int:
        return len(self.plan)

    def __getitem__(self, index: int) -> SnapshotBatch | ReplaySlot:
        item = self.plan[index]
        if item.replay:
            grid = self.archive.grid["wet_area"].shape[-2:]
            return ReplaySlot(item.source, item.seed, item.steps, tuple(grid))
        return self.archive.batch(item.source, item.origin, item.seed, steps=item.steps)


class PlanLoader:
    """Loads a plan of windows in order, in worker processes, onto ``device``."""

    def __init__(
        self,
        archive: SnapshotArchive,
        plan: Callable[[int], list[PlannedWindow]],
        device: torch.device,
        workers: int,
    ) -> None:
        self.archive, self.plan, self.device, self.workers = (
            archive,
            plan,
            device,
            workers,
        )
        self.epoch = 1

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __len__(self) -> int:
        return len(self.plan(self.epoch))

    def __iter__(self) -> Iterator[SnapshotBatch | ReplaySlot]:
        loader = torch.utils.data.DataLoader(
            _PlanDataset(self.archive, self.plan(self.epoch)),
            batch_size=None,
            shuffle=False,
            num_workers=self.workers,
            pin_memory=self.device.type == "cuda",
            persistent_workers=False,
        )
        for batch in loader:
            yield batch if isinstance(batch, ReplaySlot) else batch.to(self.device)

    def close(self) -> None:
        pass


@dataclasses.dataclass
class SnapshotLoaders:
    train: PlanLoader
    val: PlanLoader

    def set_epoch(self, epoch: int) -> None:
        self.train.set_epoch(epoch)

    def close(self) -> None:
        pass


class SnapshotData:
    """The trainer's data: a stage's loaders.

    An epoch is ``updates_per_epoch`` optimizer updates. Each update takes
    ``accumulation`` windows in all, across ranks, from one source, cycling
    through ``mix`` update by update (``post_mix`` from update ``post_from``
    on), as the reference does. The first ``fresh`` windows of an update are
    fresh; the rest are ``ReplaySlot``s, which the objective fills from its
    replay pool. As in the reference, rank r takes windows r, r + W, r + 2W
    and so on, of W ranks. Origins and seeds are drawn from a generator
    seeded by the run's seed, the epoch and the rank. Validation takes
    ``validation_windows`` windows per source, evenly spaced through the
    validation split, the same every time.
    """

    def __init__(
        self,
        archive: SnapshotArchive,
        *,
        mix: Sequence[Source],
        accumulation: int,
        fresh: int,
        updates_per_epoch: int,
        validation_windows: int,
        post_mix: Sequence[Source] | None = None,
        post_from: int | None = None,
        workers: int = 4,
    ) -> None:
        if not 1 <= fresh <= accumulation:
            raise ValueError("fresh windows must number 1 to the accumulation")
        self.archive = archive
        self.mix = tuple(mix)
        self.post_mix = tuple(post_mix or mix)
        self.post_from = post_from
        self.accumulation = accumulation
        self.fresh = fresh
        self.updates_per_epoch = updates_per_epoch
        self.validation_windows = validation_windows
        self.workers = workers

    def source_at(self, update: int) -> Source:
        if self.post_from is not None and update >= self.post_from:
            return self.post_mix[(update - self.post_from) % len(self.post_mix)]
        return self.mix[update % len(self.mix)]

    def train_plan(
        self, epoch: int, seed: int, rank: int, world_size: int
    ) -> list[PlannedWindow]:
        if self.accumulation % world_size:
            raise ValueError(
                f"{self.accumulation} windows per update don't divide among "
                f"{world_size} ranks"
            )
        rng = np.random.default_rng([seed, epoch, rank])
        steps = self.archive.forecast_steps
        plan = []
        for index in range(self.updates_per_epoch):
            source = self.source_at((epoch - 1) * self.updates_per_epoch + index)
            origins = self.archive.origins[source, "train"]
            for example in range(rank, self.accumulation, world_size):
                origin = int(origins[rng.integers(len(origins))])
                window_seed = int(rng.integers(2**31))
                replay = example >= self.fresh
                plan.append(PlannedWindow(source, origin, window_seed, steps, replay))
        return plan

    def validation_plan(self) -> list[PlannedWindow]:
        plan = []
        for source in SOURCES:
            candidates = self.archive.origins[source, "validation"]
            count = self.validation_windows
            for index in np.unique(
                np.linspace(0, len(candidates) - 1, count, dtype=int)
            ):
                plan.append(
                    PlannedWindow(
                        source, int(candidates[index]), 0, self.archive.validation_steps
                    )
                )
        return plan

    def loaders(
        self,
        window: Window,
        *,
        batch_size: int,
        val_batch_size: int,
        device: torch.device,
        seed: int,
        distributed: Any,
    ) -> SnapshotLoaders:
        if batch_size != 1 or val_batch_size != 1:
            raise ValueError("the six-hour task trains on one window per batch")
        if window.steps != self.archive.forecast_steps:
            raise ValueError(
                f"the archive's training windows have {self.archive.forecast_steps} "
                f"steps, but the objective asked for {window.steps}"
            )
        rank, world_size = (
            (0, 1)
            if distributed is None
            else (distributed.rank, distributed.world_size)
        )
        validation = self.validation_plan()
        return SnapshotLoaders(
            train=PlanLoader(
                self.archive,
                lambda epoch: self.train_plan(epoch, seed, rank, world_size),
                device,
                self.workers,
            ),
            val=PlanLoader(
                self.archive, lambda epoch: validation, device, self.workers
            ),
        )


# ---------------------------------------------------------------------------
# Callbacks
# ---------------------------------------------------------------------------


class SnapshotValidation(sam.Callback):
    """Scores the validation windows every ``every`` optimizer updates, into
    that batch's logs, where the checkpoint callback finds the score.

    For each source, lead (24, 48 and 72 h) and scored channel, the
    normalized MSE averaged over windows, as the reference's
    ``snapshot_val/...`` metrics; the selection score is
    ``snapshot_val/obs/normalized_rmse/channel_mean``, the mean over SST and
    SSH and the three leads of the square root of that mean. Each rank
    scores every window (there are few), so every rank agrees.
    """

    def __init__(self, objective: SnapshotEvidence, *, every: int) -> None:
        self.objective, self.every = objective, every
        self.updates = 0
        self.best: float = math.inf

    def on_batch_end(self, trainer: sam.Trainer, end: Any) -> None:
        if end.progress.optimizer_stepped:
            self.updates += 1
            if self.updates % self.every == 0:
                end.logs.update(self.score(trainer))

    @torch.no_grad()
    def score(self, trainer: sam.Trainer) -> dict[str, float]:
        emulator = trainer.model
        assert isinstance(emulator, ObservationEmulator)
        squared: dict[tuple[str, int, str], list[float]] = {}
        history = self.objective.history_steps
        with trainer.eval_weights():
            emulator.eval()
            for batch in trainer.val_loader:
                assert isinstance(batch, SnapshotBatch)
                rollout = self.objective.rollout(emulator, batch)
                prediction, available = rollout.prediction, rollout.available
                area = batch.ctx.wet_area[0]
                if batch.source == "llc":
                    assert batch.target_fields is not None
                    channels = list(range(len(emulator.names)))
                    target = batch.target_fields
                    valid = batch.ctx.label_mask[:, None].expand_as(target)
                else:
                    channels = emulator.surface
                    target = batch.surface[:, history:]
                    valid = available[:, history:]
                for lead in (4, 8, 12):
                    seen = valid[:, lead - 1]
                    if batch.source == "obs":
                        seen = seen & available[:, history - 1]
                    weights = area[channels] * seen
                    error = (
                        torch.where(
                            seen,
                            prediction[:, lead - 1, channels] - target[:, lead - 1],
                            0,
                        )
                        .float()
                        .square()
                    )
                    mse = (error * weights).sum((-2, -1)) / weights.sum((-2, -1))
                    for j, channel in enumerate(channels):
                        key = (batch.source, lead, emulator.names[channel])
                        squared.setdefault(key, []).append(float(mse[0, j]))
            emulator.train()
        metrics: dict[str, float] = {}
        for source in SOURCES:
            rmse = [
                float(np.mean(values)) ** 0.5
                for (s, _, _), values in squared.items()
                if s == source
            ]
            metrics[f"snapshot_val/{source}/normalized_rmse/channel_mean"] = float(
                np.mean(rmse)
            )
        score = metrics["snapshot_val/obs/normalized_rmse/channel_mean"]
        if not math.isfinite(score):
            raise FloatingPointError("nonfinite selection score")
        self.best = min(self.best, score)
        metrics["snapshot_val/best"] = self.best
        return metrics


class PostTraining(sam.Callback):
    """Restarts the EMA when post-training begins, after update ``start``.

    The data switches its source mix and the schedule cools the learning
    rate on their own; restarting the EMA needs the trainer's tracker, which
    isn't public.
    """

    def __init__(self, start: int) -> None:
        self.start, self.updates = start, 0

    def on_batch_end(self, trainer: sam.Trainer, end: Any) -> None:
        if end.progress.optimizer_stepped:
            self.updates += 1
            if self.updates == self.start:
                trainer._ema = trainer.ema.build(trainer.model)


class JsonLines(sam.Callback):
    """Appends each optimizer update's logs, and each epoch's, to a file."""

    def __init__(self, path: Path) -> None:
        self.path = path

    def _write(self, record: dict[str, Any]) -> None:
        with self.path.open("a") as f:
            f.write(json.dumps(record, default=float) + "\n")

    def on_batch_end(self, trainer: sam.Trainer, end: Any) -> None:
        if end.progress.optimizer_stepped:
            self._write(end.logs)

    def on_epoch_end(self, trainer: sam.Trainer, end: Any) -> None:
        self._write(end.logs)


# ---------------------------------------------------------------------------
# Assembly
# ---------------------------------------------------------------------------


class ReplayConfig(BaseConfig):
    per_month: int = 2
    max_age: int = 250


class InitConfig(BaseConfig):
    """Start from a reference checkpoint: its trained weights (a fork) or
    their average (a multi-step fine-tune stage).
    """

    path: Path
    weights: Literal["model", "ema"] = "ema"


class TrainObsConfig(BaseConfig):
    """A run: the archive, the networks, the objective and the recipe.

    Defaults are those of the base recipe (Beta job 249899). A fine-tune
    stage sets ``forecast_steps``, ``init``, ``learning_rate`` and
    ``fresh_examples: 8``, and drops ``post_training_updates``.
    ``accumulation`` and ``fresh_examples`` count windows per update across
    all ranks, as the reference's ``gradient_accumulation_steps`` does.
    ``resume`` continues a run from its ``checkpoints/ckpt.pt``.
    """

    snapshots: Path
    llc: Path
    increment_rms: Path | None = None
    output_dir: Path
    model: NetworkConfig
    seed: int = 1729
    mix: tuple[Source, ...] = ("llc", "obs")
    post_training_mix: tuple[Source, ...] = ("obs",)
    main_updates: int = pydantic.Field(default=3000, ge=1)
    post_training_updates: int = pydantic.Field(default=1000, ge=0)
    updates_per_epoch: int = pydantic.Field(default=100, ge=1)
    accumulation: int = pydantic.Field(default=8, ge=1)
    fresh_examples: int = pydantic.Field(default=4, ge=1)
    learning_rate: float = 1e-4
    final_learning_rate: float = 1e-6
    betas: tuple[float, float] = (0.9, 0.95)
    weight_decay: float = 0.01
    ema_decay: float = 0.9930924954370359
    grad_clip: float = 1.0
    completion_weight: float = 0.1
    reconstruction_weight: float = 0.1
    forecast_loss_units: Literal["state", "head"] = "state"
    observation_stride: int = 4
    forecast_steps: int = 12
    replay: ReplayConfig = ReplayConfig()
    validation_windows: int = 8
    validate_every: int = 100
    workers: int = 4
    init: InitConfig | None = None
    resume: Path | None = None

    @pydantic.model_validator(mode="after")
    def _consistent(self) -> TrainObsConfig:
        if (self.model.residual is None) != (self.increment_rms is None):
            raise ValueError("model.residual and increment_rms go together")
        if self.forecast_steps % self.observation_stride:
            raise ValueError("forecast_steps must be whole days")
        if self.fresh_examples > self.accumulation:
            raise ValueError("fresh_examples can't exceed accumulation")
        total = self.main_updates + self.post_training_updates
        if total % self.updates_per_epoch:
            raise ValueError("the updates must be whole epochs")
        return self


def build_trainer(
    cfg: TrainObsConfig,
    device: torch.device,
    distributed: DistributedConfig | None = None,
) -> sam.Trainer:
    world_size = 1 if distributed is None else distributed.world_size
    rank = 0 if distributed is None else distributed.rank
    assert world_size is not None and rank is not None
    if cfg.accumulation % world_size:
        raise ValueError(
            f"accumulation {cfg.accumulation} doesn't divide among {world_size} ranks"
        )
    archive = SnapshotArchive(
        cfg.snapshots,
        cfg.llc,
        history_steps=cfg.model.history_steps,
        forecast_steps=cfg.forecast_steps,
        increment_rms=cfg.increment_rms,
    )
    emulator = cfg.model.build(archive.increment_scale)
    if cfg.init is not None:
        load_reference_checkpoint(emulator, cfg.init.path, weights=cfg.init.weights)
    objective = SnapshotEvidence(
        archive,
        history_steps=cfg.model.history_steps,
        forecast_steps=cfg.forecast_steps,
        observation_stride=cfg.observation_stride,
        completion_weight=cfg.completion_weight,
        reconstruction_weight=cfg.reconstruction_weight,
        forecast_loss_units=cfg.forecast_loss_units,
        replay=cfg.fresh_examples < cfg.accumulation,
        replay_per_month=cfg.replay.per_month,
        replay_max_age=cfg.replay.max_age,
        seed=cfg.seed,
        rank=rank,
    )
    post = cfg.post_training_updates > 0
    data = SnapshotData(
        archive,
        mix=cfg.mix,
        post_mix=cfg.post_training_mix if post else None,
        post_from=cfg.main_updates if post else None,
        accumulation=cfg.accumulation,
        fresh=cfg.fresh_examples,
        updates_per_epoch=cfg.updates_per_epoch,
        validation_windows=cfg.validation_windows,
        workers=cfg.workers,
    )
    total = cfg.main_updates + cfg.post_training_updates
    stage = sam.TrainStage(
        index=0,
        length=cfg.forecast_steps,
        batch_size=1,
        gradient_accumulation_steps=cfg.accumulation // world_size,
    )
    selection = "snapshot_val/obs/normalized_rmse/channel_mean"

    def schedule(
        optimizer: torch.optim.Optimizer,
    ) -> torch.optim.lr_scheduler.LRScheduler:
        """Constant, then (in post-training) linear to the final rate."""
        final = cfg.final_learning_rate / cfg.learning_rate

        def factor(update: int) -> float:
            if not post or update < cfg.main_updates:
                return 1.0
            done = (update - cfg.main_updates + 1) / cfg.post_training_updates
            return 1.0 + (final - 1.0) * min(done, 1.0)

        return torch.optim.lr_scheduler.LambdaLR(optimizer, factor)

    callbacks: list[sam.Callback] = [
        SnapshotValidation(objective, every=cfg.validate_every)
    ]
    if post:
        callbacks.append(PostTraining(cfg.main_updates))
    callbacks += [
        JsonLines(cfg.output_dir / "metrics.jsonl"),
        Checkpoint(
            CheckpointPaths(cfg.output_dir / "checkpoints"),
            monitor=selection,
            identity={"metric": selection, "windows": cfg.validation_windows},
            monitor_every=None,
            save_every=1,
        ),
    ]
    trainer = sam.Trainer(
        emulator,
        objective,
        data,
        curriculum=sam.Curriculum(starts=(1,), stages=(stage,)),
        optimizer=functools.partial(
            torch.optim.AdamW,
            lr=cfg.learning_rate,
            betas=cfg.betas,
            weight_decay=cfg.weight_decay,
        ),
        schedule=schedule,
        schedule_interval="step",
        ema=sam.EMA(decay=cfg.ema_decay, faster_decay_at_start=False),
        grad_clip=cfg.grad_clip,
        callbacks=callbacks,
        val_batch_size=1,
        device=device,
        distributed=distributed,
        # Each batch uses one task's input adapters; the other's get no gradient.
        find_unused_parameters=distributed is not None,
        seed=cfg.seed,
    )
    trainer.epochs = total // cfg.updates_per_epoch
    if cfg.resume is not None:
        # The objective's state holds replay entries and generator states,
        # which a weights-only load refuses. The run's own file: trusted.
        saved = torch.load(cfg.resume, map_location=device, weights_only=False)
        trainer.load_state_dict(saved)
        # Callbacks that count updates continue from the objective's count.
        for callback in callbacks:
            if isinstance(callback, SnapshotValidation | PostTraining):
                callback.updates = objective.updates
            if isinstance(callback, Checkpoint):
                callback.restore(saved)
    return trainer


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("config", type=Path)
    parser.add_argument("--output-dir", type=Path, help="overrides the config's")
    parser.add_argument("--resume", type=Path, help="a checkpoint to continue from")
    parser.add_argument(
        "--epochs", type=int, help="stop after this epoch (to test resuming)"
    )
    args = parser.parse_args(argv)
    with args.config.open() as f:  # a file, so that !include resolves
        values = yaml.safe_load(f)
    for key in ("output_dir", "resume"):
        if getattr(args, key) is not None:
            values[key] = getattr(args, key)
    cfg = TrainObsConfig.model_validate(values)
    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    (cfg.output_dir / "checkpoints").mkdir(exist_ok=True)
    logging.basicConfig(level=logging.INFO)
    # Distributed only under torchrun, which sets WORLD_SIZE. "auto" also tries
    # when the environment sets RANK alone, as Beta's container does, and fails.
    backend: Literal["nccl", "cuda", "cpu"] = (
        "nccl"
        if "WORLD_SIZE" in os.environ
        else "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )
    device, distributed = init_train_backend(backend)
    try:
        build_trainer(cfg, device, distributed).fit(args.epochs)
    finally:
        if distributed is not None:
            torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()
