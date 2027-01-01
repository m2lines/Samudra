# SPDX-FileCopyrightText: 2027 Samudra Authors
# SPDX-License-Identifier: Apache-2.0
"""Observation training on Samudra's public API: the six-hour LLC + observation task.

This is the first runnable step of porting ``samudra.observations`` to the library
(the paper port in ``obs_task.py`` was written before the API existed). It
reproduces the task of #1037: a learned initializer infers two full ocean states
from 29 six-hour frames of sea surface temperature and height, where they were
seen, plus ERA5 forcing; the evolution network then steps those states forward
six hours at a time for three days. Coarsened LLC4320 windows are scored on every
field at every step; observation windows are scored on SST and SSH once a day, at
midnight, the only times the daily products exist.

The pieces, in the order the file defines them:

- the networks, reused from ``samudra.models.surface_initialized`` with #1037's
  configurable history and domains;
- ``ObsContext``, a ``sam.StepContext`` extension carrying the batch's domain and
  each channel's wet-area weights;
- ``ObservationEmulator``, a ``sam.Emulator`` whose network is the evolution
  network and which owns the initializer that makes a rollout's first state;
- ``SnapshotBatch``, the data's own ``TrainBatch``;
- ``SnapshotEvidence``, the objective, written from the rollout recipe
  (``docs/concepts/rollout-recipe.md``);
- ``SnapshotArchive`` and ``SnapshotData``, which read #1037's prepared archive
  and hand the trainer a stage's loaders;
- ``SnapshotValidation``, the callback that scores the validation windows;
- ``build_trainer`` and ``main``, which assemble a ``sam.Trainer``.

Run it as ``python train_obs.py config.yaml``. ``check_m0.py`` compares its loss
with #1037's on one checkpoint and one window per source.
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
from samudra.callbacks import Checkpoint
from samudra.config import UNetBackboneConfig
from samudra.config_base import BaseConfig
from samudra.models.surface_initialized import Evolution, HistoryInitializer, make_unet
from samudra.objective import TrainBatchOutput, Window
from samudra.observations.archive import context_planes
from samudra.observations.constants import (
    CONTEXT_CHANNELS,
    MODEL_VARIABLES,
    OBSERVATION_FORCING_CHANNELS,
    STATE_HISTORY_STEPS,
    SURFACE_NAMES,
)
from samudra.observations.losses import structured_visibility
from samudra.observations.model_data import normalize_physical_fields
from samudra.utils.data import CanonicalReadRequest, LoadStats, XarrayCanonicalReader
from samudra.utils.train import CheckpointPaths

logger = logging.getLogger(__name__)

Source = Literal["llc", "obs"]
SOURCES: tuple[Source, ...] = ("llc", "obs")
DOMAIN: dict[Source, str] = {"llc": "llc", "obs": "observation"}
LLC_LEVELS = 51
LLC_STATE_NAMES = tuple(
    f"{variable}_{level}" for variable in MODEL_VARIABLES for level in range(LLC_LEVELS)
) + ("zos",)
# ERA5's eight fields, in the order #1037's preparation wrote them. Only their
# count reaches the networks; the names label the forcing channels.
ERA5_NAMES = tuple(f"era5_{i}" for i in range(OBSERVATION_FORCING_CHANNELS))
ARCHIVE_VERSION = "llc-obs-six-hour-v1"


# ---------------------------------------------------------------------------
# Networks
# ---------------------------------------------------------------------------


def identity_adapters(channels: int, domains: Sequence[str]) -> nn.ModuleDict:
    """One identity 1x1 projection per input domain (#1037's version of
    ``surface_initialized.identity_adapters``, which fixes the domains).
    """
    with torch.random.fork_rng(devices=[]):
        adapters = nn.ModuleDict()
        for domain in domains:
            layer = nn.Conv2d(channels, channels, 1)
            nn.init.dirac_(layer.weight)
            assert layer.bias is not None
            nn.init.zeros_(layer.bias)
            adapters[domain] = layer
    return adapters


class SurfaceInitializer(HistoryInitializer):
    """``HistoryInitializer`` with a history length and domains of its own.

    The library's fixes its history at 19 five-day steps and its domains at
    OM4 and observations; #1037 made both settings. ``forward`` is the
    library's. Parameter names match, so #1037's checkpoints load.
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
        domains: Sequence[str],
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
        self.input_adapters = identity_adapters(inputs, domains)


class NetworkConfig(BaseConfig):
    """#1037's ``model:`` block, less what this task fixes (shared ERA5 forcing)."""

    backbone: UNetBackboneConfig
    initializer_backbone: UNetBackboneConfig | None = None
    evolution_backbone: UNetBackboneConfig | None = None
    pad: Literal["circular", "constant", "reflect", "replicate"] = "circular"
    output_kernel_size: Literal[1, 3] = 1
    activation_checkpointing: bool = True
    history_steps: int = 29
    domains: tuple[str, ...] = ("llc", "observation")
    forcing_mode: Literal["shared_era5"] = "shared_era5"
    precision: Literal["fp32", "bf16"] = "fp32"

    def build(self) -> ObservationEmulator:
        names = LLC_STATE_NAMES
        forcing = OBSERVATION_FORCING_CHANNELS
        # The library's model builds the initializer under a forked RNG when it
        # has its own backbone, so the evolution network's initial weights
        # don't depend on it. Kept, so a run from scratch matches #1037's.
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
                domains=self.domains,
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
            self.domains,
        )
        return ObservationEmulator(
            evolution,
            initializer,
            names=names,
            domains=self.domains,
            activation_checkpointing=self.activation_checkpointing,
            precision=self.precision,
        )


# ---------------------------------------------------------------------------
# Context and emulator
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True, kw_only=True)
class ObsContext(sam.StepContext):
    """What every step of a batch shares, for this task.

    - ``domain``: which input adapters (and forcing encoder) the batch's
      windows go through: ``"llc"`` or ``"observation"``. A batch comes from
      one source.
    - ``wet_area``: each state channel's wet area, scaled so the largest is 1,
      ``(1, channels, y, x)``. The losses weight by it, and its support is
      each channel's wet mask.

    ``label_mask`` is that support. The library's derives it from the
    geometry's masks by depth level, which can't say that LLC's velocity
    and tracer cells differ at the same level.
    """

    domain: str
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
    six-hour step; each step needs the season and position planes at its
    time, passed as the keyword input ``context``.
    """

    inputs: ClassVar[tuple[str, ...]] = ("context",)

    def __init__(
        self,
        evolution: Evolution,
        initializer: SurfaceInitializer,
        *,
        names: Sequence[str],
        domains: Sequence[str],
        activation_checkpointing: bool,
        precision: Literal["fp32", "bf16"] = "fp32",
    ) -> None:
        super().__init__(
            evolution,
            out_channels=len(names),
            input_steps=STATE_HISTORY_STEPS,
            output_steps=1,
            precision=precision,
        )
        self.initializer = initializer
        self.names = tuple(names)
        self.domains = tuple(domains)
        self.surface = [self.names.index(name) for name in SURFACE_NAMES]
        self.activation_checkpointing = activation_checkpointing

    def _call(self, function: Callable[..., Tensor], *args: Any) -> Tensor:
        """Call a network, keeping activations for backward or recomputing them."""
        if self.training and self.activation_checkpointing and torch.is_grad_enabled():
            return checkpoint(function, *args, use_reentrant=False)
        return function(*args)

    def _check_domain(self, ctx: ObsContext) -> None:
        if ctx.domain not in self.domains:
            raise ValueError(f"domain {ctx.domain!r} is not one of {self.domains}")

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
        self._check_domain(ctx)
        with self.autocast():
            states = self._call(
                self.initializer,
                surface,
                forcing,
                context,
                ctx.label_mask[0],
                visible,
                ctx.domain,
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
        self._check_domain(ctx)
        states = state.history.unflatten(1, (self.input_steps, len(self.names)))
        output = self._call(
            self.network,
            states,
            forcing,
            inputs["context"],
            ctx.label_mask[0],
            ctx.domain,
        )
        return output, state.memory

    def states(self, state: sam.RolloutState) -> Tensor:
        """A rollout state's frames, ``(batch, 2, channels, y, x)``."""
        return state.history.unflatten(1, (self.input_steps, len(self.names)))


def load_reference_checkpoint(emulator: ObservationEmulator, path: Path) -> None:
    """Load a checkpoint of #1037's ``SurfaceInitializedModel``.

    Its evolution network becomes the emulator's ``network``; the
    initializer keeps its name. #1037's shared-ERA5 forcing encoders are
    identities, with no weights. Raises on any other missing or extra key.
    """
    saved = torch.load(path, map_location="cpu", weights_only=False)
    weights = saved.get("model", saved)
    renamed = {
        ("network." + key.removeprefix("evolution."))
        if key.startswith("evolution.")
        else key: value
        for key, value in weights.items()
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
      were seen, ``(batch, history + forecast, 2, y, x)``; 0 where unseen.
    - ``forcing``: ERA5 over the six hours before each frame,
      ``(batch, frames, 8, y, x)``.
    - ``contexts``: position and season planes at each frame,
      ``(batch, frames, 5, y, x)``.
    - ``initial_fields``, ``target_fields``: LLC's full state at the last two
      history frames and at each forecast frame; None for observations.
    - ``seed``: seeds the blocks hidden from the initializer's inputs.
    - ``steps``: the number of forecast frames, the model calls a window makes.
    """

    source: Source
    surface: Tensor
    validity: Tensor
    forcing: Tensor
    contexts: Tensor
    ctx: ObsContext
    seed: int
    steps: int
    initial_fields: Tensor | None = None
    target_fields: Tensor | None = None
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
        )

    def counts(self, world_size: int) -> sam.BatchCounts:
        windows = self.surface.shape[0] * world_size
        cells = int(self.ctx.label_mask[0, 0].numel())
        examples = windows * self.steps
        channels = self.ctx.label_mask.shape[1] if self.source == "llc" else 2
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
    seen in, averaged over channels (#1037's ``snapshot.masked_mse``).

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


class SnapshotEvidence:
    """The six-hour task's loss, written from the rollout recipe.

    The rollout starts from the initializer's two inferred frames
    (``emulator.initialize``, where the recipe calls ``start``), then steps
    as the recipe does. Each source has its own observation operator:

    - LLC: every field at every step, averaged within each variable (u, v,
      T, S, SSH), then across variables; and ``reconstruction``, the
      initializer's inferred subsurface against LLC's at the two initial
      frames.
    - observations: SST and SSH at every ``observation_stride``-th step
      (midnights), where seen.

    Both add ``completion``: the initializer's SST and SSH at the two
    initial frames, on the cells hidden from its inputs but observed.
    """

    metric_names: ClassVar[tuple[str, ...]] = ("forecast", "completion")
    reports_loss_per_channel: ClassVar[bool] = False

    def __init__(
        self,
        *,
        history_steps: int = 29,
        forecast_steps: int = 12,
        observation_stride: int = 4,
        completion_weight: float = 0.1,
        reconstruction_weight: float = 0.1,
    ) -> None:
        self.history_steps = history_steps
        self.forecast_steps = forecast_steps
        self.observation_stride = observation_stride
        self.completion_weight = completion_weight
        self.reconstruction_weight = reconstruction_weight

    def window(self, stage: sam.TrainStage) -> Window:
        return Window(steps=self.forecast_steps)

    def loss(self, emulator: sam.Emulator, batch: SnapshotBatch) -> TrainBatchOutput:
        # Objective.loss takes any Emulator: the protocol can't name the
        # emulator subclass an objective needs.
        assert isinstance(emulator, ObservationEmulator)
        parts = self.parts(emulator, batch)
        loss = parts["forecast"] + self.completion_weight * parts["completion"]
        if batch.source == "llc":
            loss = loss + self.reconstruction_weight * parts["reconstruction"]
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite snapshot objective")
        return TrainBatchOutput(
            loss,
            metrics={name: parts[name].detach() for name in self.metric_names},
        )

    def rollout(
        self, emulator: ObservationEmulator, batch: SnapshotBatch
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """The initial frames, every step's prediction, and the hidden and
        available surface masks of the history.
        """
        history, ctx = self.history_steps, batch.ctx
        if batch.surface.shape[1] != history + self.forecast_steps:
            raise ValueError(
                f"a window holds {history} history and {self.forecast_steps} "
                f"forecast frames, got {batch.surface.shape[1]}"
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
        predictions = []
        for step in range(history, history + self.forecast_steps):
            prediction, state = emulator.step(
                state, batch.forcing[:, step], ctx, context=batch.contexts[:, step]
            )
            predictions.append(prediction)
        return initial, torch.stack(predictions, 1), visible, available

    def parts(
        self, emulator: ObservationEmulator, batch: SnapshotBatch
    ) -> dict[str, Tensor]:
        history, ctx = self.history_steps, batch.ctx
        initial, prediction, visible, available = self.rollout(emulator, batch)
        surface = emulator.surface
        area = ctx.wet_area[0]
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
                self.forecast_steps,
                self.observation_stride,
                device=prediction.device,
            )
            parts["forecast"] = masked_mse(
                prediction[:, steps][:, :, surface],
                batch.surface[:, history + steps],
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
                    prediction[:, :, indices],
                    target,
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
    """#1037's prepared six-hour archive, and the coarsened LLC store it
    was prepared from.

    ``root`` holds ``COMPLETE.json`` (the preparation's record: version,
    splits, exclusions and every shard's checksum), ``grid.npz``,
    ``statistics.npz`` and the ERA5 shards; the daily SST and SSH shards
    are under the record's ``daily_root``. Every file read is checked
    against the record.
    """

    def __init__(
        self,
        root: Path,
        llc: Path,
        *,
        history_steps: int,
        forecast_steps: int,
        observation_stride: int,
        step_hours: int = 6,
    ) -> None:
        self.root = root
        self.history_steps = history_steps
        self.forecast_steps = forecast_steps
        self.observation_stride = observation_stride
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

    def offsets(self) -> np.ndarray:
        """Each frame's offset from the initialized time, history then forecast."""
        return np.arange(1 - self.history_steps, self.forecast_steps + 1) * self.step

    def _origins(self, source: Source, split: str) -> np.ndarray:
        """Indices of complete windows in the split (#1037's ``eligible_origins``)."""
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
        offsets = self.offsets()
        chosen = []
        for index in range(self.history_steps - 1, len(times) - self.forecast_steps):
            window = times[
                index - self.history_steps + 1 : index + self.forecast_steps + 1
            ]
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
            path, expected = (
                self.daily / relative,
                self.proof["surface_shards"][relative],
            )
        payload = path.read_bytes()
        if hashlib.sha256(payload).hexdigest() != expected:
            raise ValueError(f"{path} differs from its preparation")
        with np.load(io.BytesIO(payload), allow_pickle=False) as saved:
            return saved["values"].astype(np.float32)

    def context(self, source: Source) -> ObsContext:
        """The batch context for ``source``'s windows, on the CPU."""
        wet_area = self.grid["wet_area"]
        mask = wet_area > 0
        levels = [LLC_STATE_NAMES.index(f"thetao_{k}") for k in range(LLC_LEVELS)]
        geometry = sam.Geometry.from_grid(
            lat=torch.as_tensor(self.grid["lat"]),
            lon=torch.as_tensor(self.grid["lon"]),
            wet=torch.as_tensor(mask[levels]),
            thickness=torch.as_tensor(self.thickness),
            grid_type="gaussian",  # regular latitude-longitude: rectilinear
        )
        variables = sam.Variables.of(
            prognostic=LLC_STATE_NAMES,
            forcing=ERA5_NAMES,
            input_steps=STATE_HISTORY_STEPS,
            output_steps=1,
        )
        lat, lon = torch.as_tensor(self.grid["lat"]), torch.as_tensor(self.grid["lon"])
        return ObsContext(
            geometry=geometry,
            variables=variables,
            grid=sam.BatchGrid((lat, lon), (lat, lon)),
            domain=DOMAIN[source],
            wet_area=torch.as_tensor(wet_area / wet_area.max(), dtype=torch.float32)[
                None
            ],
        )

    def window(self, source: Source, origin: int) -> dict[str, np.ndarray]:
        """One window's arrays, as #1037's ``SnapshotSources.load`` built them."""
        times = self.times[origin] + self.offsets()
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

    def batch(self, source: Source, origin: int, seed: int) -> SnapshotBatch:
        """One window as a batch of one, on the CPU."""
        begin = time.perf_counter()
        arrays = self.window(source, origin)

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
            steps=self.forecast_steps,
            initial_fields=maybe("initial_fields"),
            target_fields=maybe("target_fields"),
            load_stats=LoadStats(time.perf_counter() - begin),
        )


@dataclasses.dataclass(frozen=True)
class PlannedWindow:
    source: Source
    origin: int
    seed: int


class _PlanDataset(torch.utils.data.Dataset):
    def __init__(self, archive: SnapshotArchive, plan: Sequence[PlannedWindow]) -> None:
        self.archive, self.plan = archive, list(plan)

    def __len__(self) -> int:
        return len(self.plan)

    def __getitem__(self, index: int) -> SnapshotBatch:
        item = self.plan[index]
        return self.archive.batch(item.source, item.origin, item.seed)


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

    def __iter__(self) -> Iterator[SnapshotBatch]:
        loader = torch.utils.data.DataLoader(
            _PlanDataset(self.archive, self.plan(self.epoch)),
            batch_size=None,
            shuffle=False,
            num_workers=self.workers,
            pin_memory=self.device.type == "cuda",
            persistent_workers=False,
        )
        for batch in loader:
            yield batch.to(self.device)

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
    """The trainer's data: a stage's loaders of ``SnapshotBatch``es.

    An epoch is ``updates_per_epoch`` optimizer updates. Each update takes
    ``accumulation`` fresh windows from one source, cycling through ``mix``
    update by update, as #1037 did. Origins and the hiding seeds are drawn
    from a generator seeded by the run's seed, the epoch and the rank, so
    each rank draws its own windows. Validation takes ``validation_windows``
    windows per source, evenly spaced through the validation split, the
    same every time.
    """

    def __init__(
        self,
        archive: SnapshotArchive,
        *,
        mix: Sequence[Source],
        accumulation: int,
        updates_per_epoch: int,
        validation_windows: int,
        workers: int = 4,
    ) -> None:
        self.archive = archive
        self.mix = tuple(mix)
        self.accumulation = accumulation
        self.updates_per_epoch = updates_per_epoch
        self.validation_windows = validation_windows
        self.workers = workers

    def train_plan(self, epoch: int, seed: int, rank: int) -> list[PlannedWindow]:
        rng = np.random.default_rng([seed, epoch, rank])
        plan = []
        for update in range(self.updates_per_epoch):
            source = self.mix[
                ((epoch - 1) * self.updates_per_epoch + update) % len(self.mix)
            ]
            origins = self.archive.origins[source, "train"]
            for _ in range(self.accumulation):
                origin = int(origins[rng.integers(len(origins))])
                plan.append(PlannedWindow(source, origin, int(rng.integers(2**31))))
        return plan

    def validation_plan(self) -> list[PlannedWindow]:
        plan = []
        for source in ("llc", "obs"):
            candidates = self.archive.origins[source, "validation"]
            count = self.validation_windows
            for index in np.unique(
                np.linspace(0, len(candidates) - 1, count, dtype=int)
            ):
                plan.append(PlannedWindow(source, int(candidates[index]), 0))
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
                f"the archive's windows have {self.archive.forecast_steps} forecast "
                f"steps, but the objective asked for {window.steps}"
            )
        rank = 0 if distributed is None else distributed.rank
        validation = self.validation_plan()
        return SnapshotLoaders(
            train=PlanLoader(
                self.archive,
                lambda epoch: self.train_plan(epoch, seed, rank),
                device,
                self.workers,
            ),
            val=PlanLoader(
                self.archive, lambda epoch: validation, device, self.workers
            ),
        )


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------


class SnapshotValidation(sam.Callback):
    """Scores the validation windows every ``every`` optimizer updates, into
    that batch's logs, where the checkpoint callback finds the score.

    For each source and lead (24, 48 and 72 h), the normalized RMSE of each
    scored channel, as #1037's ``snapshot_val/...`` metrics; the selection
    score is ``snapshot_val/obs/normalized_rmse/channel_mean``, the mean
    over SST and SSH of the RMSE aggregated over windows and leads. Each
    rank scores every window (there are few), so every rank agrees.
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
        with trainer.eval_weights():
            emulator.eval()
            for batch in trainer.val_loader:
                initial, prediction, _, available = self.objective.rollout(
                    emulator, batch
                )
                area = batch.ctx.wet_area[0]
                history = self.objective.history_steps
                if batch.source == "llc":
                    assert batch.target_fields is not None
                    channels, target = (
                        list(range(len(emulator.names))),
                        batch.target_fields,
                    )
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
        for source in ("llc", "obs"):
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


class TrainObsConfig(BaseConfig):
    """A run: the archive, the networks, the objective's weights and the recipe."""

    snapshots: Path
    llc: Path
    output_dir: Path
    model: NetworkConfig
    seed: int = 1729
    mix: tuple[Source, ...] = ("llc", "obs")
    updates: int = pydantic.Field(default=10000, ge=1)
    updates_per_epoch: int = pydantic.Field(default=500, ge=1)
    accumulation: int = pydantic.Field(default=8, ge=1)
    learning_rate: float = 1e-4
    betas: tuple[float, float] = (0.9, 0.95)
    weight_decay: float = 0.01
    ema_decay: float = 0.9930924954370359
    grad_clip: float = 1.0
    completion_weight: float = 0.1
    reconstruction_weight: float = 0.1
    observation_stride: int = 4
    forecast_steps: int = 12
    validation_windows: int = 8
    validate_every: int = 100
    workers: int = 4
    init_from: Path | None = None  # a #1037 checkpoint to start from


def build_trainer(cfg: TrainObsConfig, device: torch.device) -> sam.Trainer:
    archive = SnapshotArchive(
        cfg.snapshots,
        cfg.llc,
        history_steps=cfg.model.history_steps,
        forecast_steps=cfg.forecast_steps,
        observation_stride=cfg.observation_stride,
    )
    emulator = cfg.model.build()
    if cfg.init_from is not None:
        load_reference_checkpoint(emulator, cfg.init_from)
    objective = SnapshotEvidence(
        history_steps=cfg.model.history_steps,
        forecast_steps=cfg.forecast_steps,
        observation_stride=cfg.observation_stride,
        completion_weight=cfg.completion_weight,
        reconstruction_weight=cfg.reconstruction_weight,
    )
    data = SnapshotData(
        archive,
        mix=cfg.mix,
        accumulation=cfg.accumulation,
        updates_per_epoch=cfg.updates_per_epoch,
        validation_windows=cfg.validation_windows,
        workers=cfg.workers,
    )
    epochs = math.ceil(cfg.updates / cfg.updates_per_epoch)
    stage = sam.TrainStage(
        index=0,
        length=cfg.forecast_steps,
        batch_size=1,
        gradient_accumulation_steps=cfg.accumulation,
    )
    selection = "snapshot_val/obs/normalized_rmse/channel_mean"
    checkpoint = Checkpoint(
        CheckpointPaths(cfg.output_dir / "checkpoints"),
        monitor=selection,
        identity={"metric": selection, "windows": cfg.validation_windows},
        monitor_every=None,
        save_every=1,
    )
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
        ema=sam.EMA(decay=cfg.ema_decay, faster_decay_at_start=False),
        grad_clip=cfg.grad_clip,
        callbacks=[
            SnapshotValidation(objective, every=cfg.validate_every),
            JsonLines(cfg.output_dir / "metrics.jsonl"),
            checkpoint,
        ],
        val_batch_size=1,
        device=device,
        seed=cfg.seed,
    )
    trainer.epochs = epochs
    return trainer


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("config", type=Path)
    args = parser.parse_args(argv)
    cfg = TrainObsConfig.model_validate(yaml.safe_load(args.config.read_text()))
    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    build_trainer(cfg, device).fit()


if __name__ == "__main__":
    main()
