# SPDX-FileCopyrightText: 2027 Samudra Authors
# SPDX-License-Identifier: Apache-2.0
"""The six-hour LLC + observation task.

Its latest recipe is on ``experiment/llc-obs-multistep-finetune`` (#1179, code
at 3951a48a5), which grew out of #1037: a learned initializer infers two full
ocean states from 29 six-hour frames of sea surface temperature and height,
where they were seen, plus ERA5 forcing; the evolution network then steps those
states forward six hours at a time. Coarsened LLC4320 windows are scored on
every field at every step; observation windows are scored on SST and SSH once
a day, at midnight, the only times the daily products exist.

The recipe's parts, each a setting here as there:

- the evolution network predicts whole states, or increments in units of each
  channel's typical six-hour change (``model.residual: increment_rms``, the
  library's ``Increments`` target);
- forecast errors are compared in normalized state units, or in the
  increments' units (``forecast_loss_units``);
- replay: some examples of each update continue a trajectory from the model's
  own stored states, the next training window on, up to 18 days out;
- the training window may be any whole number of days (multi-step
  fine-tuning lengthens it stage by stage); validation always scores three
  days.

The pieces: ``SnapshotBatch`` and ``ReplaySlot`` (the data's own
``TrainBatch`` types), ``SnapshotEvidence`` (the objective, written from the
rollout recipe, which also keeps the replay pools), ``SnapshotArchive`` and
``SnapshotData`` (the prepared archive, and a stage's loaders),
``SnapshotValidation``, and ``SixHourTask``, the ``task:`` block of a
``train_obs.py`` config.
"""

from __future__ import annotations

import dataclasses
import functools
import hashlib
import io
import json
import math
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any, ClassVar, Literal

import numpy as np
import pandas as pd
import torch
import xarray as xr
from obs_common import (
    NetworkConfig,
    ObsContext,
    ObservationEmulator,
    PlanLoader,
    PlanLoaders,
    ReplayConfig,
    SharedReplay,
    deal,
)
from torch import Tensor

import samudra as sam
from samudra.config_base import BaseConfig
from samudra.objective import TrainBatchOutput, Window
from samudra.observations.archive import context_planes
from samudra.observations.constants import (
    FORECAST_STEPS,
    MODEL_VARIABLES,
    STATE_HISTORY_STEPS,
    SURFACE_NAMES,
)
from samudra.observations.losses import structured_visibility
from samudra.observations.model_data import normalize_physical_fields
from samudra.observations.replay import ReplayEntry
from samudra.utils.data import CanonicalReadRequest, LoadStats, XarrayCanonicalReader

Source = Literal["llc", "obs"]

SOURCES: tuple[Source, ...] = ("llc", "obs")
TASK: dict[Source, str] = {"llc": "llc", "obs": "observation"}
LLC_LEVELS = 51
LLC_STATE_NAMES = tuple(
    f"{variable}_{level}" for variable in MODEL_VARIABLES for level in range(LLC_LEVELS)
) + ("zos",)
# ERA5's eight fields, in the order the preparation wrote them. Only their count
# reaches the networks; the names label the forcing channels.
ERA5_NAMES = tuple(f"era5_{i}" for i in range(8))
ARCHIVE_VERSION = "llc-obs-six-hour-v1"
VALIDATION_STEPS = 12  # In-training validation scores 24, 48 and 72 h.
STEPS_PER_DAY = 4
# The latest a replayed window may start, in days after its trajectory's
# origin. The reference allows (73 - 1) // forecast_steps windows, 73 being the
# five-day task's steps in a year, so a start at most 72 six-hour steps out;
# the replay pool refuses later ones.
MAX_REPLAY_START_DAYS = (FORECAST_STEPS - 1) // STEPS_PER_DAY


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
    example: int = 0  # its number among its update's examples, across ranks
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
    example: int = 0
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
    in update N + 2. The pools are the same on every rank (``SharedReplay``);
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
        accumulation: int = 1,
        fresh_examples: int = 1,
        replay_start_days: int = MAX_REPLAY_START_DAYS,
        seed: int = 0,
        rank: int = 0,
    ) -> None:
        if not 0 <= replay_start_days <= MAX_REPLAY_START_DAYS:
            raise ValueError(
                f"replay_start_days must lie in [0, {MAX_REPLAY_START_DAYS}]"
            )
        if replay != (fresh_examples < accumulation):
            raise ValueError("replay is on exactly when some examples aren't fresh")
        self.archive = archive
        self.history_steps = history_steps
        self.forecast_steps = forecast_steps
        self.observation_stride = observation_stride
        self.completion_weight = completion_weight
        self.reconstruction_weight = reconstruction_weight
        self.forecast_loss_units = forecast_loss_units
        self.replay = replay
        self.max_window = replay_start_days * STEPS_PER_DAY // forecast_steps
        self.shared = SharedReplay(
            SOURCES,
            seed=seed,
            per_month=replay_per_month,
            max_age=replay_max_age,
            accumulation=accumulation,
            fresh=fresh_examples,
        )
        self.rng = np.random.default_rng([seed, 7, rank])
        self.updates = 0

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
        self.shared.seen(batch.source)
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
        if not 0 <= window <= self.max_window:
            return None
        shifted = origin + window * self.forecast_steps
        train = self.archive.origins[source, "train"]
        position = int(np.searchsorted(train, shifted))
        if position == len(train) or train[position] != shifted:
            return None
        return shifted

    def fill(self, slot: ReplaySlot, device: torch.device) -> SnapshotBatch:
        """Read the window a replay slot stands for, on ``device``."""
        entry = self.shared.draw(slot.source, self.updates, slot.example)
        if entry is None:
            train = self.archive.origins[slot.source, "train"]
            origin = int(train[self.rng.integers(len(train))])
            batch = self.archive.batch(
                slot.source, origin, slot.seed, steps=self.forecast_steps
            )
            return dataclasses.replace(batch, example=slot.example).to(device)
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
            example=slot.example,
        ).to(device)

    def _remember(self, batch: SnapshotBatch, final: Tensor) -> None:
        window = batch.window + 1
        if self.continuation(batch.source, batch.origin, window) is None:
            return
        self.shared.remember(
            batch.example,
            ReplayEntry(
                batch.source,
                batch.origin,
                window,
                window * self.forecast_steps,
                self.updates if batch.origin_update is None else batch.origin_update,
                final,
            ),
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
        assert isinstance(emulator, ObservationEmulator)
        emulator.record_update(TASK[batch.source])
        self.shared.step(self.updates)
        self.updates += 1

    def state_dict(self) -> dict[str, Any]:
        return {
            "updates": self.updates,
            "rng": self.rng.bit_generator.state,
            "replay": self.shared.state_dict(),
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.updates = state["updates"]
        self.rng.bit_generator.state = state["rng"]
        self.shared.load_state_dict(state["replay"])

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
        area = ctx.weights[0]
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
        self.thickness = self._thickness()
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

    def _thickness(self) -> np.ndarray:
        """Each level's thickness, from the preparation's grid (the coarsened
        LLC store has no vertical coordinate).
        """
        values = np.asarray(self.grid.get("thickness"), dtype=np.float64)
        if values.shape != (LLC_LEVELS,) or not (values > 0).all():
            raise ValueError(
                f"grid.npz needs {LLC_LEVELS} positive level thicknesses, got "
                f"shape {values.shape}"
            )
        return values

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
            weights=torch.as_tensor(wet_area / wet_area.max(), dtype=torch.float32)[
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
    example: int = 0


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
        examples = deal(self.accumulation, rank, world_size)
        rng = np.random.default_rng([seed, epoch, rank])
        steps = self.archive.forecast_steps
        plan = []
        for index in range(self.updates_per_epoch):
            source = self.source_at((epoch - 1) * self.updates_per_epoch + index)
            origins = self.archive.origins[source, "train"]
            for example in examples:
                origin = int(origins[rng.integers(len(origins))])
                window_seed = int(rng.integers(2**31))
                replay = example >= self.fresh
                plan.append(
                    PlannedWindow(source, origin, window_seed, steps, replay, example)
                )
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
    ) -> PlanLoaders:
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
        return PlanLoaders(
            train=PlanLoader(
                self.read,
                lambda epoch: self.train_plan(epoch, seed, rank, world_size),
                device,
                self.workers,
            ),
            val=PlanLoader(self.read, lambda epoch: validation, device, self.workers),
        )

    def read(self, item: PlannedWindow) -> SnapshotBatch | ReplaySlot:
        if item.replay:
            grid = self.archive.grid["wet_area"].shape[-2:]
            return ReplaySlot(
                item.source, item.seed, item.steps, tuple(grid), item.example
            )
        batch = self.archive.batch(
            item.source, item.origin, item.seed, steps=item.steps
        )
        return dataclasses.replace(batch, example=item.example)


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
                if not emulator.trained(batch.ctx.task):
                    continue  # an obs-only run's LLC path: nothing to score
                rollout = self.objective.rollout(emulator, batch)
                prediction, available = rollout.prediction, rollout.available
                area = batch.ctx.weights[0]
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
            if not rmse:
                continue
            metrics[f"snapshot_val/{source}/normalized_rmse/channel_mean"] = float(
                np.mean(rmse)
            )
        score = metrics["snapshot_val/obs/normalized_rmse/channel_mean"]
        if not math.isfinite(score):
            raise FloatingPointError("nonfinite selection score")
        self.best = min(self.best, score)
        metrics["snapshot_val/best"] = self.best
        return metrics


class SixHourTask(BaseConfig):
    """The ``task:`` block of a six-hour run: the archive, the windows and the
    objective's settings. Defaults are the base recipe's (Beta job 249899).
    """

    kind: Literal["six_hour"] = "six_hour"
    snapshots: Path
    llc: Path
    increment_rms: Path | None = None
    mix: tuple[Source, ...] = ("llc", "obs")
    post_training_mix: tuple[Source, ...] = ("obs",)
    forecast_steps: int = 12
    observation_stride: int = 4
    completion_weight: float = 0.1
    reconstruction_weight: float = 0.1
    forecast_loss_units: Literal["state", "head"] = "state"
    replay: ReplayConfig = ReplayConfig()
    # The latest a replayed window may start, in days after its trajectory's
    # origin (the reference's 18; at most 18).
    replay_start_days: int = MAX_REPLAY_START_DAYS
    validation_windows: int = 8
    workers: int = 4

    selection: ClassVar[str] = "snapshot_val/obs/normalized_rmse/channel_mean"

    def build(
        self,
        model: NetworkConfig,
        *,
        accumulation: int,
        fresh_examples: int,
        updates_per_epoch: int,
        main_updates: int,
        post_training_updates: int,
        validate_every: int,
        seed: int,
        rank: int,
    ) -> tuple[ObservationEmulator, SnapshotEvidence, SnapshotData, sam.Callback]:
        """The emulator, objective, data and validation callback of a run."""
        if self.forecast_steps % self.observation_stride:
            raise ValueError("forecast_steps must be whole days")
        if (model.residual is None) != (self.increment_rms is None):
            raise ValueError("model.residual and task.increment_rms go together")
        archive = SnapshotArchive(
            self.snapshots,
            self.llc,
            history_steps=model.history_steps,
            forecast_steps=self.forecast_steps,
            increment_rms=self.increment_rms,
        )
        emulator = model.build(LLC_STATE_NAMES, archive.increment_scale)
        objective = SnapshotEvidence(
            archive,
            history_steps=model.history_steps,
            forecast_steps=self.forecast_steps,
            observation_stride=self.observation_stride,
            completion_weight=self.completion_weight,
            reconstruction_weight=self.reconstruction_weight,
            forecast_loss_units=self.forecast_loss_units,
            replay=fresh_examples < accumulation,
            replay_per_month=self.replay.per_month,
            replay_max_age=self.replay.max_age,
            accumulation=accumulation,
            fresh_examples=fresh_examples,
            replay_start_days=self.replay_start_days,
            seed=seed,
            rank=rank,
        )
        post = post_training_updates > 0
        data = SnapshotData(
            archive,
            mix=self.mix,
            post_mix=self.post_training_mix if post else None,
            post_from=main_updates if post else None,
            accumulation=accumulation,
            fresh=fresh_examples,
            updates_per_epoch=updates_per_epoch,
            validation_windows=self.validation_windows,
            workers=self.workers,
        )
        return (
            emulator,
            objective,
            data,
            SnapshotValidation(objective, every=validate_every),
        )
