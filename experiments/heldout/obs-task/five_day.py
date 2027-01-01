# SPDX-FileCopyrightText: 2027 Samudra Authors
# SPDX-License-Identifier: Apache-2.0
"""The five-day OM4 + observation task.

Its latest recipe is on ``experiment/om4-obs-best`` (#1086, trained at
cb83b5afd): a learned initializer infers two full ocean states from 19
five-day steps of sea surface temperature and height, where they were seen,
plus forcing; the evolution network then steps those states forward five days
at a time. A training window is a calendar month (six or seven steps).

- Observation windows are scored on SST and SSH at every step and on the IAP
  temperature and salinity profiles as a calendar-month mean, with
  ``reconstruction`` comparing the initializer's monthly mean with the same
  profiles.
- OM4 windows are scored on every field at every step, averaged within each
  variable; their initializer sees SST and SSH only where a random observed
  month saw them (borrowed coverage), and ``reconstruction`` compares its
  interior with OM4's.
- Both add ``completion``: the initializer's SST and SSH at the two initial
  steps, on cells hidden from its inputs but observed.

Replay continues a trajectory into its next calendar month from the states its
previous month ended in, up to a year out. Post-training may chain several
months per example with gradients through the chain
(``post_training_rollout_months``). Validation rolls the averaged weights out
for a year from one origin and scores SST, SSH and the monthly profiles.

The observation months and OM4's are read by ``samudra.observations``'
``Samples`` and ``ModelMonths``, which stay until that package is removed.
"""

from __future__ import annotations

import dataclasses
import functools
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
from samudra.observations.archive import SPLITS
from samudra.observations.constants import (
    FORECAST_STEPS,
    HISTORY_STEPS,
    INITIAL_STATE_START,
    LAST_HISTORY_STEP,
    MAX_REPLAY_MONTHS,
    MODEL_DEPTHS,
    OBSERVED_DEPTHS,
    STATE_NAMES,
    SURFACE_CHANNELS,
    SURFACE_NAMES,
)
from samudra.observations.evaluate import AnnualObservationEvaluator
from samudra.observations.intervals import replay_month
from samudra.observations.losses import balanced_loss, completion_loss, corrupt_sample
from samudra.observations.model_data import ModelMonths
from samudra.observations.replay import ReplayEntry, states_at
from samudra.observations.samples import Samples
from samudra.utils.data import LoadStats

Source = Literal["obs", "om4"]
SOURCES: tuple[Source, ...] = ("obs", "om4")
TASK: dict[Source, str] = {"obs": "observation", "om4": "om4-family"}
Origin = str | int  # An observed calendar month, or an index into OM4's months.
Sample = dict[str, Any]  # The reference's ForecastSample: tensors and metadata.
FORCING_NAMES = {
    "obs": tuple(f"era5_{i}" for i in range(8)),
    "om4": ("tauuo", "tauvo", "hfds"),
}
SELECTION = "rollout_val/365d/normalized_rmse/channel_mean"


# ---------------------------------------------------------------------------
# Sources
# ---------------------------------------------------------------------------


class UnitSamples(Samples):
    """``Samples`` with the residual head's units, as on the reference branch:
    the increment scale q, and forecast errors divided by the loss scale.
    """

    def __init__(self, *args: Any, increment_rms: Path | None, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.increment_scale = (
            None if increment_rms is None else self.load_increment_scale(increment_rms)
        )

    def load_increment_scale(self, path: Path) -> Tensor:
        """Q = tau / sigma: tau from OM4's increment RMS over wet cells, sigma
        the observation normalization's std.
        """
        with xr.open_zarr(path, chunks=None) as store:
            if store.attrs.get("over") != "wet":
                raise ValueError(f"{path} must be an increment RMS over wet cells")
            missing = [name for name in self.names if name not in store]
            if missing:
                raise ValueError(f"{path} lacks state channels {missing}")
            tau = np.array([store[name].item() for name in self.names])
        scale = tau / self.grid["std"]
        if not np.isfinite(scale).all() or not (scale > 0).all():
            raise ValueError(f"{path} has a nonpositive or nonfinite increment RMS")
        return torch.as_tensor(scale, dtype=torch.float32)

    def interior_loss(  # type: ignore[override]
        self,
        monthly_normalized: Tensor,
        sample: Sample,
        units: Tensor | None = None,
    ) -> Tensor:
        """Monthly T/S error; ``units`` divides it per channel (forecasts only)."""
        physical = self.physical(monthly_normalized[:, None])[:, 0, self.ts_indices]
        scale = self.ts_scale
        if units is not None:
            scale = scale * units[self.ts_indices].view(1, -1, 1, 1)
        channel, present = self.masked_channel_mse(
            physical, sample["interior"], self.ts_mask, scale
        )
        groups = []
        for region in (
            slice(0, OBSERVED_DEPTHS),
            slice(OBSERVED_DEPTHS, len(self.ts_indices)),
        ):
            values, valid = channel[:, region], present[:, region]
            if not valid.any():
                raise ValueError("Missing thermohaline group")
            groups.append(values[valid].mean())
        return (groups[0] + groups[1]) / 2

    def forecast_losses(  # type: ignore[override]
        self, prediction: Tensor, sample: Sample, units: Tensor | None = None
    ) -> dict[str, Tensor]:
        """Monthly T/S and five-day SST/SSH errors, divided per channel by
        ``units``, the residual head's loss scale (None for whole states).
        """
        weights = sample["month_weights"]
        monthly = (prediction * weights[None, :, None, None, None]).sum(1)
        interior = self.interior_loss(monthly, sample, units)
        surface = self.physical(prediction)[:, :, self.surface_indices]
        scale = self.surface_scale
        if units is not None:
            scale = scale * units[self.surface_indices].view(1, 1, -1, 1, 1)
        errors, present = self.masked_channel_mse(
            surface, sample["raw_surface"], self.mask[self.surface_indices], scale
        )
        groups = []
        for channel in range(len(SURFACE_NAMES)):
            values, valid = errors[:, :, channel], present[:, :, channel]
            if not valid.any():
                raise ValueError("Missing forecast surface group")
            groups.append(values[valid].mean())
        return {"monthly_ts": interior, "sst": groups[0], "ssh": groups[1]}


class MonthSources:
    """The reference's ``Sources``: observed months and OM4's, with one
    observation normalization, read on the CPU.
    """

    def __init__(
        self, obs: UnitSamples, om4: ModelMonths | None, thickness: Sequence[float]
    ) -> None:
        self.obs, self.om4 = obs, om4
        self.thickness = tuple(thickness)
        self.paths = obs.paths("train")
        expected = [str(m) for m in pd.period_range(*SPLITS["train"], freq="M")]
        if [p.stem for p in self.paths] != expected:
            raise ValueError("Observation training cohort is incomplete")

    def model(self, source: Source) -> ModelMonths:
        if source != "om4" or self.om4 is None:
            raise ValueError(f"no simulation months for {source}")
        return self.om4

    def fresh_origin(self, source: Source, rng: np.random.Generator) -> Origin:
        if source == "obs":
            return self.paths[int(rng.integers(len(self.paths)))].stem
        return int(rng.integers(len(self.model(source).windows)))

    def layout(self, source: Source, origin: Origin, month: int) -> Any:
        """The month's leads, or None past the source's horizon."""
        if month >= MAX_REPLAY_MONTHS:
            return None
        if source != "obs":
            return self.model(source).continuation_layout(int(origin), month)
        assert isinstance(origin, str)
        target = pd.Timestamp(origin) + pd.DateOffset(months=month)
        if not SPLITS["train"][0] <= target.strftime("%Y-%m") <= SPLITS["train"][1]:
            return None
        start, stop, next_start = replay_month(origin, target)
        if stop > FORECAST_STEPS:
            return None
        return dict(start_lead=start, end_lead=stop, next_start_lead=next_start)

    def load(self, source: Source, origin: Origin, month: int = 0) -> Sample:
        if source == "obs":
            assert isinstance(origin, str)
            target = pd.Timestamp(origin) + pd.DateOffset(months=month)
            if month:
                sample = dict(
                    self.obs.trajectory(
                        origin, target_month=target.strftime("%Y-%m-%d"), split="train"
                    )
                )
            else:
                sample = dict(
                    self.obs.load(
                        self.obs.root / "train" / (target.strftime("%Y-%m") + ".npz")
                    )
                )
                layout = self.layout(source, origin, month)
                if layout is None:
                    raise ValueError(
                        "Observation window is outside the training cohort"
                    )
                sample.update(layout)
            sample["mask"] = self.obs.mask
            return sample
        raw = self.model(source).continuation(int(origin), month, self.obs.device)
        fields = raw["fields"]
        return {
            "mask": raw["mask"],
            "contexts": raw["contexts"],
            "start_lead": raw["start_lead"],
            "end_lead": raw["end_lead"],
            "next_start_lead": raw["next_start_lead"],
            "initial_fields": fields[:, INITIAL_STATE_START:HISTORY_STEPS],
            "target_fields": fields[:, HISTORY_STEPS:],
            "surface": fields[:, :, SURFACE_CHANNELS],
            "forcing": raw["forcing"],
            "month_weights": raw["weights"],
            "validity": raw["mask"][SURFACE_CHANNELS]
            .bool()
            .expand_as(fields[:, :, SURFACE_CHANNELS]),
        }

    def auxiliary(
        self, source: Source, origin: Origin, month: int, sample: Sample
    ) -> Sample:
        """The window the initializer reads: the month's own observed window
        for a replayed observation month, the sample itself otherwise.
        """
        if source != "obs" or month == 0:
            return sample
        assert isinstance(origin, str)
        target = pd.Timestamp(origin) + pd.DateOffset(months=month)
        result = dict(
            self.obs.load(self.obs.root / "train" / (target.strftime("%Y-%m") + ".npz"))
        )
        result["mask"] = self.obs.mask
        return result

    def chain(
        self, source: Source, origin: Origin, month: int, months: int
    ) -> list[tuple[Sample, Sample]]:
        """Up to ``months`` consecutive months from ``month``, each a sample and
        its auxiliary window, stopping where the source has no further month.
        """
        links = []
        for current in range(month, month + months):
            if current > month and self.layout(source, origin, current) is None:
                break
            sample = self.load(source, origin, current)
            following = self.layout(source, origin, current + 1)
            if (
                following is not None
                and following["start_lead"] != sample["next_start_lead"]
            ):
                raise ValueError("Replay boundary differs from next month's input time")
            links.append((sample, self.auxiliary(source, origin, current, sample)))
        return links


def move(value: Any, device: torch.device) -> Any:
    """Tensors in a sample, on ``device``; everything else as it is."""
    if isinstance(value, Tensor):
        return value.to(device, non_blocking=True)
    if isinstance(value, dict):
        return {k: move(v, device) for k, v in value.items()}
    return value


# ---------------------------------------------------------------------------
# Batches and the objective
# ---------------------------------------------------------------------------


@dataclasses.dataclass
class MonthBatch:
    """One example: a trajectory's months, each a sample (the forecast's
    targets and forcing) and an auxiliary window (what the initializer reads).

    - ``links``: the months, in order; more than one only in post-training.
    - ``coverage``: for OM4, a random observed month's SST and SSH validity,
      ``(1, frames, 2, y, x)``, which hides what observations wouldn't see.
    - ``origin``, ``month``: the trajectory's first month and the first link's
      place in it.
    - ``cached``: for a continuation, the two states the previous month ended
      in; ``origin_update`` the update the trajectory started at.
    """

    source: Source
    links: list[tuple[Sample, Sample]]
    coverage: Tensor | None
    ctx: ObsContext
    seed: int
    origin: Origin
    month: int = 0
    example: int = 0  # its number among its update's examples, across ranks
    cached: Tensor | None = None
    origin_update: int | None = None
    load_stats: LoadStats | None = None

    def to(self, device: torch.device) -> MonthBatch:
        return dataclasses.replace(
            self,
            links=[(move(s, device), move(a, device)) for s, a in self.links],
            coverage=move(self.coverage, device),
            ctx=self.ctx.to(device),
            cached=move(self.cached, device),
        )

    def counts(self, world_size: int) -> sam.BatchCounts:
        steps = sum(s["forcing"].shape[1] - HISTORY_STEPS for s, _ in self.links)
        return _counts(world_size, steps, self.ctx.label_mask.shape[-2:])


@dataclasses.dataclass
class MonthSlot:
    """An example the objective fills from its replay pool (or fresh, if the
    pool is empty), which the loader can't read ahead.
    """

    source: Source
    seed: int
    coverage: Origin | None
    months: int
    grid: tuple[int, int]
    example: int = 0
    load_stats: LoadStats | None = None

    def counts(self, world_size: int) -> sam.BatchCounts:
        return _counts(world_size, 6 * self.months, self.grid)


def _counts(windows: int, steps: int, grid: Sequence[int]) -> sam.BatchCounts:
    cells = int(np.prod(grid))
    examples = windows * steps
    return sam.BatchCounts(
        sample_windows=windows,
        model_examples=examples,
        output_grid_cells=examples * cells,
        target_values=examples * cells * len(STATE_NAMES),
    )


class LossWeights(BaseConfig):
    """The reference's ``loss:`` block."""

    monthly_ts: float = 0.5
    sst: float = 0.25
    ssh: float = 0.25
    reconstruction: float = 0.1
    completion: float = 0.1


class MonthlyEvidence:
    """The five-day task's loss: the reference's ``objective``, written from
    the rollout recipe.

    An example forecasts one calendar month, or in post-training a chain of
    months with gradients between them (the loss is their mean). Each month
    starts from the initializer's inferred state, or from the states the
    previous month ended in (the trajectory's cached states, or the chain's).
    With ``replay``, the objective keeps a pool per source, the same on every
    rank (``SharedReplay``); update N's final states can first be drawn in
    update N + 2, as the reference plans.
    """

    metric_names: ClassVar[tuple[str, ...]] = ("completion", "reconstruction")
    reports_loss_per_channel: ClassVar[bool] = False

    def __init__(
        self,
        sources: MonthSources,
        *,
        weights: LossWeights,
        replay: bool,
        replay_per_month: int = 2,
        replay_max_age: int = 250,
        accumulation: int = 1,
        fresh_examples: int = 1,
        seed: int = 0,
        rank: int = 0,
    ) -> None:
        if replay != (fresh_examples < accumulation):
            raise ValueError("replay is on exactly when some examples aren't fresh")
        self.sources = sources
        self.weights = weights
        self.replay = replay
        self.shared = SharedReplay(
            SOURCES,
            seed=seed,
            per_month=replay_per_month,
            max_age=replay_max_age,
            accumulation=accumulation,
            fresh=fresh_examples,
        )
        self.rng = np.random.default_rng([seed, 11, rank])
        self.updates = 0
        self._data: UnitSamples | None = None

    def window(self, stage: sam.TrainStage) -> Window:
        return Window(steps=7)  # A calendar month: six or seven steps.

    def loss(
        self, emulator: sam.Emulator, batch: MonthBatch | MonthSlot
    ) -> TrainBatchOutput:
        assert isinstance(emulator, ObservationEmulator)
        if isinstance(batch, MonthSlot):
            batch = self.fill(batch, emulator.device)
        loss, parts, states = self.example(emulator, batch)
        self.shared.seen(batch.source)
        if self.replay:
            self._remember(batch, states)
        return TrainBatchOutput(
            loss, metrics={name: parts[name] for name in self.metric_names}
        )

    def example(
        self, emulator: ObservationEmulator, batch: MonthBatch
    ) -> tuple[Tensor, dict[str, Tensor], Tensor]:
        """An example's loss (the mean over its months), its parts (detached,
        averaged over months) and the detached states its last month ended in
        (the reference's ``pipeline.Objective``).
        """
        if self._data is None or self._data.device != emulator.device:
            self._data = self.sources.obs.to(emulator.device)  # type: ignore[assignment]
        chained = len(batch.links) > 1
        states = batch.cached
        losses: list[Tensor] = []
        totals: dict[str, Tensor] = {}
        for sample, auxiliary in batch.links:
            loss, parts, states = self.month(
                emulator, batch, sample, auxiliary, cached=states, keep_graph=chained
            )
            losses.append(loss)
            for key, value in parts.items():
                totals[key] = totals.get(key, 0) + value.detach() / len(batch.links)
        assert states is not None
        return torch.stack(losses).mean(), totals, states.detach()

    def month(
        self,
        emulator: ObservationEmulator,
        batch: MonthBatch,
        sample: Sample,
        auxiliary: Sample,
        *,
        cached: Tensor | None,
        keep_graph: bool,
    ) -> tuple[Tensor, dict[str, Tensor], Tensor]:
        """One month's loss, its parts, and the states the next month starts
        from (the reference's ``objective``).
        """
        data, ctx, source = self._data, batch.ctx, batch.source
        assert data is not None
        auxiliary = corrupt_sample(auxiliary, batch.seed)  # type: ignore[type-var]
        if source != "obs":
            assert batch.coverage is not None, "OM4 needs observed coverage"
            visible = auxiliary["validity"].clone()
            visible[:, :HISTORY_STEPS] &= batch.coverage[:, :HISTORY_STEPS].bool()
            auxiliary["validity"] = visible
            auxiliary["surface"] = torch.where(visible, auxiliary["surface"], 0)
            auxiliary["completion_valid"] = (
                sample["mask"][SURFACE_CHANNELS]
                .bool()
                .expand_as(visible[:, INITIAL_STATE_START:HISTORY_STEPS])
                & ~visible[:, INITIAL_STATE_START:HISTORY_STEPS]
            )
        initial = emulator.states(self.initialize(emulator, auxiliary, ctx))
        if cached is None:
            start, forcing, contexts = (
                initial,
                auxiliary["forcing"],
                auxiliary["contexts"],
            )
        else:
            start = (cached if keep_graph else cached.detach()).to(initial.device)
            forcing, contexts = sample["forcing"], sample["contexts"]
        state = sam.RolloutState(start.flatten(1, 2))
        predictions = []
        for step in range(HISTORY_STEPS, forcing.shape[1]):
            prediction, state = emulator.step(
                state, forcing[:, step], ctx, context=contexts[:, step]
            )
            predictions.append(prediction)
        prediction = torch.stack(predictions, 1)
        parts = {
            "completion": completion_loss(
                initial[:, :, SURFACE_CHANNELS],
                auxiliary["completion_target"],
                auxiliary["completion_valid"],
                data.grid["lat"],
            )
        }
        units = emulator.loss_scale()
        w = self.weights
        if source == "obs":
            parts.update(data.forecast_losses(prediction, sample, units))
            reconstructed = self.reconstruct_month(emulator, auxiliary, ctx)
            parts["reconstruction"] = data.interior_loss(reconstructed, auxiliary)
            forecast = w.monthly_ts * parts["monthly_ts"] + w.sst * parts["sst"]
            forecast = forecast + w.ssh * parts["ssh"]
        else:
            spatial = sample["mask"] * data.area
            scaled_prediction, scaled_target = prediction, sample["target_fields"]
            if units is not None:
                scaled_prediction = prediction / units.view(-1, 1, 1)
                scaled_target = scaled_target / units.view(-1, 1, 1)
            parts["forecast"] = balanced_loss(
                scaled_prediction, scaled_target, spatial, emulator.names
            )
            parts["reconstruction"] = balanced_loss(
                initial,
                auxiliary["initial_fields"],
                spatial,
                emulator.names,
                interior_only=True,
            )
            forecast = parts["forecast"]
        loss = (
            forecast
            + w.reconstruction * parts["reconstruction"]
            + w.completion * parts["completion"]
        )
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Nonfinite {source} objective")
        boundary = int(sample["next_start_lead"]) - int(sample["start_lead"])
        following = states_at(start, prediction, boundary)
        return loss, parts, following if keep_graph else following.detach()

    @staticmethod
    def initialize(
        emulator: ObservationEmulator,
        window: Sample,
        ctx: ObsContext,
        end: int = HISTORY_STEPS,
    ) -> sam.RolloutState:
        """The initializer's state from the history ending before step ``end``."""
        begin = end - HISTORY_STEPS
        return emulator.initialize(
            window["surface"][:, begin:end],
            window["forcing"][:, begin:end],
            window["contexts"][:, end - 1],
            window["validity"][:, begin:end].bool(),
            ctx,
        )

    def reconstruct_month(
        self, emulator: ObservationEmulator, window: Sample, ctx: ObsContext
    ) -> Tensor:
        """The initializer's latest state, averaged over the target month: each
        step of the month initialized from the history ending at it.
        """
        mean: Tensor | None = None
        for step, weight in enumerate(window["month_weights"]):
            state = self.initialize(emulator, window, ctx, end=HISTORY_STEPS + 1 + step)
            value = emulator.states(state)[:, -1] * weight
            mean = value if mean is None else mean + value
        assert mean is not None
        return mean

    # -- replay ---------------------------------------------------------------

    def fill(self, slot: MonthSlot, device: torch.device) -> MonthBatch:
        entry = self.shared.draw(slot.source, self.updates, slot.example)
        if entry is None:
            origin = self.sources.fresh_origin(slot.source, self.rng)
            return read_month(self.sources, slot.source, origin, 0, slot).to(device)
        batch = read_month(self.sources, slot.source, entry.origin, entry.month, slot)
        first = batch.links[0][0]
        if entry.start_lead != first["start_lead"]:
            raise ValueError("Replay state time differs from the planned target")
        return dataclasses.replace(
            batch, cached=entry.states, origin_update=entry.origin_update
        ).to(device)

    def _remember(self, batch: MonthBatch, final: Tensor) -> None:
        month = batch.month + len(batch.links)
        layout = self.sources.layout(batch.source, batch.origin, month)
        if layout is None:
            return
        self.shared.remember(
            batch.example,
            ReplayEntry(
                batch.source,
                batch.origin,
                month,
                layout["start_lead"],
                self.updates if batch.origin_update is None else batch.origin_update,
                final,
            ),
        )

    def after_batch(
        self,
        emulator: sam.Emulator,
        batch: MonthBatch | MonthSlot,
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


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------


@functools.lru_cache(maxsize=4)
def context(sources: MonthSources, source: Source) -> ObsContext:
    """The batch context for ``source``'s windows, on the CPU."""
    data = sources.obs
    mask = data.mask.cpu()
    lat = torch.as_tensor(data.grid["lat"], dtype=torch.float32)
    lon = torch.as_tensor(data.grid["lon"], dtype=torch.float32)
    levels = [STATE_NAMES.index(f"thetao_{k}") for k in range(MODEL_DEPTHS)]
    weights = mask * torch.cos(torch.deg2rad(lat))[:, None]
    return ObsContext(
        geometry=sam.Geometry.from_grid(
            lat=lat,
            lon=lon,
            wet=mask[levels].bool(),
            thickness=torch.as_tensor(sources.thickness),
            grid_type="gaussian",
        ),
        variables=sam.Variables.of(
            prognostic=STATE_NAMES,
            forcing=FORCING_NAMES[source],
            input_steps=2,
            output_steps=1,
        ),
        grid=sam.BatchGrid((lat, lon), (lat, lon)),
        task=TASK[source],
        weights=weights[None],
    )


def read_month(
    sources: MonthSources,
    source: Source,
    origin: Origin,
    month: int,
    plan: PlannedMonth | MonthSlot,
) -> MonthBatch:
    """An example's months on the CPU: ``plan.months`` of them from ``month``."""
    begin = time.perf_counter()
    links = sources.chain(source, origin, month, plan.months)
    coverage = None
    if source != "obs":
        assert plan.coverage is not None
        coverage = sources.load("obs", plan.coverage)["validity"]
    return MonthBatch(
        source=source,
        links=links,
        coverage=coverage,
        ctx=context(sources, source),
        seed=plan.seed,
        origin=origin,
        month=month,
        example=plan.example,
        load_stats=LoadStats(time.perf_counter() - begin),
    )


@dataclasses.dataclass(frozen=True)
class PlannedMonth:
    source: Source
    origin: Origin | None  # None for a replay slot
    seed: int
    coverage: Origin | None
    months: int
    example: int = 0


class MonthData:
    """The trainer's data: a stage's loaders.

    An epoch is ``updates_per_epoch`` optimizer updates. Each update takes
    ``accumulation`` examples in all, across ranks, from one source, cycling
    through ``mix`` (``post_mix`` from update ``post_from`` on). The first
    ``fresh`` of an update are fresh months; the rest are ``MonthSlot``s. Rank
    r takes examples r, r + W, ... of W ranks. In post-training an example
    chains ``rollout_months[...]`` months, the stages equal in length.
    """

    def __init__(
        self,
        sources: MonthSources,
        *,
        mix: Sequence[Source],
        accumulation: int,
        fresh: int,
        updates_per_epoch: int,
        post_mix: Sequence[Source] | None,
        post_from: int | None,
        post_updates: int,
        rollout_months: Sequence[int],
        workers: int,
    ) -> None:
        if not 1 <= fresh <= accumulation:
            raise ValueError("fresh examples must number 1 to the accumulation")
        self.sources = sources
        self.mix, self.post_mix = tuple(mix), tuple(post_mix or mix)
        self.post_from, self.post_updates = post_from, post_updates
        self.rollout_months = tuple(rollout_months)
        self.accumulation, self.fresh = accumulation, fresh
        self.updates_per_epoch = updates_per_epoch
        self.workers = workers

    def source_at(self, update: int) -> Source:
        if self.post_from is not None and update >= self.post_from:
            return self.post_mix[(update - self.post_from) % len(self.post_mix)]
        return self.mix[update % len(self.mix)]

    def months_at(self, update: int) -> int:
        if self.post_from is None or update < self.post_from:
            return 1
        stages = self.rollout_months
        return stages[(update - self.post_from) * len(stages) // self.post_updates]

    def train_plan(
        self, epoch: int, seed: int, rank: int, world_size: int
    ) -> list[PlannedMonth]:
        examples = deal(self.accumulation, rank, world_size)
        rng = np.random.default_rng([seed, epoch, rank])
        plan = []
        for index in range(self.updates_per_epoch):
            update = (epoch - 1) * self.updates_per_epoch + index
            source, months = self.source_at(update), self.months_at(update)
            for example in examples:
                replay = example >= self.fresh
                origin = None if replay else self.sources.fresh_origin(source, rng)
                coverage = (
                    self.sources.fresh_origin("obs", rng) if source != "obs" else None
                )
                plan.append(
                    PlannedMonth(
                        source,
                        origin,
                        int(rng.integers(2**31)),
                        coverage,
                        months,
                        example,
                    )
                )
        return plan

    def read(self, item: PlannedMonth) -> MonthBatch | MonthSlot:
        if item.origin is None:
            grid = tuple(self.sources.obs.grid["mask"].shape[-2:])
            return MonthSlot(
                item.source, item.seed, item.coverage, item.months, grid, item.example
            )
        return read_month(self.sources, item.source, item.origin, 0, item)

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
        if batch_size != 1:
            raise ValueError("the five-day task trains on one month per batch")
        rank, world_size = (
            (0, 1)
            if distributed is None
            else (distributed.rank, distributed.world_size)
        )
        return PlanLoaders(
            train=PlanLoader(
                self.read,
                lambda epoch: self.train_plan(epoch, seed, rank, world_size),
                device,
                self.workers,
            ),
            # Validation is a year's rollout from one origin (AnnualValidation).
            val=PlanLoader(self.read, lambda epoch: [], device, 0),
        )


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------


class AnnualValidation(sam.Callback):
    """Every ``every`` optimizer updates, rolls the averaged weights out for a
    year from the validation origin and logs the reference's
    ``rollout_val/365d/...`` metrics, where the checkpoint callback finds the
    selection score. Each rank rolls out, so every rank agrees.

    One origin is a noisy selection score. The year from each of
    ``diagnostics`` is logged too, as ``rollout_diag/<origin>/365d/...``, with
    the channel mean over all the origins as ``rollout_diag/mean/...``; they
    don't select.
    """

    def __init__(
        self,
        sources: MonthSources,
        origin: str,
        *,
        every: int,
        diagnostics: Sequence[str] = (),
    ) -> None:
        if origin in diagnostics:
            raise ValueError(f"{origin} is the selection origin, not a diagnostic")
        self.sources, self.origin, self.every = sources, origin, every
        self.diagnostics = tuple(diagnostics)
        self.updates = 0
        self._trajectories: dict[str, Sample] = {}

    def on_batch_end(self, trainer: sam.Trainer, end: Any) -> None:
        if end.progress.optimizer_stepped:
            self.updates += 1
            if self.updates % self.every == 0:
                end.logs.update(self.score(trainer))

    def score(self, trainer: sam.Trainer) -> dict[str, float]:
        metrics = self.year(trainer, self.origin)
        if not math.isfinite(metrics[SELECTION]):
            raise FloatingPointError("nonfinite selection score")
        if not self.diagnostics:
            return metrics
        scores = [metrics[SELECTION]]
        for origin in self.diagnostics:
            year = self.year(trainer, origin)
            scores.append(year[SELECTION])
            metrics.update(
                {
                    name.replace("rollout_val/", f"rollout_diag/{origin}/", 1): value
                    for name, value in year.items()
                }
            )
        mean = SELECTION.replace("rollout_val/", "rollout_diag/mean/", 1)
        metrics[mean] = float(np.mean(scores))
        return metrics

    @torch.no_grad()
    def year(self, trainer: sam.Trainer, origin: str) -> dict[str, float]:
        """The reference's ``annual_metrics`` for the year from ``origin``,
        with the trainer's averaged weights.
        """
        emulator = trainer.model
        assert isinstance(emulator, ObservationEmulator)
        device = emulator.device
        data = self.sources.obs.to(device)
        if origin not in self._trajectories:
            self._trajectories[origin] = dict(
                data.trajectory(origin, steps=FORECAST_STEPS, split="validation")
            )
        trajectory = move(self._trajectories[origin], device)
        evaluator = AnnualObservationEvaluator(
            trajectory,  # type: ignore[arg-type]
            data.std,
            data.area.expand(data.mask.shape[-2:]),
            surface_mask=data.mask[SURFACE_CHANNELS].bool(),
            profile_mask=data.ts_mask.bool(),
        )
        ctx = context(self.sources, "obs").to(device)
        with trainer.eval_weights():
            emulator.eval()
            state = emulator.initialize(
                trajectory["surface"][:, :HISTORY_STEPS],
                trajectory["forcing"][:, :HISTORY_STEPS],
                trajectory["contexts"][:, LAST_HISTORY_STEP],
                trajectory["validity"][:, :HISTORY_STEPS],
                ctx,
            )
            for step in range(FORECAST_STEPS):
                prediction, state = emulator.step(
                    state,
                    trajectory["forcing"][:, HISTORY_STEPS + step],
                    ctx,
                    context=trajectory["contexts"][:, HISTORY_STEPS + step],
                )
                evaluator.record(data.physical(prediction[:, None])[:, 0])
            emulator.train()
        return evaluator.result()


# ---------------------------------------------------------------------------
# The task block
# ---------------------------------------------------------------------------


class FiveDayTask(BaseConfig):
    """The ``task:`` block of a five-day run: the archives, the objective and
    the recipe's source settings. Defaults are those of the reference's
    ``om4obs`` arm.

    Paths: ``observations`` (the prepared monthly windows, ``grid.npz`` and
    normalization), ``daily`` (the daily shards replay and validation read),
    ``om4`` (the OM4 store's directory, holding ``OM4.zarr``; it also gives
    the level thicknesses and, with ``increment_rms``, q).
    """

    kind: Literal["five_day"] = "five_day"
    observations: Path
    daily: Path
    om4: Path
    increment_rms: Path | None = None
    mix: tuple[Source, ...] = ("obs", "om4")
    post_training_mix: tuple[Source, ...] = ("obs",)
    post_training_rollout_months: tuple[int, ...] = (1,)
    loss: LossWeights = LossWeights()
    replay: ReplayConfig = ReplayConfig()
    validation_origin: str = "2013-11-01"
    # Further years logged beside the selection score (a year's forecast must
    # end by 2015-01-01, the validation split's end).
    diagnostic_origins: tuple[str, ...] = ("2013-12-01", "2014-01-01")
    workers: int = 4

    selection: ClassVar[str] = SELECTION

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
    ) -> tuple[ObservationEmulator, MonthlyEvidence, MonthData, sam.Callback]:
        """The emulator, objective, data and validation callback of a run."""
        if (model.residual is None) != (self.increment_rms is None):
            raise ValueError("model.residual and task.increment_rms go together")
        months = self.post_training_rollout_months
        if not all(1 <= m <= MAX_REPLAY_MONTHS for m in months):
            raise ValueError(f"rollout months must lie in [1, {MAX_REPLAY_MONTHS}]")
        if not set(self.post_training_mix) <= set(self.mix):
            raise ValueError("post_training_mix may only use pretraining sources")
        obs = UnitSamples(
            self.observations,
            torch.device("cpu"),
            daily=self.daily,
            normalization=self.observations,
            increment_rms=self.increment_rms,
        )
        om4 = (
            ModelMonths(self.om4 / "OM4.zarr", "om4", obs.grid, self.om4)
            if "om4" in self.mix
            else None
        )
        if om4 is not None and not np.array_equal(
            om4.mask, np.asarray(obs.grid["mask"], bool)
        ):
            raise ValueError("OM4's wet mask differs from grid.npz's")
        with xr.open_zarr(self.om4 / "OM4.zarr", chunks=None) as store:
            thickness = np.asarray(store["dz"].values, dtype=np.float64)
        if thickness.shape != (MODEL_DEPTHS,):
            raise ValueError(
                f"OM4's dz has shape {thickness.shape}, not ({MODEL_DEPTHS},)"
            )
        sources = MonthSources(obs, om4, thickness.tolist())
        emulator = model.build(STATE_NAMES, obs.increment_scale)
        objective = MonthlyEvidence(
            sources,
            weights=self.loss,
            replay=fresh_examples < accumulation,
            replay_per_month=self.replay.per_month,
            replay_max_age=self.replay.max_age,
            accumulation=accumulation,
            fresh_examples=fresh_examples,
            seed=seed,
            rank=rank,
        )
        post = post_training_updates > 0
        data = MonthData(
            sources,
            mix=self.mix,
            accumulation=accumulation,
            fresh=fresh_examples,
            updates_per_epoch=updates_per_epoch,
            post_mix=self.post_training_mix if post else None,
            post_from=main_updates if post else None,
            post_updates=post_training_updates,
            rollout_months=months,
            workers=self.workers,
        )
        validation = AnnualValidation(
            sources,
            self.validation_origin,
            every=validate_every,
            diagnostics=self.diagnostic_origins,
        )
        return emulator, objective, data, validation
