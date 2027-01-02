# SPDX-FileCopyrightText: 2026 Samudra Authors
# SPDX-License-Identifier: Apache-2.0
"""Observation source windows, objectives and monthly replay training.

The optimizer loop remains separate from the epoch-based Samudra Trainer because
its samples combine distinct observation cadences and cached forecast states.
"""

import hashlib
import json
import math
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from samudra.models.surface_initialized import SurfaceInitializedModel
from samudra.observations.archive import SPLITS, validate_normalization_policy
from samudra.observations.config import ObservationLossConfig, ObservationTrainConfig
from samudra.observations.constants import (
    FORECAST_STEPS,
    HISTORY_STEPS,
    INITIAL_STATE_START,
    LAST_HISTORY_STEP,
    MAX_REPLAY_MONTHS,
    STEP_DAYS,
    SURFACE_CHANNELS,
    Domain,
)
from samudra.observations.evaluate import AnnualObservationEvaluator
from samudra.observations.intervals import replay_month
from samudra.observations.losses import (
    balanced_loss,
    completion_loss,
    corrupt_sample,
    reconstruct_month,
)
from samudra.observations.model_data import ContinuationLayout, ModelMonths
from samudra.observations.replay import ReplayEntry, states_at
from samudra.observations.sample_types import ForecastSample, ObservationSample
from samudra.observations.samples import Samples
from samudra.observations.state import TrainingState, write_json
from samudra.utils.device import autocast
from samudra.utils.train import CheckpointPaths

Origin = str | int  # Observation calendar month, or index into native model windows.
Metrics = dict[str, float | int]
Manifest = dict[
    str, Any
]  # JSON provenance includes nested hashes and runtime metadata.

SELECTION_METRIC = "rollout_val/365d/normalized_rmse/channel_mean"


class Sources:
    """One observation normalization shared by the explicitly opened sources."""

    def __init__(
        self, observations: Samples, models: Mapping[str, ModelMonths]
    ) -> None:
        self.obs, self.models = observations, models
        self.paths = observations.paths("train")
        expected = [str(m) for m in pd.period_range(*SPLITS["train"], freq="M")]
        if [p.stem for p in self.paths] != expected:
            raise ValueError("Observation training cohort is incomplete")
        self.names = ("obs", *models)

    def fresh_origin(self, source: str, rng: np.random.Generator) -> Origin:
        if source == "obs":
            return self.paths[int(rng.integers(len(self.paths)))].stem
        return int(rng.integers(len(self.models[source].windows)))

    def layout(
        self, source: str, origin: Origin, month: int
    ) -> ContinuationLayout | None:
        if month >= MAX_REPLAY_MONTHS:
            return None
        if source != "obs":
            return self.models[source].continuation_layout(int(origin), month)
        if not isinstance(origin, str):
            raise TypeError("Observation origins must be calendar-month strings")
        target = pd.Timestamp(origin) + pd.DateOffset(months=month)
        if not SPLITS["train"][0] <= target.strftime("%Y-%m") <= SPLITS["train"][1]:
            return None
        start, stop, next_start = replay_month(origin, target)
        if stop > FORECAST_STEPS:
            return None
        return dict(start_lead=start, end_lead=stop, next_start_lead=next_start)

    def load(self, source: str, origin: Origin, month: int = 0) -> ForecastSample:
        if source == "obs":
            if not isinstance(origin, str):
                raise TypeError("Observation origins must be calendar-month strings")
            target = pd.Timestamp(origin) + pd.DateOffset(months=month)
            if month:
                sample = self.obs.trajectory(
                    origin, target_month=target.strftime("%Y-%m-%d"), split="train"
                )
            else:
                sample = self.obs.load(
                    self.obs.root / "train" / (target.strftime("%Y-%m") + ".npz")
                )
                layout = self.layout(source, origin, month)
                if layout is None:
                    raise ValueError(
                        "Observation window is outside the training cohort"
                    )
                sample.update(layout)
            return ForecastSample(**sample, mask=self.obs.mask)
        raw = self.models[source].continuation(int(origin), month, self.obs.device)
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
        self, source: str, origin: Origin, month: int, sample: ForecastSample
    ) -> ForecastSample:
        if source != "obs" or month == 0:
            return sample
        if not isinstance(origin, str):
            raise TypeError("Observation origins must be calendar-month strings")
        target = pd.Timestamp(origin) + pd.DateOffset(months=month)
        result = self.obs.load(
            self.obs.root / "train" / (target.strftime("%Y-%m") + ".npz")
        )
        return ForecastSample(**result, mask=self.obs.mask)


def objective(
    model: SurfaceInitializedModel,
    data: Samples,
    source: str,
    sample: ForecastSample,
    auxiliary: ForecastSample,
    seed: int,
    *,
    cached: torch.Tensor | None = None,
    coverage: torch.Tensor | None = None,
    weights: ObservationLossConfig | None = None,
    keep_graph: bool = False,
) -> tuple[torch.Tensor, dict[str, torch.Tensor], torch.Tensor]:
    """One forecast window plus separate initializer reconstruction/completion.

    Replay never sees the auxiliary branch's contemporaneous ocean observations.
    Only its own physical history, future forcing and calendar advance it. That
    history is detached unless ``keep_graph``, which chains months within one
    example: ``cached`` then carries gradients from the previous month, and the
    returned states keep theirs for the next.
    """
    domain: Domain = "observation" if source == "obs" else "om4-family"
    loss_weights = weights or ObservationLossConfig()
    auxiliary = corrupt_sample(auxiliary, seed)
    if source != "obs":
        if coverage is None:
            raise ValueError("Model initialization needs observation coverage")
        visible = auxiliary["validity"].clone()
        visible[:, :HISTORY_STEPS] &= coverage[:, :HISTORY_STEPS].bool()
        auxiliary["validity"] = visible
        auxiliary["surface"] = torch.where(visible, auxiliary["surface"], 0)
        auxiliary["completion_valid"] = (
            sample["mask"][SURFACE_CHANNELS]
            .bool()
            .expand_as(visible[:, INITIAL_STATE_START:HISTORY_STEPS])
            & ~visible[:, INITIAL_STATE_START:HISTORY_STEPS]
        )
    args = (
        auxiliary["surface"],
        auxiliary["forcing"],
        auxiliary["contexts"],
        auxiliary["mask"],
        auxiliary["validity"],
    )
    if cached is None:
        prediction, initial = model.forecast(*args, domain=domain)
        replay_initial = initial
    else:
        replay_initial = (cached if keep_graph else cached.detach()).to(data.device)
        prediction, _ = model.continue_forecast(
            replay_initial,
            sample["forcing"][:, HISTORY_STEPS:],
            sample["contexts"][:, HISTORY_STEPS:],
            sample["mask"],
            domain=domain,
        )
        initial = model.initialize(
            args[0][:, :HISTORY_STEPS],
            args[1][:, :HISTORY_STEPS],
            args[2][:, LAST_HISTORY_STEP],
            args[3],
            args[4][:, :HISTORY_STEPS],
            domain=domain,
        )
    parts = {
        "completion": completion_loss(
            initial[:, :, SURFACE_CHANNELS],
            auxiliary["completion_target"],
            auxiliary["completion_valid"],
            data.grid["lat"],
        )
    }
    units = model.loss_scale()
    if source == "obs":
        parts.update(data.forecast_losses(prediction, sample, units))
        reconstructed = reconstruct_month(model, *args, auxiliary["month_weights"])
        parts["reconstruction"] = data.interior_loss(reconstructed, auxiliary)
        forecast = sum(
            getattr(loss_weights, name) * parts[name]
            for name in ("monthly_ts", "sst", "ssh")
        )
    else:
        spatial_weights = sample["mask"] * data.area
        parts["forecast"] = balanced_loss(
            prediction,
            sample["target_fields"],
            spatial_weights,
            model.names,
            units=units,
        )
        parts["reconstruction"] = balanced_loss(
            initial,
            auxiliary["initial_fields"],
            spatial_weights,
            model.names,
            interior_only=True,
        )
        forecast = parts["forecast"]
    loss = (
        forecast
        + loss_weights.reconstruction * parts["reconstruction"]
        + loss_weights.completion * parts["completion"]
    )
    if not torch.isfinite(loss):
        raise FloatingPointError(f"Nonfinite {source} objective")
    boundary = sample["next_start_lead"] - sample["start_lead"]
    next_states = states_at(replay_initial, prediction, boundary)
    return loss, parts, next_states if keep_graph else next_states.detach()


@torch.no_grad()
def annual_metrics(
    model: SurfaceInitializedModel, data: Samples, trajectory: ObservationSample
) -> dict[str, float]:
    model.eval()
    evaluator = AnnualObservationEvaluator(
        trajectory,
        data.std,
        data.area.expand(data.mask.shape[-2:]),
        surface_mask=data.mask[SURFACE_CHANNELS].bool(),
        profile_mask=data.ts_mask.bool(),
    )
    with autocast(torch.device(data.device).type == "cuda", torch.bfloat16):
        states = model.initialize(
            trajectory["surface"][:, :HISTORY_STEPS],
            trajectory["forcing"][:, :HISTORY_STEPS],
            trajectory["contexts"][:, LAST_HISTORY_STEP],
            data.mask,
            trajectory["validity"][:, :HISTORY_STEPS],
            domain="observation",
        )
        for step in range(FORECAST_STEPS):
            prediction, states = model.continue_forecast(
                states,
                trajectory["forcing"][
                    :, HISTORY_STEPS + step : HISTORY_STEPS + step + 1
                ],
                trajectory["contexts"][
                    :, HISTORY_STEPS + step : HISTORY_STEPS + step + 1
                ],
                data.mask,
                domain="observation",
            )
            evaluator.record(data.physical(prediction)[:, 0])
    return evaluator.result()


def train(
    cfg: ObservationTrainConfig,
    state: TrainingState[SurfaceInitializedModel],
    sources: Sources,
    output: Path,
    manifest: Manifest,
    validate: Callable[[SurfaceInitializedModel], dict[str, float]],
    emit: Callable[[Metrics], None],
    *,
    stop_after: int | None = None,
    stopping: Callable[[], bool] = lambda: False,
) -> None:
    """The complete scientific sequence is visible and editable here."""
    if cfg.engine == "pipeline":
        from samudra.observations.pipeline import train as train_pipeline

        train_pipeline(
            cfg,
            state,
            sources,
            output,
            manifest,
            validate,
            emit,
            stop_after=stop_after,
            stopping=stopping,
        )
        return
    if cfg.post_training_rollout_months != [1]:
        raise ValueError("Multi-month post-training examples need engine: pipeline")
    total = cfg.total_updates
    checkpoints = CheckpointPaths(output)
    limit = total if stop_after is None else min(stop_after, total)
    if limit < state.updates:
        raise ValueError("Stop limit precedes the restored checkpoint")
    for update in range(state.updates, limit):
        started = time.perf_counter()
        data_seconds = 0.0
        # Specialize to observations; keep Adam moments, reset EMA exactly once.
        if update == cfg.main_updates and not state.in_post_training:
            state.ema = state.new_ema()
            state.in_post_training = True
            # Each phase has an explicit LR base; a completed cosine schedule can
            # reach zero, and PyTorch schedulers retain initial_lr in param groups.
            rate = cfg.post_training_learning_rate or cfg.learning_rate
            for group in state.optimizer.param_groups:
                group["lr"] = group["initial_lr"] = rate
            state.build_scheduler()
        source = cfg.source_at(update)
        pool = state.pools[source]
        state.model.train()
        state.optimizer.zero_grad(set_to_none=True)
        record: Metrics = {
            "lr": float(state.optimizer.param_groups[0]["lr"]),
            "max_start_lead_days": 0,
        }
        for example in range(cfg.gradient_accumulation_steps):
            data_started = time.perf_counter()
            entry = pool.draw(update) if example >= cfg.fresh_examples else None
            origin = (
                sources.fresh_origin(source, state.rng)
                if entry is None
                else entry.origin
            )
            month = 0 if entry is None else entry.month
            sample = sources.load(source, origin, month)
            if entry is not None and entry.start_lead != sample["start_lead"]:
                raise ValueError("Replay state time differs from target window")
            auxiliary = sources.auxiliary(source, origin, month, sample)
            coverage = None
            if source != "obs":
                coverage_origin = sources.fresh_origin("obs", state.rng)
                coverage = sources.load("obs", coverage_origin)["validity"]
            # A fresh signed-32-bit seed controls artificial gaps for this example.
            seed = int(state.rng.integers(2**31))
            if cfg.measure_timing:
                if torch.device(sources.obs.device).type == "cuda":
                    torch.cuda.synchronize()
                data_seconds += time.perf_counter() - data_started
            with autocast(
                torch.device(sources.obs.device).type == "cuda",
                torch.bfloat16,
            ):
                loss, parts, next_states = objective(
                    state.model,
                    sources.obs,
                    source,
                    sample,
                    auxiliary,
                    seed,
                    cached=None if entry is None else entry.states,
                    coverage=coverage,
                    weights=cfg.loss,
                )
            (loss / cfg.gradient_accumulation_steps).backward()
            exposure = "fresh" if entry is None else "replay"
            state.exposure[source][exposure] += 1
            record[exposure] = record.get(exposure, 0) + 1
            record["max_start_lead_days"] = max(
                record["max_start_lead_days"], sample["start_lead"] * STEP_DAYS
            )
            for name, value in {"loss": loss, **parts}.items():
                record[name] = (
                    record.get(name, 0.0)
                    + float(value.detach()) / cfg.gradient_accumulation_steps
                )
            following = sources.layout(source, origin, month + 1)
            if (
                following is not None
                and cfg.fresh_examples < cfg.gradient_accumulation_steps
            ):
                if following["start_lead"] != sample["next_start_lead"]:
                    raise ValueError(
                        "Replay boundary differs from next month's input time"
                    )
                pool.add(
                    ReplayEntry(
                        source,
                        origin,
                        month + 1,
                        following["start_lead"],
                        update if entry is None else entry.origin_update,
                        next_states,
                    )
                )
        norm = torch.nn.utils.clip_grad_norm_(
            state.model.parameters(), cfg.gradient_clip, error_if_nonfinite=True
        )
        state.optimizer.step()
        if state.scheduler is not None:
            state.scheduler.step()
        state.ema(state.model)
        state.updates = update + 1
        state.exposure[source]["updates"] += 1
        if cfg.measure_timing:
            if torch.device(sources.obs.device).type == "cuda":
                torch.cuda.synchronize()
            record["seconds"] = time.perf_counter() - started
            record["data_seconds"] = data_seconds
        emit(
            {
                "updates": state.updates,
                "train/gradient_norm": float(norm),
                **{f"train/{source}/{key}": value for key, value in record.items()},
                **{
                    f"exposure/{name}/{key}": value
                    for name, counts in state.exposure.items()
                    for key, value in counts.items()
                },
            }
        )
        if state.updates % cfg.validation_freq == 0 or state.updates == total:
            validation_started = time.perf_counter()
            with state.averaged_model():
                metrics = validate(state.model)
            score = metrics[SELECTION_METRIC]
            if not math.isfinite(score):
                raise FloatingPointError("Annual selection score is nonfinite")
            if score < state.best_score:
                state.best_score = score
                state.save(checkpoints.best_validation_checkpoint_path, manifest)
            if cfg.measure_timing:
                metrics["timing/validation_seconds"] = (
                    time.perf_counter() - validation_started
                )
            emit({"updates": state.updates, **metrics})
        if state.updates in cfg.milestone_updates:
            state.save(output / f"main-{state.updates}.pt", manifest)
        if state.updates == cfg.main_updates:
            state.save(output / "main.pt", manifest)
        # Read the signal once: a stop observed after the save check would exit
        # without saving the update that just finished.
        stop = stopping()
        if state.updates % cfg.save_freq == 0 or state.updates == limit or stop:
            state.save(checkpoints.latest_checkpoint_path, manifest)
        if stop:
            break
    if state.updates == total:
        state.save(output / "endpoint.pt", manifest)
        write_json(
            {"updates": total, "exposure": state.exposure}, output / "COMPLETE.json"
        )


def digest(path: str | Path) -> str:
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify_om4_normalization(directory: Path, om4: Path) -> None:
    """Require the normalization's unobserved channels to come from ``om4``.

    The fit records a digest of every OM4 statistics file it read. Comparing
    contents, not paths, catches a normalization fitted on another OM4 release
    (e.g. om4_onedeg_v3 for a run on v2026-09 om4_onedeg) wherever either lives.
    """
    proof = json.loads((directory / "normalization.json").read_text())
    fitted = set(proof["sha256"].values())
    for name in ("OM4_means.zarr", "OM4_stds.zarr"):
        files = [path for path in sorted((om4 / name).rglob("*")) if path.is_file()]
        if not files or any(digest(path) not in fitted for path in files):
            raise ValueError(
                f"The normalization in {directory} was not fitted on {om4 / name}: "
                "rerun prepare_observation_normalization.py --om4 with this run's "
                "OM4 directory"
            )


def verify_normalization(directory: Path, training_samples: Sequence[Path]) -> None:
    """Read back fitted samples; a saved manifest alone is not proof.

    The proof must cover the training samples this run reads, not only the
    archive it was fitted on, which configuration may place elsewhere.
    """
    proof = json.loads((directory / "normalization.json").read_text())
    validate_normalization_policy(proof)
    unfitted = sorted(
        str(path.resolve())
        for path in training_samples
        if str(path.resolve()) not in proof["sha256"]
    )
    if unfitted:
        raise ValueError(
            f"Normalization was not fitted on {len(unfitted)} training samples, "
            f"e.g. {unfitted[0]}"
        )
    for path, expected in proof["sha256"].items():
        if digest(path) != expected:
            raise ValueError(f"Normalization input changed: {path}")


def archive_identity(root: Path) -> dict[str, str | int]:
    """Change detection, not a full content read-back of the daily archive.

    Record names, sizes, mtimes and preparation manifests. Content hashes where
    provided by preprocessing remain in the included manifests.
    """
    identity = hashlib.sha256()
    count = 0
    for path in sorted(root.rglob("*")):
        if path.is_file() and path.suffix in (".npz", ".json"):
            stat = path.stat()
            signature = (str(path.relative_to(root)), stat.st_size, stat.st_mtime_ns)
            identity.update(json.dumps(signature).encode())
            if path.suffix == ".json":
                identity.update(path.read_bytes())
            count += 1
    if count == 0:
        raise ValueError("Daily observation archive is empty")
    return {"inventory_sha256": identity.hexdigest(), "files": count}


def run_manifest(
    args: ObservationTrainConfig, data: Samples, sources: Sources
) -> Manifest:
    package = Path(__file__).resolve().parents[1]
    normalization = data.normalization
    verify_normalization(normalization, sources.paths)
    if args.data.om4 is not None:
        verify_om4_normalization(
            normalization, args.data.local_path("om4", args.experiment)
        )
    files = [data.root / "grid.npz"] + [
        normalization / n for n in ("normalization.json", "statistics.npz")
    ]
    for name in ("observation_means.zarr", "observation_stds.zarr"):
        files.extend(
            path for path in sorted((normalization / name).rglob("*")) if path.is_file()
        )
    for kind in sources.models:
        root = (
            args.data.local_path("om4", args.experiment) / "OM4.zarr"
            if kind == "om4"
            else args.data.local_path("cm4", args.experiment)
        )
        files.append(root / ".zmetadata")
    if sources.models:
        files.extend(
            args.data.local_path("om4", args.experiment) / name / ".zmetadata"
            for name in ("OM4_means.zarr", "OM4_stds.zarr")
        )
    if args.data.increment_rms is not None:
        increment_rms = args.data.local_path("increment_rms", args.experiment)
        files.extend(
            path for path in sorted(increment_rms.rglob("*")) if path.is_file()
        )
    return {
        "version": 1,
        "pretrain_mix": args.pretrain_mix,
        "config": args.scientific_config(),
        "selection_metric": SELECTION_METRIC,
        "runtime": {"torch": str(torch.__version__), "numpy": np.__version__},
        "channels": data.grid["names"].tolist(),
        "shape": list(data.mask.shape),
        "observations": str(data.root.resolve()),
        "daily": str(data.daily.resolve()),
        "daily_identity": archive_identity(data.daily),
        "model_identity_scope": "Zarr metadata; field chunks checked for support and finiteness when read",
        "data_sha256": {str(path.resolve()): digest(path) for path in files},
        "code_sha256": {
            str(path.relative_to(package)): digest(path)
            for path in sorted(package.rglob("*.py"))
        },
    }
