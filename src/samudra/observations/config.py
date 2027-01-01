# SPDX-FileCopyrightText: 2026 Samudra Authors
# SPDX-License-Identifier: Apache-2.0
"""Observation training config, composed from Samudra's existing config types."""

import re
from pathlib import Path
from typing import Any, Literal, Self

import yaml
from pydantic import Field, model_validator

from samudra.config import ExperimentConfig, RustDataLoadingConfig, TrainBackendConfig
from samudra.config_base import BaseConfig, TopLevelConfig
from samudra.models.surface_initialized import SurfaceInitializedConfig
from samudra.observations.constants import HISTORY_STEPS, MODEL_TASKS
from samudra.observations.snapshot import SnapshotTaskConfig
from samudra.utils.location import LocalLocation, Location, UnresolvedLocation
from samudra.utils.schedule import LinearCooldownSchedulerConfig, SchedulerConfig

MIXES = {
    "obs": ("obs",),
    "llc-obs": ("llc", "obs"),
    # Post-training rehearsal: one LLC update for every three OBS updates.
    "llc-3obs": ("llc", "obs", "obs", "obs"),
    "om4-obs": ("obs", "om4"),
    "om4-cm4-obs": ("obs", "om4", "obs", "cm4"),
    "om4-cm4": ("om4", "cm4"),
}
Mix = Literal["obs", "om4-obs", "om4-cm4-obs", "om4-cm4", "llc-obs", "llc-3obs"]


class ObservationDataConfig(BaseConfig):
    """Prepared archives; relative paths use experiment.data_root."""

    observations: Location = UnresolvedLocation(path="obs")
    daily: Location = UnresolvedLocation(path="obs/daily")
    normalization: Location = UnresolvedLocation(path="obs")
    om4: Location | None = None
    cm4: Location | None = None
    llc: Location | None = None
    snapshots: Location | None = None
    # Per-channel typical six-hour change of the LLC state (snapshot_increment_rms.py);
    # required exactly when model.residual is set.
    increment_rms: Location | None = None
    era5_cache: Location | None = None
    era5_proof_sha256: str | None = None
    native_observations: Location | None = None
    native_observations_proof_sha256: str | None = None
    native_om4: Location | None = None
    native_om4_proof_sha256: str | None = None
    loading: RustDataLoadingConfig | None = None

    def local_path(self, name: str, experiment: ExperimentConfig) -> Path:
        location = getattr(self, name)
        if location is None:
            raise ValueError(f"data.{name} is required for this source mix")
        resolved = experiment.resolved_data_root.resolve(location)
        if not isinstance(resolved, LocalLocation):
            raise ValueError(
                "Observation archives currently require local filesystem paths"
            )
        return resolved.path


class FinetuneConfig(BaseConfig):
    """Multi-step fine-tuning: start a new run from a parent checkpoint's EMA weights.

    Only the weights carry over; the optimizer, EMA, schedule and update count start
    fresh. The parent must share the architecture, data preparation and residual
    scale. Part of the scientific config, so a fine-tune resumes only as itself.
    """

    from_ckpt: str


class ObservationReplayConfig(BaseConfig):
    per_month: int = Field(default=2, ge=1)
    max_age: int = Field(
        default=250, ge=0, description="Maximum age in optimizer updates"
    )


class ObservationLossConfig(BaseConfig):
    monthly_ts: float = Field(default=0.8, ge=0)
    sst: float = Field(default=0.1, ge=0)
    ssh: float = Field(default=0.1, ge=0)
    reconstruction: float = Field(default=0.1, ge=0)
    completion: float = Field(default=0.1, ge=0)


class LossGuardConfig(BaseConfig):
    """Skip an optimizer update whose global loss is far above its recent median.

    The median is per source, over the last ``window`` accepted updates, and the
    guard is inactive until that window is full. Skipped updates still advance
    the update counter, sampler and schedule, so data order is unchanged. A run
    of ``max_consecutive`` skips raises: it means the weights themselves, not a
    batch, produce the high loss, and skipping cannot recover.
    """

    factor: float = Field(gt=1)
    window: int = Field(default=50, ge=1)
    max_consecutive: int = Field(default=20, ge=1)


class ProbeConfig(BaseConfig):
    """Read-only training diagnostics. Enabling them must not change any weight.

    Records land in ``<nets_dir>/probe.jsonl``. ``weights_every`` also saves raw
    and EMA model weights (no optimizer) for offline stability analysis.
    """

    weights_every: int | None = Field(default=None, ge=1)


class ObservationTrainConfig(TopLevelConfig):
    """Train the observation-initialized model from YAML and CLI overrides.

    Update counts and cadence count optimizer steps. One microbatch is a monthly
    source window; gradient_accumulation_steps sets the global effective batch
    size, divided across ranks when update_prefetch enables distributed training.
    """

    experiment: ExperimentConfig
    data: ObservationDataConfig = ObservationDataConfig()
    model: SurfaceInitializedConfig
    pretrain_mix: Mix = "obs"
    snapshot: SnapshotTaskConfig | None = None
    validation_examples: int = Field(default=8, ge=1)
    main_updates: int = Field(default=2000, ge=1)
    post_training_updates: int = Field(default=1000, ge=0)
    batch_size: Literal[1] = 1
    gradient_accumulation_steps: int = Field(
        default=8, ge=1, description="Global examples per optimizer update"
    )
    fresh_examples: int = Field(default=4, ge=1)
    learning_rate: float = Field(default=1e-4, gt=0)
    # Each schedule receives its phase update budget. Post-training starts a new
    # LR curve while retaining the optimizer moments learned during pretraining.
    scheduler: SchedulerConfig | None = None
    post_training_scheduler: SchedulerConfig | None = None
    post_training_learning_rate: float | None = Field(default=None, gt=0)
    # Sources cycled during post-training; "obs" specializes to observations.
    post_training_mix: Mix = "obs"
    weight_decay: float = Field(default=0.01, ge=0)
    gradient_clip: float = Field(default=1.0, gt=0)
    adam_betas: tuple[float, float] = (0.9, 0.999)
    loss_guard: LossGuardConfig | None = None
    probe: ProbeConfig | None = None
    # Extra best-so-far checkpoints, keyed by name: best_<name>_validation_ckpt.pt
    # keeps the averaged weights with the lowest value of that validation metric,
    # for example an LLC score when the run is selected on observations.
    selection_checkpoints: dict[str, str] = Field(default_factory=dict)
    save_freq: int = Field(
        default=25, ge=1, description="Optimizer updates between saves"
    )
    validation_freq: int = Field(default=250, ge=1)
    validation_origin: str = "2013-11-01"
    ema_decay: float = Field(default=0.5 ** (1 / 100), ge=0, lt=1)
    faster_decay_at_start: bool = False
    replay: ObservationReplayConfig = ObservationReplayConfig()
    loss: ObservationLossConfig = ObservationLossConfig()
    milestone_updates: list[int] = Field(default_factory=list)
    measure_timing: bool = False
    update_prefetch: bool = False
    prefetch_enabled: bool = True
    backend: TrainBackendConfig = "auto"
    debug: bool = False
    resume_ckpt_path: str | None = None
    fork_ckpt_path: str | None = None
    finetune: FinetuneConfig | None = None
    stop_after: int | None = Field(default=None, ge=0)

    @model_validator(mode="after")
    def validate_recipe(self) -> Self:
        if self.snapshot is None and (
            self.model.history_steps != HISTORY_STEPS or self.model.tasks != MODEL_TASKS
        ):
            raise ValueError(
                "The monthly observation trainer requires its 19-frame history and "
                "OM4/observation adapters; snapshot tasks need their own sampling path"
            )
        for name in self.selection_checkpoints:
            if not re.fullmatch(r"[a-z0-9-]+", name):
                raise ValueError(f"Selection checkpoint name {name!r} is not a slug")
        if not set(MIXES[self.post_training_mix]) <= set(MIXES[self.pretrain_mix]):
            raise ValueError("post_training_mix may only use pretraining sources")
        if self.snapshot is None and "llc" in MIXES[self.pretrain_mix]:
            raise ValueError("LLC source mixes require snapshot training")
        if (self.model.residual is None) != (self.data.increment_rms is None):
            raise ValueError(
                "model.residual: increment_rms and data.increment_rms go together"
            )
        if self.model.residual is not None and self.snapshot is None:
            raise ValueError("The residual head is implemented for snapshot tasks only")
        if self.snapshot is not None and self.pretrain_mix not in ("llc-obs", "obs"):
            raise ValueError("Snapshot training supports llc-obs or obs source mixes")
        if self.snapshot is not None:
            if (
                self.model.history_steps != self.snapshot.history_steps
                or self.model.tasks != ("llc", "observation")
                or self.model.forcing_mode != "shared_era5"
                or self.loss.monthly_ts != 0
                or not self.update_prefetch
                or self.data.loading is not None
                or self.data.snapshots is None
                or self.data.llc is None
            ):
                raise ValueError(
                    "Snapshot recipe requires matching history/tasks, shared ERA5, prefetch, no monthly loss, and prepared snapshots"
                )
            if (
                self.snapshot.forecast_loss_units == "state"
                and self.model.residual is None
            ):
                raise ValueError(
                    "snapshot.forecast_loss_units: state applies to the residual head; "
                    "whole-state forecasts are always scored in state units"
                )
        if (self.data.native_om4 is None) != (
            self.data.native_om4_proof_sha256 is None
        ):
            raise ValueError("Packed OM4 requires both a cache and its proof checksum")
        if self.data.loading is not None:
            if self.data.loading.prefetch_batches != 1:
                raise ValueError(
                    "Observation replay supports exactly one prefetched update"
                )
            if (
                self.data.native_observations is None
                or self.data.native_observations_proof_sha256 is None
            ):
                raise ValueError(
                    "Rust observation loading requires a verified interval cache"
                )
            if "cm4" in MIXES[self.pretrain_mix]:
                raise ValueError(
                    "Rust observation training currently supports obs and OM4"
                )
        if self.fresh_examples > self.gradient_accumulation_steps:
            raise ValueError("fresh_examples exceeds gradient_accumulation_steps")
        if not all(0 <= beta < 1 for beta in self.adam_betas):
            raise ValueError("Adam betas must lie in [0, 1)")
        if (self.loss_guard or self.probe) and not self.update_prefetch:
            raise ValueError("loss_guard and probe require update_prefetch training")
        for scheduler, rate in (
            (self.scheduler, self.learning_rate),
            (
                self.post_training_scheduler,
                self.post_training_learning_rate or self.learning_rate,
            ),
        ):
            if (
                isinstance(scheduler, LinearCooldownSchedulerConfig)
                and scheduler.final_lr > rate
            ):
                raise ValueError(
                    "Scheduler final_lr must not exceed its phase learning rate"
                )
        if self.resume_ckpt_path and self.fork_ckpt_path:
            raise ValueError("Specify resume or an uncooled main checkpoint fork")
        if self.finetune is not None and (
            self.fork_ckpt_path or self.snapshot is None
        ):
            raise ValueError("Fine-tuning is a snapshot-task run, not a fork")
        if any(i < 1 or i > self.main_updates for i in self.milestone_updates):
            raise ValueError("Milestones must lie within the main trajectory")
        if self.model.forcing_mode == "shared_era5":
            if "cm4" in MIXES[self.pretrain_mix]:
                raise ValueError(
                    "Historical ERA5 conditioning is defined only for obs/OM4"
                )
            if "om4" in MIXES[self.pretrain_mix] and (
                self.data.era5_cache is None or self.data.era5_proof_sha256 is None
            ):
                raise ValueError("Shared ERA5 OM4 requires a verified interval cache")
        for source in MIXES[self.pretrain_mix]:
            if source != "obs" and getattr(self.data, source) is None:
                raise ValueError(
                    f"pretrain_mix={self.pretrain_mix} requires data.{source}"
                )
        return self

    @property
    def selection_metric(self) -> str:
        return (
            "snapshot_val/obs/normalized_rmse/channel_mean"
            if self.snapshot
            else "rollout_val/365d/normalized_rmse/channel_mean"
        )

    @property
    def step_days(self) -> float:
        return self.snapshot.step_hours / 24 if self.snapshot else 5

    @property
    def total_updates(self) -> int:
        return self.main_updates + self.post_training_updates

    def source_at(self, update: int) -> str:
        if not 0 <= update < self.total_updates:
            raise ValueError("Update outside the training plan")
        if update >= self.main_updates:
            cycle = MIXES[self.post_training_mix]
            return cycle[(update - self.main_updates) % len(cycle)]
        cycle = MIXES[self.pretrain_mix]
        return cycle[update % len(cycle)]

    def prepare_output_dirs(self) -> None:
        self.experiment.nets_dir.mkdir(parents=True, exist_ok=True)

    def save_yaml(self, save_path: Path) -> None:
        """Serialize structured Location paths as safe YAML scalar strings.

        Keep this handling local until shared config serialization is generalized.
        """
        save_path.write_text(yaml.safe_dump(self.model_dump(mode="json")))

    def scientific_config(self) -> dict[str, Any]:
        """Operational overrides can change on resume; scientific choices cannot."""
        values = self.model_dump(
            mode="json",
            exclude={
                "experiment",
                "backend",
                "debug",
                "resume_ckpt_path",
                "fork_ckpt_path",
                "stop_after",
                "measure_timing",
                "prefetch_enabled",
                # Read-only; tests/test_spike_probe.py checks it changes no weight.
                "probe",
                # Chooses which weights to keep; never changes training.
                "selection_checkpoints",
            },
        )
        values["seed"] = self.experiment.rand_seed
        return values
