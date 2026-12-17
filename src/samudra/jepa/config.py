# SPDX-FileCopyrightText: 2026 Samudra Authors
#
# SPDX-License-Identifier: Apache-2.0

"""Configuration for the pure JEPA ocean emulator.

Every knob that defines a pure-JEPA experiment lives here. The defaults are the
PJ1 recipe (the first stable pure JEPA); the presets under
``configs/pure_jepa_om4/`` only state what they change.
"""

from pathlib import Path
from typing import Literal, Self

from pydantic import Field, model_validator

from samudra.config import EvalBackendConfig, TrainBackendConfig
from samudra.config_base import BaseConfig, TopLevelConfig
from samudra.utils.location import LocalLocation, Location, ResolvedLocation


class JEPADataConfig(BaseConfig):
    """Where the OM4 data and the prepared anomaly cache live, and the date split.

    Training frames are ``[train_start, train_end]`` minus ``excluded`` (the
    held-out decade plus buffers). Selection frames are
    ``(train_end, selection_end]``. All normalization statistics and the
    seasonal climatology are fitted on training frames only.
    """

    data_location: Location = Field(
        description="The 1-degree OM4 store (OM4.zarr): a path, resolved against the "
        "working directory when relative, or a structured location (see location.py)."
    )
    cache_dir: Path = Field(description="Directory for the prepared anomaly cache.")
    train_start: str = "1975-01-03"
    train_end: str = "2013-10-05"
    excluded: tuple[str, str] = Field(
        default=("1989-09-15", "1999-04-18"),
        description="Inclusive date range removed from training (1990s holdout + buffers).",
    )
    selection_end: str = "2014-10-05"
    train_past_selection: bool = Field(
        default=False,
        description="Also train on every frame after the selection year (PJ4X). "
        "The climatology and channel statistics of the cache stay fitted on the "
        "original training frames.",
    )

    def resolved_data_location(self) -> ResolvedLocation:
        """``data_location`` ready to open; relative paths resolve against the working directory."""
        return LocalLocation(path=Path.cwd()).resolve(self.data_location)


class JEPAModelConfig(BaseConfig):
    """Encoder, latent predictor and readout decoder."""

    latent_channels: int = 48
    encoder_width: int = 96
    encoder_blocks: int = 1
    latent_norm: bool = Field(
        default=True,
        description="Per-pixel layer norm (no affine) over latent channels, applied to "
        "encoder, teacher and predicted latents, so the latent scale cannot shrink.",
    )
    predictor_widths: tuple[int, int, int] = Field(
        default=(96, 192, 384), description="U-Net widths at 1, 2 and 4 degrees."
    )
    predictor_blocks_per_level: int = 2
    predictor_core_dilations: list[int] = Field(
        default_factory=lambda: [1, 2, 4, 8, 4, 2],
        description="Dilations of the 4-degree core blocks.",
    )
    latent_step_scale: float = Field(
        default=0.25,
        description="Residual latent update z' = z + scale * head(hidden).",
    )
    decoder_width: int = 192
    decoder_blocks: int = 4


class HeatResponseConfig(BaseConfig):
    """Forcing-perturbation heat loss (PJ9R).

    ``rows`` truth windows per rank are run a second time with hfds shifted by a
    uniform dF on every wet cell (|dF| in [min_w_m2, max_w_m2], random sign).
    After k steps the perturbed-minus-control decoded heat must equal
    k * dF * ocean area * 5 days. Needs no truth; perturbed rows take no other loss.
    """

    weight: float = 0.1
    rows: int = 1
    min_w_m2: float = 0.5
    max_w_m2: float = 2.0


class JEPALossConfig(BaseConfig):
    """Loss weights. Only the latent, VICReg and readout terms are on by default.

    The readout decoder is trained on detached teacher latents of true frames,
    so it never shapes the representation. Physics terms (layer heat/salt, heat
    response) are computed on decoded rollouts through a frozen copy of the
    decoder: they shape the latent dynamics only.
    """

    latent: float = 1.0
    latent_metric: Literal["normalized_mse", "smooth_l1"] = Field(
        default="normalized_mse",
        description="normalized_mse: area-weighted MSE in units of the teacher latent's "
        "own one-step change (a latent that barely moves gains nothing). smooth_l1: "
        "unnormalized, as in the first pure JEPA (N1PJ), whose latent collapsed in time.",
    )
    readout: float = 1.0
    vicreg_variance: float = 1.0
    vicreg_covariance: float = 0.1
    vicreg_std_target: float = Field(
        default=0.3,
        description="Per-channel, per-ocean-pixel std across dates the online encoder "
        "latents must reach.",
    )
    sample_every: int = Field(
        default=6,
        description="Stride over window frames for the readout and VICReg samples.",
    )
    layer_heat: float = Field(
        default=0.0,
        description="Per-level global heat content of the decoded rollout vs truth (PJ5/PJ6).",
    )
    layer_salt: float = Field(
        default=0.0,
        description="Per-level global salt content of the decoded rollout vs truth (PJ5/PJ6).",
    )
    heat_response: HeatResponseConfig | None = None


class ReplayConfig(BaseConfig):
    """Per-rank buffer of the model's own detached free-run latent states (PJ4/PJ8).

    Each batch adds ``windows_per_rank`` windows started from buffer states that
    are ``lead`` steps past their truth start; afterwards each entry is advanced
    ``advance_steps`` and stored back. An entry restarts from truth instead when
    the window it would then start could run past ``lead_cap_steps``, that is when
    ``lead + 2 * advance_steps > lead_cap_steps``; with the defaults the largest
    stored lead is 68 steps.
    """

    buffer_size: int = 16
    windows_per_rank: int = 1
    advance_steps: int = 4
    lead_cap_steps: int = 73


class PureJEPATrainConfig(TopLevelConfig):
    """Train a pure JEPA: latent-only dynamics, latent-space loss, detached readout."""

    name: str
    output_dir: Path = Path(".LOCAL/pure_jepa")
    seed: int = 15
    data: JEPADataConfig
    model: JEPAModelConfig = Field(default_factory=JEPAModelConfig)
    loss: JEPALossConfig = Field(default_factory=JEPALossConfig)
    replay: ReplayConfig | None = None
    rollout_steps: int = Field(
        default=36, description="Free-rollout training window (5-day steps), full BPTT."
    )
    batch_size: int = Field(default=4, description="Global batch, split over GPUs.")
    batches_per_epoch: int = 250
    epochs: int = 20
    learning_rate: float = 3e-4
    min_learning_rate: float = 1e-5
    weight_decay: float = 1e-4
    grad_clip: float = 1.0
    ema_decay: float = Field(default=0.995, description="EMA teacher decay.")
    checkpoint_steps: bool = Field(
        default=True, description="Gradient-checkpoint every rollout step."
    )
    selection_lead_steps: list[int] = Field(
        default_factory=lambda: [8, 18, 36, 72],
        description="Leads of the free selection-year run that are scored each epoch.",
    )
    num_workers: int = 2
    backend: TrainBackendConfig = Field(
        default="auto",
        description="Device selection; a torchrun launch (WORLD_SIZE > 1) always uses nccl.",
    )
    resume: bool = Field(
        default=False,
        description="Continue an interrupted run from output_dir/name/last.pt. The "
        "configuration must be the one the run started with, except `num_workers` "
        "and `backend`.",
    )

    @property
    def run_dir(self) -> Path:
        """Directory holding this run's checkpoints, history and logs."""
        return self.output_dir / self.name

    @model_validator(mode="after")
    def _check_batch_leaves_truth_rows(self) -> Self:
        if self.replay and self.batch_size <= self.replay.windows_per_rank:
            raise ValueError("batch_size must exceed replay.windows_per_rank")
        if self.replay and self.replay.advance_steps > self.rollout_steps:
            raise ValueError("replay.advance_steps must not exceed rollout_steps")
        return self


class ResponseEvalConfig(BaseConfig):
    """Free run with hfds + ``w_m2`` on every wet cell minus the control run."""

    start: str = "2014-10-20"
    end: str = "2022-12-24"
    w_m2: float = 1.0


class PureJEPAEvalConfig(TopLevelConfig):
    """Score pure-JEPA checkpoints on the held-out 1990s (and optionally the heat response)."""

    data: JEPADataConfig
    checkpoints: dict[str, Path] = Field(
        default_factory=dict,
        description="Checkpoint (best.pt) of each run to score, keyed by run name. "
        "At least one is needed; the scorecard preset leaves them to the command line.",
    )
    output: Path = Field(description="JSON scorecard, merged by checkpoint name.")
    holdout_start: str = "1990-01-13"
    holdout_end: str = "1997-12-29"
    short_lead_days: list[int] = Field(default_factory=lambda: [40, 90, 180, 360])
    short_lead_starts: list[str] = Field(
        description="First of the two initial frames of each short-lead forecast."
    )
    response: ResponseEvalConfig | None = None
    backend: EvalBackendConfig = "auto"

    @model_validator(mode="after")
    def _check_leads_are_whole_steps(self) -> Self:
        if any(days <= 0 or days % 5 for days in self.short_lead_days):
            raise ValueError("short_lead_days must be positive multiples of 5")
        return self
