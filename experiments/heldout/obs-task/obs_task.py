# SPDX-FileCopyrightText: 2026 Samudra Authors
#
# SPDX-License-Identifier: Apache-2.0

"""Observation training on the proposed library API: a paper port.

This is held-out experiment 1 of ``docs/design/extending-samudra.md``: the core of
``samudra.observations`` rewritten as one plugin against the API that note
proposes. It does not run, because much of that API doesn't exist yet. Its
value is the count of what goes away and the list of what the design misses.

The task. A model learns the full ocean state (T, S, U, V at 19 depths, and
SSH) from gridded observations, which see only part of it:

- an *initializer* builds the first two states of a rollout from 19 five-day
  steps of sea surface temperature (SST) and height (SSH), their gaps, and the
  atmospheric forcing;
- an *evolution* network steps those states forward, five days at a time;
- each prediction is compared with what was observed, through an *observation
  operator* H per source: SST and SSH at every step (masked where missing), and
  the IAP gridded temperature and salinity profiles as a calendar-month mean of
  the steps that overlap that month;
- simulations (OM4) train the same networks, as a source whose H is the
  identity.

One objective, ``observation_evidence``, writes the training loop from the
rollout recipe (design section 1.2). It composes swappable parts, each
registered, so that three variants are configs, not subclasses:

- M0, today's training: a point-mass initializer, fixed loss weights per target
  (``likelihood: fixed_weights``), no prior;
- M1: a Gaussian likelihood with a learned noise variance R per source and
  target, including log R (``likelihood: learned_gaussian``);
- M2: M1, plus an initializer that outputs a mean and a spread, sampled by
  reparameterization, and a KL term to a fixed Gaussian prior fit to
  simulations (``prior: simulation_gaussian``), warmed up from zero.

The initializer's distribution is the model's (``model.initializer.distribution``),
not the objective's: it adds a network head that forecasts need. So M2 changes
one model field as well as the objective; see README.md.

Three further options test the design rather than make a scientific claim:
``initializer_view`` (``filter``: the past only, as at forecast time;
``smoother``: also the observations inside the training window), a
``step_noise`` slot for model error (registered, with no implementation), and
``model.dynamics`` (``shared`` across sources with per-source input adapters, or
``per_family``).

Markers: ``# Proposed: <section>`` names an API the design proposes that
doesn't exist yet. ``# Library gap:`` marks something the design doesn't cover.
``# Kept:`` marks code that stays in ``samudra.observations`` (data reading
and preparation), imported rather than ported.
"""

import abc
import dataclasses
from collections.abc import Iterator, Mapping
from typing import Annotated, Any, Literal

import numpy as np
import pandas as pd
import pydantic
import torch
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint

import samudra as sam
from samudra.config import UNetBackboneConfig

# The networks are importable, so they aren't copied. They read their layout
# constants from samudra.observations.constants, which would move with them.
from samudra.models.surface_initialized import (
    CONTEXT_CHANNELS,
    ERA5_ENCODER_WIDTH,
    HISTORY_STEPS,
    MODEL_FORCING_CHANNELS,
    OBSERVATION_FORCING_CHANNELS,
    STATE_HISTORY_STEPS,
    Evolution,
    identity_adapters,
    make_unet,
)
from samudra.observations.archive import ObservationArchive  # Kept: daily reader
from samudra.observations.losses import structured_visibility  # Kept: gap maker
from samudra.observations.replay import ReplayEntry, ReplayPool, states_at  # Kept

Families = Literal["observation", "om4-family"]
MAX_MONTH_STEPS = 7  # Five-day bins that overlap one calendar month, at most.
MAX_REPLAY_MONTHS = 12
OBSERVED_DEPTHS = 14  # IAP profiles cover the top 14 of the model's 19 levels.


# --- Distributions (1.5) -------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class Delta:
    """A point mass: what a deterministic initializer returns."""

    mean: Tensor

    def rsample(self, generator: torch.Generator | None = None) -> Tensor:
        return self.mean


@dataclasses.dataclass(frozen=True)
class DiagonalGaussian:
    """Independent Gaussians per element, sampled by reparameterization."""

    mean: Tensor
    log_std: Tensor

    def rsample(self, generator: torch.Generator | None = None) -> Tensor:
        # Library gap: 1.5 names `Delta` but specifies no distribution type,
        # and torch.distributions' rsample takes no generator, which 1.5
        # threads through start and step. So each experiment writes these.
        noise = torch.randn(
            self.mean.shape,
            generator=generator,
            device=self.mean.device,
            dtype=self.mean.dtype,
        )
        return self.mean + self.log_std.exp() * noise


Distribution = Delta | DiagonalGaussian


# --- The initializer network ---------------------------------------------------


class SurfaceInitializer(nn.Module):
    """q(s0 | y): two physical states from surface history, as a distribution.

    The inputs are ``HistoryInitializer``'s, in its order: 19 steps of SST and
    SSH, their validity, the forcing, and position and season planes. With
    ``gaussian`` off and ``window_steps`` 0, its parameters are
    ``HistoryInitializer``'s too, so today's checkpoints load (README.md, the
    equivalence check). Two options it adds:

    - ``window_steps`` > 0 (a smoother): the observations inside a training
      window enter through a zero-initialized projection. A forecast passes
      none, so the same weights serve as the filter.
    - ``gaussian``: a second head on the U-Net's features gives a log standard
      deviation per element; the mean head is unchanged.

    ``HistoryInitializer`` itself can't express either: its inputs and output
    are fixed inside ``forward``. That is a change to model code, not to the
    library.
    """

    def __init__(
        self,
        channels: int,
        surface: list[int],
        backbone: UNetBackboneConfig,
        pad: Any,
        forcing_channels: int,
        kernel_size: int,
        *,
        gaussian: bool,
        window_steps: int,
    ) -> None:
        super().__init__()
        self.channels, self.surface = channels, surface
        inputs = HISTORY_STEPS * (2 * len(surface) + forcing_channels)
        inputs += CONTEXT_CHANNELS
        self.net = make_unet(
            inputs, STATE_HISTORY_STEPS * channels, backbone, pad, kernel_size
        )
        self.input_adapters = identity_adapters(inputs)
        self.window: nn.Conv2d | None = None
        if window_steps:
            self.window = nn.Conv2d(2 * len(surface) * window_steps, inputs, 1, False)
            nn.init.zeros_(self.window.weight)
        self.log_std: nn.Conv2d | None = None
        if gaussian:
            head = nn.Conv2d(backbone.ch_width[0], STATE_HISTORY_STEPS * channels, 1)
            nn.init.zeros_(head.weight)
            nn.init.constant_(head.bias, -2.0)  # type: ignore[arg-type]  # σ ≈ 0.14
            self.log_std = head

    def forward(
        self,
        surface: Tensor,  # (batch, 19, 2, y, x), normalized
        validity: Tensor,  # (batch, 19, 2, y, x)
        forcing: Tensor,  # (batch, 19, forcing, y, x), encoded
        context: Tensor,  # (batch, 5, y, x)
        mask: Tensor,  # (channels, y, x)
        domain: str,
        window: tuple[Tensor, Tensor] | None = None,  # surface and validity, padded
    ) -> Distribution:
        masks = mask[self.surface].bool().expand_as(surface) & validity.bool()
        surface = torch.where(masks, surface, 0)
        x = torch.cat(
            (
                surface.flatten(1, 2),
                masks.to(surface.dtype).flatten(1, 2),
                context,
                forcing.flatten(1, 2),
            ),
            1,
        )
        x = self.input_adapters[domain](x)
        if window is not None:
            if self.window is None:
                raise ValueError("A smoother needs model.initializer.smoother: true")
            seen = window[1].bool() & mask[self.surface].bool()
            values = torch.where(seen, window[0], 0)
            x = x + self.window(torch.cat((values, seen.to(x.dtype)), 2).flatten(1, 2))
        features = self.net[0](x)
        b, _, h, w = features.shape
        shape = (b, STATE_HISTORY_STEPS, self.channels, h, w)
        mean = self.net[1](features).float().reshape(shape)
        # Copy measured wet surfaces; infer missing ones (HistoryInitializer's rule).
        mean[:, :, self.surface] = torch.where(
            masks[:, -STATE_HISTORY_STEPS:],
            surface[:, -STATE_HISTORY_STEPS:],
            mean[:, :, self.surface],
        )
        mean = mean * mask
        if self.log_std is None:
            return Delta(mean)
        return DiagonalGaussian(mean, self.log_std(features).float().reshape(shape))


# --- The emulator --------------------------------------------------------------


class ObservationEmulator(sam.Emulator):
    """Initializer, evolution and per-source encoders, as a Samudra emulator.

    ``start`` runs the initializer from the step inputs the data supplies
    (1.2). ``predict`` runs the evolution network for the batch's source.
    ``step`` is the library's: it masks land and applies the target, so the
    scaled residual head of ``experiment/om4-obs-best`` is ``model.target:
    {type: increments, scale: increment_rms}``, not code here.
    """

    # Proposed: 2.4 — step inputs as intervals; the season phase alongside,
    # because the phase needs the source's calendar (see README.md).
    inputs = ("season", "interval")

    def __init__(
        self,
        initializer: SurfaceInitializer,
        evolution: nn.ModuleDict,
        forcing_encoders: nn.ModuleDict,
        *,
        families: Mapping[str, Families],
        per_family: bool,
        checkpointing: bool,
        out_channels: int,
        target: Any,
    ) -> None:
        super().__init__(
            evolution,
            out_channels=out_channels,
            input_steps=STATE_HISTORY_STEPS,
            target=target,
        )
        self.initializer, self.evolution = initializer, evolution
        self.forcing_encoders = forcing_encoders
        self.families, self.per_family = dict(families), per_family
        self.checkpointing = checkpointing

    def family(self, ctx: Any) -> Families:
        # Proposed: 2.1 — `ctx.source` holds an index per window. Library gap:
        # the names it indexes aren't in the context (`ctx.source_names` here),
        # and per-source adapters choose one module per call, so a batch must
        # come from one source; nothing in the design says so.
        names = {ctx.source_names[i] for i in ctx.source.unique().tolist()}
        if len(names) != 1:
            raise ValueError(f"A batch mixes sources {sorted(names)}")
        return self.families[names.pop()]

    def context(self, ctx: Any, season: Tensor) -> Tensor:
        """Unit-sphere position and annual phase planes, (batch, 5, y, x)."""
        lat, lon = (
            ctx.geometry.lat.deg2rad(),
            ctx.geometry.lon.deg2rad(),
        )  # Proposed: 2.2
        xyz = torch.stack((lat.cos() * lon.cos(), lat.cos() * lon.sin(), lat.sin()), -3)
        b = season.shape[0]
        planes = season[:, :, None, None].expand(b, 2, *xyz.shape[-2:])
        return torch.cat((xyz.expand(b, 3, *xyz.shape[-2:]), planes), 1).float()

    def encode_forcing(self, forcing: Tensor, family: Families) -> Tensor:
        """(batch, time, source forcing, y, x) to the networks' forcing channels."""
        b, t = forcing.shape[:2]
        encoded = self.forcing_encoders[family](forcing.flatten(0, 1))
        return encoded.unflatten(0, (b, t))

    def call(self, module: nn.Module, *args: Any) -> Any:
        if self.training and self.checkpointing and torch.is_grad_enabled():
            return checkpoint(module, *args, use_reentrant=False)
        return module(*args)

    def initial(
        self,
        ctx: Any,
        *,
        surface_history: Tensor,
        surface_validity: Tensor,
        forcing_history: Tensor,
        season_history: Tensor,
        window: tuple[Tensor, Tensor] | None = None,
        **_: Any,
    ) -> Distribution:
        """The initializer's distribution over the first two states.

        Library gap: 1.5 makes what ``start`` returns a sample, but the KL term
        needs the distribution it was sampled from, so the objective calls this
        and ``start_from``; ``start`` composes them for forecasts.
        """
        family = self.family(ctx)
        return self.call(
            self.initializer,
            surface_history,
            surface_validity,
            self.encode_forcing(forcing_history, family),
            self.context(ctx, season_history[:, -1]),
            ctx.grid.label_mask,
            family,
            window,
        )

    def start_from(self, states: Tensor, ctx: Any) -> sam.RolloutState:
        return sam.RolloutState((states * ctx.grid.label_mask).flatten(1, 2))

    def start(  # type: ignore[override]
        self,
        history: Tensor | None,
        ctx: Any,
        *,
        generator: torch.Generator | None = None,  # Proposed: 1.5
        **inputs: Any,  # Proposed: 1.2, start takes step inputs
    ) -> sam.RolloutState:
        # `history`, the dense states before the window, is ignored: every
        # rollout starts from the initializer, OM4's too, as today. For
        # observations there is no dense history at all (README.md).
        return self.start_from(self.initial(ctx, **inputs).rsample(generator), ctx)

    def predict(  # type: ignore[override]
        self,
        state: sam.RolloutState,
        forcing: Tensor,
        ctx: Any,
        *,
        season: Tensor,
        **_: Any,
    ) -> tuple[Tensor, Any]:
        family = self.family(ctx)
        evolution = self.evolution[family if self.per_family else "shared"]
        output = self.call(
            evolution,
            state.history.unflatten(1, (STATE_HISTORY_STEPS, -1)),
            self.encode_forcing(forcing[:, None], family)[:, 0],
            self.context(ctx, season),
            ctx.grid.label_mask,
            family,
        )
        return output, state.memory

    def loss_units(self) -> Tensor | None:
        """Per-channel divisor that puts errors in the residual head's units.

        Library gap: a target's ``loss_coordinates`` compares a dense label in
        increment units. Observations aren't increments, so the residual
        head's units reach their errors through this, as in
        ``experiment/om4-obs-best``: q over its geometric mean.
        """
        scale = getattr(self.target, "scale", None)
        if scale is None or self.target.scale_kind == "none":
            return None
        return scale / scale.log().mean().exp()


class InitializerConfig(pydantic.BaseModel):
    backbone: UNetBackboneConfig
    distribution: Literal["delta", "diagonal_gaussian"] = "delta"
    smoother: bool = pydantic.Field(
        default=False,
        description="Build the input for a window's observations (objective.initializer_view: smoother).",
    )


@sam.register_model("surface_initialized_obs")
class SurfaceInitializedObsConfig(sam.config.BaseModelConfig):
    """The observation task's emulator. ``pad`` is the inherited U-Net field."""

    initializer: InitializerConfig
    evolution_backbone: UNetBackboneConfig
    dynamics: Literal["shared", "per_family"] = "shared"
    forcing_mode: Literal["per_source", "shared_era5"] = "per_source"
    output_kernel_size: Literal[1, 3] = 1
    activation_checkpointing: bool = True
    # Which input adapters and forcing encoder each source uses, by source name.
    families: dict[str, Families] = {"obs": "observation", "om4": "om4-family"}

    def build(self, data: Any) -> sam.Emulator:
        # Library gap (1.1, partly): `last_kernel_size` and
        # `add_3d_coordinates` are inherited and ignored here.
        variables = data.variables  # Proposed: 2.3
        channels = len(variables.prognostic)
        surface = [variables.index("thetao", depth_level=0), variables.index("zos")]
        width = (
            OBSERVATION_FORCING_CHANNELS
            if self.forcing_mode == "shared_era5"
            else MODEL_FORCING_CHANNELS
        )
        initializer = SurfaceInitializer(
            channels,
            surface,
            self.initializer.backbone,
            self.pad,
            width,
            self.output_kernel_size,
            gaussian=self.initializer.distribution == "diagonal_gaussian",
            window_steps=MAX_MONTH_STEPS if self.initializer.smoother else 0,
        )
        keys: list[str] = (
            sorted(set(self.families.values()))
            if self.dynamics == "per_family"
            else ["shared"]
        )
        evolution = nn.ModuleDict()
        for key in keys:
            evolution[key] = Evolution(
                channels,
                self.evolution_backbone,
                self.pad,  # type: ignore[arg-type]  # Library gap: `pad` is a str
                width,
                self.output_kernel_size,
            )
            evolution[key].input_adapters = identity_adapters(
                STATE_HISTORY_STEPS * channels + CONTEXT_CHANNELS + width
            )
        # Per source: ERA5's eight fields map to wind stress and heat flux,
        # starting from zero; OM4's three pass through. Shared ERA5: both pass.
        era5: nn.Module = nn.Identity()
        if self.forcing_mode == "per_source":
            last = nn.Conv2d(ERA5_ENCODER_WIDTH, MODEL_FORCING_CHANNELS, 1)
            nn.init.zeros_(last.weight)
            nn.init.zeros_(last.bias)  # type: ignore[arg-type]
            era5 = nn.Sequential(
                nn.Conv2d(OBSERVATION_FORCING_CHANNELS, ERA5_ENCODER_WIDTH, 1),
                nn.GELU(),
                last,
            )
        encoders = nn.ModuleDict({"om4-family": nn.Identity(), "observation": era5})
        # Library gap: per-source forcing widths (8 ERA5 fields for
        # observations, 3 OM4 fields) don't fit OceanData's single forcing
        # layout; 3.2's mixture must allow them (README.md).
        return ObservationEmulator(
            initializer,
            evolution,
            encoders,
            families=self.families,
            per_family=self.dynamics == "per_family",
            checkpointing=self.activation_checkpointing,
            out_channels=channels,
            target=self.target.build(data),
        )


# --- Observation operators H ---------------------------------------------------


def overlap(intervals: Tensor, bounds: Tensor) -> Tensor:
    """Each step's share of a calendar interval: (steps, batch) from (steps, batch, 2).

    ``intervals`` and ``bounds`` are start and end times in days. The shares
    of a month that the steps cover sum to one; anything else is a bug.
    """
    start = torch.maximum(intervals[..., 0], bounds[..., 0])
    end = torch.minimum(intervals[..., 1], bounds[..., 1])
    weights = (end - start).clamp_min(0) / (bounds[..., 1] - bounds[..., 0])
    if not torch.allclose(weights.sum(0), torch.ones_like(weights[0])):
        raise ValueError("The steps don't cover the target's interval")
    return weights


def masked_mse(ctx: Any, error: Tensor, valid: Tensor) -> tuple[Tensor, Tensor]:
    """Area-weighted mean of ``error`` over ``valid`` cells, per leading index.

    Returns the mean and whether each had any support.
    """
    # Proposed: 2.2 — reductions over (y, x) with the grid's own cell areas.
    area = ctx.geometry.integral(valid.float())
    total = ctx.geometry.integral(torch.where(valid, error, 0))
    return total / area.clamp_min(1e-12), area > 0


def present_mean(values: Tensor, present: Tensor) -> Tensor:
    if not present.any():
        raise ValueError("A target has no observed cell")
    return values[present].mean()


def surface_errors(
    emulator: ObservationEmulator, ctx: Any, steps: list[Any], predictions: list[Tensor]
) -> dict[str, Tensor]:
    """H for SST and SSH: the top temperature level and SSH, where observed."""
    errors: dict[str, Tensor] = {}
    units = emulator.loss_units()
    for name, (variable, level) in {"sst": ("thetao", 0), "ssh": ("zos", None)}.items():
        channel = ctx.variables.index(variable, depth_level=level)  # Proposed: 2.3
        values, present = [], []
        for step, prediction in zip(steps, predictions, strict=True):
            target = step.targets[name]  # Proposed: 2.4
            physical = ctx.normalizer.denormalize(prediction)[:, channel : channel + 1]
            scale = target.scale * (1 if units is None else units[channel])
            error = ((physical - target.value.nan_to_num()) / scale).square()
            mse, has = masked_mse(ctx, error, target.mask & target.value.isfinite())
            values.append(mse)
            present.append(has)
        errors[name] = present_mean(torch.stack(values), torch.stack(present))
    return errors


def interior_error(
    emulator: ObservationEmulator | None, ctx: Any, monthly: Tensor, target: Any
) -> Tensor:
    """IAP: monthly temperature and salinity at 14 depths; mean of the two groups.

    ``monthly`` is the normalized monthly-mean state. ``emulator`` gives the
    residual head's units, which today apply to forecasts only.
    """
    groups = []
    units = None if emulator is None else emulator.loss_units()
    physical = ctx.normalizer.denormalize(monthly)
    for variable in ("thetao", "so"):
        channels = ctx.variables.indices(variable)[:OBSERVED_DEPTHS]  # Proposed: 2.3
        rows = ctx.variables.target_rows("iap", variable)  # Library gap: target layouts
        scale = target.scale[rows] * (1 if units is None else units[channels])
        error = (
            (physical[:, channels] - target.value[:, rows].nan_to_num())
            / scale[:, None, None]
        ).square()
        valid = target.mask[:, rows] & target.value[:, rows].isfinite()
        mse, has = masked_mse(ctx, error, valid)
        groups.append(present_mean(mse, has))
    return torch.stack(groups).mean()


def monthly_means(
    steps: list[Any], predictions: list[Tensor]
) -> Iterator[tuple[Any, Tensor]]:
    """H for IAP: each month's mean of the steps that overlap it, in proportion.

    Yields each IAP target with the normalized monthly-mean state.
    """
    intervals = torch.stack([step.inputs["interval"] for step in steps])
    states = torch.stack(predictions)
    for index, step in enumerate(steps):
        if "iap" in step.targets:
            target = step.targets["iap"]
            # Library gap: 2.4's targets have no interval; a monthly mean needs one.
            weights = overlap(intervals[: index + 1], target.interval)
            yield target, (weights[..., None, None, None] * states[: index + 1]).sum(0)


def interior_errors(
    emulator: ObservationEmulator, ctx: Any, steps: list[Any], predictions: list[Tensor]
) -> Tensor:
    values = [
        interior_error(emulator, ctx, m, t)
        for t, m in monthly_means(steps, predictions)
    ]
    if not values:
        raise ValueError("An observation window holds no complete month")
    return torch.stack(values).mean()


def balanced_error(
    ctx: Any,
    predictions: Tensor,
    labels: Tensor,
    units: Tensor | None,
    skip: tuple[int, ...] = (),
) -> Tensor:
    """H = I: area-weighted MSE per channel, equal weight per physical variable."""
    if units is not None:
        predictions = predictions / units[:, None, None]
        labels = labels / units[:, None, None]
    mask = ctx.grid.label_mask.expand_as(predictions)
    per_channel, _ = masked_mse(ctx, (predictions - labels).square(), mask)
    groups = []
    for variable in ("thetao", "so", "uo", "vo", "zos"):
        channels = [c for c in ctx.variables.indices(variable) if c not in skip]
        if channels:
            groups.append(per_channel[..., channels].mean())
    return torch.stack(groups).mean()


# --- Objective parts: likelihoods, priors, step noise --------------------------


class LikelihoodConfig(sam.config.BaseConfig, abc.ABC):
    """How errors per source and target become the data term of the loss."""

    type: str = ""

    @abc.abstractmethod
    def build(self, keys: list[str]) -> nn.Module:
        """A module mapping ``(errors, source)`` to ``(term, metrics)``."""


class PriorConfig(sam.config.BaseConfig, abc.ABC):
    """A prior over the first state; the objective adds KL(q || prior)."""

    type: str = ""

    @abc.abstractmethod
    def build(self, data: Any) -> nn.Module: ...


class StepNoiseConfig(sam.config.BaseConfig, abc.ABC):
    """A slot for model error, with no implementation registered.

    An implementation's module maps ``(state, ctx, generator)`` to
    ``(perturbed state, kl term)``: noise added after each step, drawn with
    the step's generator (1.5), with a proposal of its own if the noise is
    inferred rather than sampled from its prior. README.md lists what it needs.
    """

    type: str = ""

    @abc.abstractmethod
    def build(self, data: Any) -> nn.Module: ...


# Library gap (minor): a plugin's own registries work through
# `sam.registry.new_registry`, but nothing documents that it is public, and an
# abstract base needs the same type: ignore the library's own registries carry.
LIKELIHOODS = sam.registry.new_registry("obs_likelihood", LikelihoodConfig)  # type: ignore[type-abstract]
PRIORS = sam.registry.new_registry("obs_prior", PriorConfig)  # type: ignore[type-abstract]
STEP_NOISE = sam.registry.new_registry("obs_step_noise", StepNoiseConfig)  # type: ignore[type-abstract]


class FixedWeights(nn.Module):
    """Today's weighting: a hand-set weight on each target's error."""

    def __init__(self, weights: Mapping[str, float]) -> None:
        super().__init__()
        self.weights = dict(weights)

    def forward(self, errors: Mapping[str, Tensor], source: str) -> tuple[Tensor, dict]:
        terms = [self.weights[f"{source}/{name}"] * e for name, e in errors.items()]
        return torch.stack(terms).sum(), {}


@LIKELIHOODS.register("fixed_weights")
class FixedWeightsConfig(LikelihoodConfig):
    weights: dict[str, float] = {
        "obs/iap": 0.5,
        "obs/sst": 0.25,
        "obs/ssh": 0.25,
        "om4/state": 1.0,
    }

    def build(self, keys: list[str]) -> nn.Module:
        if missing := set(keys) - set(self.weights):
            raise ValueError(f"No weight for {sorted(missing)}")
        return FixedWeights(self.weights)


class LearnedGaussian(nn.Module):
    """−log N(y; Hx, R) per element, with a learned scalar R per source and target.

    Errors arrive as mean squared errors in each target's scale, so this is
    the per-element negative log-likelihood, up to a constant: each target
    counts equally per element, not in proportion to its element count. R is
    in the target's scale squared; log R stops R shrinking for free.
    """

    def __init__(self, keys: list[str], initial_log_r: float) -> None:
        super().__init__()
        self.log_r = nn.ParameterDict(
            {key: nn.Parameter(torch.tensor(initial_log_r)) for key in keys}
        )

    def forward(self, errors: Mapping[str, Tensor], source: str) -> tuple[Tensor, dict]:
        terms, metrics = [], {}
        for name, mse in errors.items():
            log_r = self.log_r[f"{source}/{name}"]
            terms.append(0.5 * (mse * torch.exp(-log_r) + log_r))
            metrics[f"noise_std/{source}/{name}"] = (0.5 * log_r.detach()).exp()
        return torch.stack(terms).sum(), metrics


@LIKELIHOODS.register("learned_gaussian")
class LearnedGaussianConfig(LikelihoodConfig):
    initial_log_r: float = 0.0

    def build(self, keys: list[str]) -> nn.Module:
        # Library gap: an objective's parameters join the emulator's optimizer
        # with its settings, so AdamW's weight decay pulls log R toward 0
        # (R = 1). Parameter groups for an objective aren't in the design.
        return LearnedGaussian(keys, self.initial_log_r)


class SimulationGaussian(nn.Module):
    """π(s0): one Gaussian per channel (so per variable and depth), held fixed.

    Its mean and spread are a simulation's statistics in the shared normalized
    units. KL(q || π) is averaged over wet elements, so it reads per element
    like the likelihood's terms. Its weight warms up linearly from zero.
    """

    def __init__(self, mean: Tensor, std: Tensor, warmup_epochs: int) -> None:
        super().__init__()
        self.mean: Tensor
        self.log_std: Tensor
        self.register_buffer("mean", mean[:, None, None])
        self.register_buffer("log_std", std.log()[:, None, None])
        self.warmup_epochs = warmup_epochs

    def weight(self, epoch: int) -> float:
        return 1.0 if self.warmup_epochs == 0 else min(1.0, epoch / self.warmup_epochs)

    def forward(
        self, q: Distribution, mask: Tensor, epoch: int
    ) -> tuple[Tensor, Tensor]:
        if not isinstance(q, DiagonalGaussian):
            # Library gap: an objective config sees neither the model config
            # (1.4's check gets the curriculum only), so a prior with a point-
            # mass initializer fails at the first batch, not when it loads.
            raise TypeError(
                "prior needs model.initializer.distribution: diagonal_gaussian"
            )
        log_ratio = q.log_std - self.log_std
        kl = (
            0.5
            * (
                (2 * log_ratio).exp()
                + ((q.mean - self.mean) / self.log_std.exp()).square()
                - 1
            )
            - log_ratio
        )
        wet = mask.expand_as(kl)
        kl = kl[wet].mean()
        return self.weight(epoch) * kl, kl.detach()


@PRIORS.register("simulation_gaussian")
class SimulationGaussianConfig(PriorConfig):
    source: str = "om4"
    warmup_epochs: int = pydantic.Field(default=5, ge=0)

    def build(self, data: Any) -> nn.Module:
        # Proposed: 2.3 — each source's Normalizer holds its own statistics;
        # the prior is the simulation's, expressed in the shared units.
        simulation = data.source(self.source).normalizer  # Proposed: 3.2
        shared = data.normalizer  # Library gap: one normalization across sources
        mean = (simulation.mean - shared.mean) / shared.std
        return SimulationGaussian(mean, simulation.std / shared.std, self.warmup_epochs)


# --- The objective -------------------------------------------------------------


class AuxiliaryWeights(pydantic.BaseModel):
    reconstruction: float = pydantic.Field(default=0.1, ge=0)
    completion: float = pydantic.Field(default=0.1, ge=0)


class ReplayConfig(pydantic.BaseModel):
    fresh_examples: int = pydantic.Field(default=4, ge=1, description="Per update.")
    per_month: int = pydantic.Field(default=2, ge=1)
    max_age: int = pydantic.Field(
        default=250, ge=0, description="In optimizer updates."
    )


def surface_series(batch: Any) -> dict[str, Tensor]:
    """The initializer's inputs over history and window: surface, validity, forcing, season.

    History comes from ``batch.start_inputs``; the window's SST and SSH come
    from the steps' targets, normalized into the initializer's units. The
    observations inside a window are both targets and, for the monthly
    reconstruction and the smoother, inputs.
    """
    ctx, start = batch.ctx, batch.start_inputs  # Proposed: 2.4 (start inputs)
    channels = [
        ctx.variables.index("thetao", depth_level=0),
        ctx.variables.index("zos"),
    ]
    surface, valid = [], []
    for step in batch.steps:
        if step.label is not None:  # A simulation: its surface is the label's.
            surface.append(step.label[:, channels])
            valid.append(ctx.grid.label_mask[channels].expand_as(surface[-1]))
        else:
            values = torch.cat([step.targets[n].value for n in ("sst", "ssh")], 1)
            ok = (
                torch.cat([step.targets[n].mask for n in ("sst", "ssh")], 1)
                & values.isfinite()
            )
            normalized = ctx.normalizer.normalize(
                values.nan_to_num(), channels=channels
            )
            surface.append(torch.where(ok, normalized, 0))
            valid.append(ok)
    return {
        "surface": torch.cat((start["surface_history"], torch.stack(surface, 1)), 1),
        "validity": torch.cat((start["surface_validity"], torch.stack(valid, 1)), 1),
        "support": torch.cat((start["surface_support"], torch.stack(valid, 1)), 1),
        "forcing": torch.cat(
            (
                start["forcing_history"],
                torch.stack([s.forcing for s in batch.steps], 1),
            ),
            1,
        ),
        "season": torch.cat(
            (
                start["season_history"],
                torch.stack([s.inputs["season"] for s in batch.steps], 1),
            ),
            1,
        ),
    }


def history(series: Mapping[str, Tensor], end: int) -> dict[str, Any]:
    """The initializer's inputs for the 19 steps before ``end``."""
    span = slice(end - HISTORY_STEPS, end)
    return {
        "surface_history": series["surface"][:, span],
        "surface_validity": series["validity"][:, span],
        "forcing_history": series["forcing"][:, span],
        "season_history": series["season"][:, span],
    }


class ObservationEvidence(nn.Module):
    """One window: rollout fit, initializer terms, an optional KL; written from 1.2.

    It is an ``nn.Module`` so the trainer optimizes the likelihood's noise
    levels with the emulator. Per micro-batch:

    1. Hide blocks of the initializer's inputs (``structured_visibility``),
       and run the initializer on what's left: q(s0 | y).
    2. Initializer terms, on the window's own month: *completion* (the hidden
       surface, where it is known) and *reconstruction* (for observations, the
       monthly mean of the initializer's newest state at each step of the
       month, against IAP; for a simulation, its dense first states, interior
       only).
    3. Forecast: a fresh window rolls out from a sample of q (or, as a
       smoother, of q given the window's observations too); a replayed one
       from a state cached when an earlier window of the same origin ended.
    4. Data term: the likelihood of each target's error under H.
    5. Optional KL(q || prior), for fresh windows.
    6. Cache the state at the month's end for the next month's replay.
    """

    def __init__(
        self,
        likelihood: nn.Module,
        prior: nn.Module | None,
        step_noise: nn.Module | None,
        *,
        data: Any,
        view: Literal["filter", "smoother"],
        auxiliary: AuxiliaryWeights,
        replay: ReplayConfig,
        seed: int,
    ) -> None:
        super().__init__()
        self.likelihood, self.prior, self.step_noise = likelihood, prior, step_noise
        self.data, self.view, self.auxiliary, self.replay = (
            data,
            view,
            auxiliary,
            replay,
        )
        self.rng = np.random.default_rng(seed)
        self.pools = {
            name: ReplayPool(
                name, seed, per_month=replay.per_month, max_age=replay.max_age
            )
            for name in data.source_names
        }
        self.updates = self.micro_batch = self.epoch = 0

    def window(self, stage: Any) -> Any:
        # Proposed: 3.2 — a window given by a rule: `stage.length` calendar
        # months from a month's start, bins anchored at that start.
        return sam.objective.Window(
            rule=sam.data.CalendarMonths(months=stage.length),
            inputs=ObservationEmulator.inputs,
        )

    def loss(self, emulator: ObservationEmulator, batch: Any) -> Any:
        origin = batch.origins[0]  # Proposed: 2.4
        if len(batch.origins) != 1:
            raise ValueError(
                "Batches of one window: windows differ in length (README.md)"
            )
        entry = None
        if self.micro_batch >= self.replay.fresh_examples:
            entry = self.pools[origin.source].draw(self.updates)
        if entry is None:
            window = auxiliary = batch
        else:
            # Proposed: 3.1 — reads keyed by origin. Library gap: these are
            # synchronous reads in the training step; the loader's batch is
            # discarded; and a continuation's bins are anchored at the
            # original origin, not at its month, so it isn't a window 3.2's
            # rule produces. The initializer terms use the month's own window.
            device = batch.steps[0].forcing.device
            continuation = sam.data.CalendarWindow(
                origin=entry.origin, month=entry.month
            )
            window = self.data.read(
                [sam.data.Origin(entry.source, continuation)], device
            )
            auxiliary = self.data.read(
                [sam.data.Origin(entry.source, continuation.month_window())], device
            )
            origin = window.origins[0]
        ctx = window.ctx

        # 1. The initializer on the window's month, with artificial gaps.
        truth = surface_series(auxiliary)
        seed = int(self.rng.integers(2**31))
        visible = structured_visibility(truth["validity"], seed)
        series = {
            **truth,
            "surface": torch.where(visible, truth["surface"], 0),
            "validity": visible,
        }
        q = emulator.initial(auxiliary.ctx, **history(series, HISTORY_STEPS))

        # 2. Initializer terms.
        last = slice(HISTORY_STEPS - STATE_HISTORY_STEPS, HISTORY_STEPS)
        surface = [
            ctx.variables.index("thetao", depth_level=0),
            ctx.variables.index("zos"),
        ]
        hidden = truth["support"][:, last] & ~visible[:, last]
        error = (q.mean[:, :, surface] - truth["surface"][:, last]).square()
        mse, has = masked_mse(ctx, error, hidden)
        terms = {"completion": mse[has].mean() if has.any() else error.sum() * 0}
        terms["reconstruction"] = self.reconstruction(emulator, auxiliary, series, q)

        # 3. The forecast, written from the rollout recipe (1.2).
        generator = (
            None  # Proposed: 1.5 — a generator per window, seeded by the trainer
        )
        if entry is not None:
            state = sam.RolloutState(
                entry.states.to(ctx.grid.label_mask.device).flatten(1, 2)
            )
            initial = entry.states.to(state.history.device)
        else:
            if self.view == "smoother":
                observed = (
                    series["surface"][:, HISTORY_STEPS:],
                    series["validity"][:, HISTORY_STEPS:],
                )
                pad = MAX_MONTH_STEPS - observed[0].shape[1]
                if pad < 0:
                    raise ValueError("A smoother sees at most one month of steps")
                observed = (
                    nn.functional.pad(observed[0], (0, 0, 0, 0, 0, 0, 0, pad)),
                    nn.functional.pad(observed[1], (0, 0, 0, 0, 0, 0, 0, pad)),
                )
                q_forecast = emulator.initial(
                    ctx, **history(series, HISTORY_STEPS), window=observed
                )
            else:
                q_forecast = q
            initial = q_forecast.rsample(generator) * ctx.grid.label_mask
            state = emulator.start_from(initial, ctx)
        predictions: list[Tensor] = []
        for step in window.steps:
            prediction, state = emulator.step(state, step.forcing, ctx, **step.inputs)
            if self.step_noise is not None:
                state, noise_kl = self.step_noise(state, ctx, generator)
                terms["step_noise"] = terms.get("step_noise", 0) + noise_kl
            predictions.append(prediction)

        # 4. The data term: each target's error under its H, then the likelihood.
        if window[0].label is not None:  # A simulation: H = I.
            labels = torch.stack([s.label for s in window.steps])
            errors = {
                "state": balanced_error(
                    ctx, torch.stack(predictions), labels, emulator.loss_units()
                )
            }
        else:
            errors = surface_errors(emulator, ctx, window.steps, predictions)
            errors["iap"] = interior_errors(emulator, ctx, window.steps, predictions)
        fit, metrics = self.likelihood(errors, origin.source)
        loss = fit + sum(
            getattr(self.auxiliary, n) * terms[n]
            for n in ("completion", "reconstruction")
        )
        loss = loss + terms.get("step_noise", 0)

        # 5. KL(q || prior) on fresh windows; a replayed window has no q.
        if self.prior is not None and entry is None:
            kl, kl_raw = self.prior(q_forecast, ctx.grid.label_mask, self.epoch)
            loss, metrics["kl"] = loss + kl, kl_raw
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Nonfinite {origin.source} objective")

        # 6. Cache the two states at the month's end, for the next month.
        self.remember(origin, entry, window, initial, predictions)
        metrics.update(
            {f"{origin.source}/{k}": v.detach() for k, v in {**errors, **terms}.items()}
        )
        metrics["loss"] = loss.detach()
        return sam.TrainBatchOutput(loss, metrics=metrics)  # Proposed: 1.3, 1.4

    def reconstruction(
        self,
        emulator: ObservationEmulator,
        batch: Any,
        series: Mapping[str, Tensor],
        q: Distribution,
    ) -> Tensor:
        ctx = batch.ctx
        if batch[0].label is not None:
            # A simulation: the dense first two states, interior only.
            truth = batch.start_inputs["first_states"]  # Proposed: 2.4 (start inputs)
            skip = (
                ctx.variables.index("thetao", depth_level=0),
                ctx.variables.index("zos"),
            )
            return balanced_error(ctx, q.mean, truth, None, skip)
        # Observations: initialize at each step of the month from the 19
        # steps before it, and compare the month's mean with IAP. Today's
        # cost: one initializer call per step of the month.
        target = next(s.targets["iap"] for s in batch.steps if "iap" in s.targets)
        intervals = torch.stack([s.inputs["interval"] for s in batch.steps])
        weights = overlap(intervals, target.interval)
        monthly = torch.zeros_like(q.mean[:, -1])
        for index in range(len(batch.steps)):
            if weights[index].any():  # Only the steps of the window's first month.
                q_step = emulator.initial(
                    ctx, **history(series, HISTORY_STEPS + 1 + index)
                )
                monthly += weights[index][:, None, None, None] * q_step.mean[:, -1]
        return interior_error(None, ctx, monthly, target)

    def remember(
        self,
        origin: Any,
        entry: ReplayEntry | None,
        window: Any,
        initial: Tensor,
        predictions: list[Tensor],
    ) -> None:
        """Cache the two states before the first bin that crosses the month's end.

        A 31-day month takes seven five-day steps, but the next month's first
        bin starts on day 30, so its states are those after six steps.
        """
        following = (
            origin.window.next_month()
        )  # Proposed: 3.2 — None past the split or a year
        if following is None:
            return
        ends = torch.stack([s.inputs["interval"][0, 1] for s in window.steps])
        boundary = int(
            (ends <= origin.window.bounds[1]).sum()
        )  # Proposed: 2.4 intervals
        states = states_at(initial, torch.stack(predictions, 1), boundary)
        start_lead = (0 if entry is None else entry.start_lead) + boundary
        first_update = self.updates if entry is None else entry.origin_update
        self.pools[origin.source].add(
            ReplayEntry(
                origin.source,
                following.origin,
                following.month,
                start_lead,
                first_update,
                states.detach(),
            )
        )

    def after_batch(
        self, emulator: Any, batch: Any, output: Any, progress: Any
    ) -> None:
        # Proposed: 1.4 — progress, with the epoch and whether the optimizer
        # stepped. The prior's warm-up reads the epoch one batch late, and
        # the micro-batch count stands in for today's example index.
        self.epoch = progress.epoch
        self.micro_batch += 1
        if progress.optimizer_stepped:
            self.updates += 1
            self.micro_batch = 0

    def state_dict(self, *args: Any, **kwargs: Any) -> dict[str, Any]:  # type: ignore[override]
        # Proposed: 1.4 — saved per rank. Today one pool is global, on rank 0.
        # Library gap: an objective that is an nn.Module has a state_dict of
        # its own (the noise levels), which the Objective protocol's
        # state_dict (non-tensor state, such as replay pools) overloads.
        state = super().state_dict(*args, **kwargs)
        state["pools"] = {n: p.state_dict() for n, p in self.pools.items()}
        state["rng"] = self.rng.bit_generator.state
        state["counters"] = (self.updates, self.micro_batch)
        return state

    def load_state_dict(self, state: Mapping[str, Any], strict: bool = True) -> Any:  # type: ignore[override]
        state = dict(state)
        for name, pool in state.pop("pools").items():
            self.pools[name].load_state_dict(pool)
        self.rng.bit_generator.state = state.pop("rng")
        self.updates, self.micro_batch = state.pop("counters")
        return super().load_state_dict(state, strict)

    @torch.no_grad()
    def validate(self, emulator: ObservationEmulator, batch: Any) -> dict[str, Tensor]:
        """A year from the validation origin, scored against observations.

        Today's selection metric: each observed channel's area-weighted RMSE in
        physical units over its time steps (five-day SST and SSH, monthly T at
        depths 1–13 and S at 0–13), divided by its normalization standard
        deviation, then averaged over channels.
        """
        # Proposed: 1.3 — validation returns named metrics.
        ctx, start = batch.ctx, batch.start_inputs
        state = emulator.start(None, ctx, **start)
        predictions = []
        for step in batch.steps:
            prediction, state = emulator.step(state, step.forcing, ctx, **step.inputs)
            predictions.append(prediction)
        std = ctx.normalizer.std  # Proposed: 2.3
        scores: dict[str, list[Tensor]] = {}
        for name, (variable, level) in {
            "sst": ("thetao", 0),
            "ssh": ("zos", None),
        }.items():
            channel = ctx.variables.index(variable, depth_level=level)
            for step, prediction in zip(batch.steps, predictions, strict=True):
                target = step.targets[name]
                error = (
                    ctx.normalizer.denormalize(prediction)[:, channel]
                    - target.value[:, 0].nan_to_num()
                ).square()
                mse, has = masked_mse(
                    ctx, error, target.mask[:, 0] & target.value[:, 0].isfinite()
                )
                scores.setdefault(name, []).extend(mse[has].sqrt() / std[channel])
        for target, monthly in monthly_means(batch.steps, predictions):
            monthly = ctx.normalizer.denormalize(monthly)
            for variable, first in (("thetao", 1), ("so", 0)):
                rows = ctx.variables.target_rows("iap", variable)
                for depth in range(first, OBSERVED_DEPTHS):
                    channel = ctx.variables.index(variable, depth_level=depth)
                    value = target.value[:, rows[depth]]
                    mse, has = masked_mse(
                        ctx,
                        (monthly[:, channel] - value.nan_to_num()).square(),
                        target.mask[:, rows[depth]] & value.isfinite(),
                    )
                    scores.setdefault(f"{variable}_{depth}", []).extend(
                        mse[has].sqrt() / std[channel]
                    )
        per_channel = {
            name: torch.stack(values).mean() for name, values in scores.items()
        }
        return {
            "normalized_rmse/channel_mean": torch.stack(
                list(per_channel.values())
            ).mean(),
            **{f"normalized_rmse/{name}": value for name, value in per_channel.items()},
        }


@sam.register_objective("observation_evidence")
class ObservationEvidenceConfig(sam.config.ObjectiveConfig):
    """M0, M1 and M2 are choices of ``likelihood`` and ``prior``."""

    likelihood: Annotated[LikelihoodConfig, LIKELIHOODS.slot] = FixedWeightsConfig()
    prior: Annotated[PriorConfig, PRIORS.slot] | None = None
    step_noise: Annotated[StepNoiseConfig, STEP_NOISE.slot] | None = None
    initializer_view: Literal["filter", "smoother"] = "filter"
    auxiliary: AuxiliaryWeights = AuxiliaryWeights()
    replay: ReplayConfig = ReplayConfig()

    def check(self, curriculum: Any) -> None:  # Proposed: 1.4
        if any(stage.length > MAX_REPLAY_MONTHS for stage in curriculum.stages):
            raise ValueError("A window is at most a year of calendar months")
        if self.initializer_view == "smoother" and any(
            s.length != 1 for s in curriculum.stages
        ):
            raise ValueError("A smoother sees one month of observations")

    def build(
        self, loss: Any, data: Any, *, seed: int
    ) -> nn.Module:  # Proposed: 1.4 (seed)
        # `loss` is the config's generic loss, which this objective doesn't
        # use: its comparisons are the observation operators above.
        keys = [
            f"{source}/{name}"
            for source in data.source_names
            for name in data.source(source).target_names
        ]
        return ObservationEvidence(
            self.likelihood.build(keys),
            None if self.prior is None else self.prior.build(data),
            None if self.step_noise is None else self.step_noise.build(data),
            data=data,
            view=self.initializer_view,
            auxiliary=self.auxiliary,
            replay=self.replay,
            seed=seed,
        )


# --- Data: observations, and a simulation seen as observations -----------------


def season(midpoints: pd.DatetimeIndex | list[Any]) -> np.ndarray:
    """(time, 2): sine and cosine of the annual phase, in the dates' own calendar."""
    phases = []
    for t in midpoints:
        first, last = type(t)(t.year, 1, 1), type(t)(t.year + 1, 1, 1)
        phases.append(
            2 * np.pi * (t - first).total_seconds() / (last - first).total_seconds()
        )
    return np.stack((np.sin(phases), np.cos(phases)), 1).astype(np.float32)


@sam.register_data_source("daily_observations")
class ObservationSourceConfig(sam.data.WindowSourceConfig):  # Proposed: 3.2
    """Gridded SST, SSH, ERA5 and IAP, read in five-day bins from the daily archive.

    Library gap: `register_data_source` takes subclasses of a config for a
    Zarr store of canonical channels on one time axis. This source has no
    such store; 3.2 needs a source that produces windows by a rule.
    """

    archive: str = "obs/daily"
    normalization: str = "obs/normalization"
    train: tuple[str, str] = ("1993-05", "2013-07")
    validation_origin: str = "2013-11-01"
    validation_steps: int = 73
    target_names: tuple[str, ...] = ("sst", "ssh", "iap")

    def build(self, data_root: Any, *, context: Any) -> "ObservationSource":
        return ObservationSource(self, data_root, context)


class ObservationSource:
    """Reads one window: 19 history bins, then the window's bins, with targets."""

    def __init__(self, cfg: ObservationSourceConfig, root: Any, context: Any) -> None:
        self.cfg, self.archive = cfg, ObservationArchive(root / cfg.archive)  # Kept
        stats = dict(np.load(root / cfg.normalization / "statistics.npz"))
        self.era5 = (
            stats["atmosphere_mean"][:, None, None],
            stats["atmosphere_std"][:, None, None],
        )
        self.surface_std, self.interior_std = (
            stats["surface_std"],
            stats["interior_std"],
        )
        # Library gap: the observations live on OM4's grid and take its
        # geometry, masks, variables and normalization; one source's context
        # comes from another (`context=`), which the design doesn't describe.
        self.context = context
        ctx = context
        self.surface = [
            ctx.variables.index("thetao", depth_level=0),
            ctx.variables.index("zos"),
        ]
        self.wet = ctx.grid.label_mask[self.surface].cpu().numpy()
        self.interior = np.concatenate(
            [
                ctx.grid.label_mask[ctx.variables.indices(v)[:OBSERVED_DEPTHS]]
                .cpu()
                .numpy()
                for v in ("thetao", "so")
            ]
        )
        self.interior[0] = False  # Supplied SST is not interior supervision.

    def windows(self, split: str) -> list[Any]:
        if split == "validation":
            return [
                sam.data.CalendarWindow.steps_from(
                    self.cfg.validation_origin, self.cfg.validation_steps
                )
            ]
        months = pd.period_range(*self.cfg.train, freq="M")
        return [
            sam.data.CalendarWindow(origin=m.start_time) for m in months
        ]  # Proposed: 3.2

    def validity(self, rng: np.random.Generator) -> np.ndarray:
        """A random training month's history validity, (19, 2, y, x): OM4's coverage."""
        months = pd.period_range(*self.cfg.train, freq="M")
        month = months[int(rng.integers(len(months)))]
        starts, ends = sam.data.CalendarWindow(origin=month.start_time).bins(
            history=HISTORY_STEPS
        )
        values = self.archive.read_intervals(
            starts[:HISTORY_STEPS], ends[:HISTORY_STEPS]
        )
        surface = np.concatenate([values["sst"], values["adt"][:, :1]], axis=1)
        return np.isfinite(surface) & self.wet

    def read(self, window: Any, device: torch.device) -> Any:
        starts, ends = window.bins(
            history=HISTORY_STEPS
        )  # Proposed: 3.2, history first
        values = self.archive.read_intervals(starts, ends)  # Kept
        surface = np.concatenate([values["sst"], values["adt"][:, :1]], axis=1)
        valid = np.isfinite(surface) & self.wet
        forcing = (values["era5"] - self.era5[0]) / self.era5[1]
        phases = season(starts + (ends - starts) / 2)

        def t(a: Any) -> Tensor:
            return torch.as_tensor(np.asarray(a), device=device)[None]

        h = HISTORY_STEPS
        normalized = self.context.normalizer.normalize(
            t(np.where(valid, surface, 0)), channels=self.surface
        )[0]
        # Proposed: 1.4 (public ModelBatch), 2.1 (one context per source).
        batch = sam.ModelBatch(self.context.to(device))
        batch.start_inputs = {  # Proposed: 2.4 (start inputs are beyond the doc)
            "surface_history": normalized[None, :h] * t(valid[:h]),
            "surface_validity": t(valid[:h]),
            "surface_support": t(valid[:h]),
            "forcing_history": t(forcing[:h]),
            "season_history": t(phases[:h]),
        }
        days = (starts - pd.Timestamp("1970-01-01")).days.to_numpy(np.float64)
        for k in range(h, len(starts)):
            # Proposed: 2.4, named targets. Library gap: the name. 2.4 calls
            # them targets, and `samudra.targets` (`model.target: increments`)
            # is already something else; `StepTarget` here. `scale` is beyond
            # the doc too: observation errors are scaled by observation stds.
            targets = {
                name: sam.StepTarget(
                    t(surface[k, c : c + 1]),
                    t(self.wet[c : c + 1]),
                    scale=float(self.surface_std[c]),
                )
                for c, name in enumerate(("sst", "ssh"))
            }
            batch.append(
                prognostic=None,  # Library gap: no dense history for observations
                forcing=t(forcing[k]),
                label=None,  # Proposed: 2.4, optional label
                inputs={"season": t(phases[k]), "interval": t([days[k], days[k] + 5])},
                targets=targets,
            )
        for month in window.complete_months():  # Proposed: 3.2
            path = self.archive.root / "iap" / str(month.year) / f"{month}.npz"
            with np.load(path) as saved:  # Kept: the archive's IAP layout
                interior = saved["values"].reshape(-1, *self.wet.shape[-2:])
            first = (month.start_time - pd.Timestamp("1970-01-01")).days
            last = (
                month.end_time.normalize()
                + pd.Timedelta(days=1)
                - pd.Timestamp("1970-01-01")
            ).days
            step = max(
                i
                for i, s in enumerate(batch.steps)
                if s.inputs["interval"][0, 0] < last
            )
            batch.steps[step].targets["iap"] = sam.StepTarget(
                t(interior),
                t(self.interior),
                scale=torch.as_tensor(self.interior_std, device=device),
                interval=t([first, last]),
            )  # Library gap: a target's interval and its own channel layout
        batch.origins = [sam.data.Origin(self.cfg.name, window)]  # Proposed: 2.4
        return batch


@sam.register_data_source("simulation_as_observations")
class SimulationAsObservationsConfig(sam.data.WindowSourceConfig):  # Proposed: 3.2
    """A simulation whose windows also carry the observation task's inputs.

    It wraps the library's own source (``om4``), read in calendar-month
    windows with 19 history steps. It adds the initializer's surface inputs,
    masked by a random observed month's coverage, so the initializer learns to
    fill realistic gaps.
    """

    simulation: Annotated[
        Any, sam.config.SOURCES.slot
    ]  # Library gap: a source inside a source
    coverage_from: str = "obs"
    forcing_from: Literal["own", "obs"] = "own"  # "obs": ERA5 at the simulation's bins
    target_names: tuple[str, ...] = ("state",)

    def build(
        self, data_root: Any, *, context: Any, sources: Mapping[str, Any]
    ) -> "SimulationSource":
        return SimulationSource(
            self, self.simulation.build(data_root), sources[self.coverage_from], context
        )


class SimulationSource:
    def __init__(
        self,
        cfg: SimulationAsObservationsConfig,
        simulation: Any,
        observations: ObservationSource,
        context: Any,
    ) -> None:
        self.cfg, self.simulation, self.observations = cfg, simulation, observations
        self.context = context
        self.rng = np.random.default_rng()  # Library gap: no seed reaches a source

    def windows(self, split: str) -> list[Any]:
        return self.simulation.windows(
            split, rule=sam.data.CalendarMonths(months=1)
        )  # Proposed: 3.2

    def read(self, window: Any, device: torch.device) -> Any:
        # Proposed: 3.1 and 3.2 — the library's read, with 19 history states
        # (more than the emulator's two inputs) and their forcing, normalized
        # with the shared normalization (Library gap: not the source's own).
        batch = self.simulation.read(
            window, device, history=HISTORY_STEPS, normalizer=self.context.normalizer
        )
        states = batch.start_inputs.pop("states")  # (1, 19, channels, y, x)
        surface = states[:, :, self.observations.surface]
        wet = (
            self.context.grid.label_mask[self.observations.surface]
            .to(device)
            .expand_as(surface)
        )
        # Library gap: a source that reads another source's data (the
        # observations' coverage) at read time.
        coverage = torch.as_tensor(self.observations.validity(self.rng), device=device)[
            None
        ]
        if self.cfg.forcing_from == "obs":
            # Library gap: forcing from another store, at this source's bins.
            starts, ends = window.bins(history=HISTORY_STEPS)
            raw = self.observations.archive.read_intervals(starts, ends)["era5"]
            era5 = torch.as_tensor(
                (raw - self.observations.era5[0]) / self.observations.era5[1],
                device=device,
            )[None]
            batch.start_inputs["forcing_history"] = era5[:, :HISTORY_STEPS]
            for k, step in enumerate(batch.steps):
                batch.steps[k] = dataclasses.replace(
                    step, forcing=era5[:, HISTORY_STEPS + k]
                )
        batch.start_inputs.update(
            # The true surface everywhere wet: the completion term's label.
            # The initializer sees it only where observations would.
            surface_history=surface * wet,
            surface_validity=wet & coverage,
            surface_support=wet,
            first_states=states[:, -STATE_HISTORY_STEPS:],
        )
        return batch
