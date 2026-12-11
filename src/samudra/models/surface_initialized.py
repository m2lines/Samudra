# SPDX-FileCopyrightText: 2026 Samudra Authors
# SPDX-License-Identifier: Apache-2.0

"""Initialize physical ocean states from surface history, then evolve them.

The recurrent state contains two frames of normalized physical fields. The data
preparation step supplies the normalization and history length. Tensor annotations
use batch, time, channel, latitude (height) and longitude (width) axes in that order.
"""

from collections.abc import Callable, Sequence
from contextlib import nullcontext
from functools import partial
from typing import Literal, NamedTuple, ParamSpec, Self, cast

import torch
from jaxtyping import Bool, Float
from pydantic import Field, model_validator
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from samudra.config import UNetBackboneConfig
from samudra.config_base import BaseConfig
from samudra.models.residual import ResidualHead
from samudra.observations.constants import (
    CONTEXT_CHANNELS,
    GEOMETRY_CHANNELS,
    HISTORY_STEPS,
    MODEL_FORCING_CHANNELS,
    MODEL_TASKS,
    OBSERVATION_FORCING_CHANNELS,
    SPHERICAL_COORDINATE_CHANNELS,
    STATE_HISTORY_STEPS,
    SURFACE_NAMES,
    ModelTask,
)

SurfaceHistory = Float[Tensor, "batch time surface height width"]
SurfaceValidity = Bool[Tensor, "batch time surface height width"]
ForcingHistory = Float[Tensor, "batch time forcing height width"]
Context = Float[Tensor, "batch context height width"]
ContextHistory = Float[Tensor, "batch time context height width"]
WetMask = Bool[Tensor, "channels height width"]
PhysicalStates = Float[Tensor, "batch state_history channels height width"]
Predictions = Float[Tensor, "batch time channels height width"]
Padding = Literal["circular", "constant", "reflect", "replicate"]

# Unit-sphere neighbor distances at one degree are approximately 0.017. Scaling
# by 100 gives order-one spacing inputs alongside the other geometry features.
GEOMETRY_DISTANCE_SCALE = 100.0
ERA5_ADAPTER_WIDTH = 32
OperationArgs = ParamSpec("OperationArgs")


class ForecastContinuation(NamedTuple):
    predictions: Predictions
    states: PhysicalStates  # Last STATE_HISTORY_STEPS frames, for the next call.


class InitializedForecast(NamedTuple):
    predictions: Predictions
    initial_states: PhysicalStates


class SurfaceInitializedConfig(BaseConfig):
    """Surface initializer and evolution networks share a backbone definition.

    For regional grids, select a nonperiodic ``pad`` and a nonperiodic backbone
    upsampling block, such as ``bilinear_upsample``.
    """

    backbone: UNetBackboneConfig
    pad: Padding = "circular"
    initializer_backbone: UNetBackboneConfig | None = None
    evolution_backbone: UNetBackboneConfig | None = None
    forcing_mode: Literal["native", "shared_era5"] = "native"
    output_kernel_size: Literal[1, 3] = 1
    activation_checkpointing: bool = True
    history_steps: int = Field(default=HISTORY_STEPS, ge=STATE_HISTORY_STEPS)
    tasks: tuple[ModelTask, ...] = MODEL_TASKS
    residual: Literal["increment_rms"] | None = Field(
        default=None,
        description=(
            "``increment_rms``: the evolution network predicts each step's change "
            "in units of the channel's typical one-step change (the scaled "
            "residual head of #1043), and forecast losses are compared in those "
            "units. Unset: it predicts whole states. The typical change comes "
            "from the data (``data.increment_rms``)."
        ),
    )

    @model_validator(mode="after")
    def valid_backbone(self) -> Self:
        if not self.tasks or len(set(self.tasks)) != len(self.tasks):
            raise ValueError("Task adapters must be nonempty and unique")
        for cfg in (self.backbone, self.initializer_backbone, self.evolution_backbone):
            if cfg is None:
                continue
            if not cfg.ch_width or any(width <= 0 for width in cfg.ch_width):
                raise ValueError("U-Net widths must be positive")
            if not len(cfg.ch_width) == len(cfg.dilation) == len(cfg.n_layers):
                raise ValueError(
                    "Backbone widths, dilations and layer counts must align"
                )
            if any(value <= 0 for value in (*cfg.dilation, *cfg.n_layers)):
                raise ValueError("Backbone dilations and layer counts must be positive")
        return self

    def build(
        self, names: Sequence[str], increment_scale: Tensor | None = None
    ) -> "SurfaceInitializedModel":
        """``increment_scale`` is q, each channel's typical one-step change in
        normalized units; required exactly when ``residual`` is set.
        """
        if (self.residual is None) != (increment_scale is None):
            raise ValueError(
                "model.residual: increment_rms needs the data's increment scale, "
                "and only it does"
            )
        residual = (
            None
            if increment_scale is None
            else ResidualHead(
                scale=increment_scale, output_steps=1, scale_kind="increment_rms"
            )
        )
        return SurfaceInitializedModel(
            names,
            backbone=self.backbone,
            pad=self.pad,
            initializer_backbone=self.initializer_backbone,
            evolution_backbone=self.evolution_backbone,
            forcing_mode=self.forcing_mode,
            output_kernel_size=self.output_kernel_size,
            activation_checkpointing=self.activation_checkpointing,
            history_steps=self.history_steps,
            tasks=self.tasks,
            residual=residual,
        )


class PhysicalReadout(nn.Module):
    """Samudra's zonal/meridional padding and float32 physical output head."""

    def __init__(
        self, inputs: int, outputs: int, kernel_size: int, pad: Padding
    ) -> None:
        super().__init__()
        self.pad = pad
        self.padding = kernel_size // 2
        self.conv = nn.Conv2d(inputs, outputs, kernel_size)

    def forward(
        self, values: Float[Tensor, "batch channels height width"]
    ) -> Float[Tensor, "batch outputs height width"]:
        p = self.padding
        values = F.pad(values, (p, p, 0, 0), mode=self.pad)
        values = F.pad(values, (0, 0, p, p), mode="constant")
        with torch.autocast(values.device.type, enabled=False):
            return self.conv(values.float())


def make_unet(
    inputs: int,
    outputs: int,
    config: UNetBackboneConfig,
    pad: Padding,
    kernel_size: int = 1,
) -> nn.Sequential:
    """Build a shared U-Net followed by a physical-channel projection."""
    backbone = config.build(inputs, pad=pad, checkpointing=None)
    head = (
        nn.Conv2d(config.ch_width[0], outputs, 1)
        if kernel_size == 1
        else PhysicalReadout(config.ch_width[0], outputs, kernel_size, pad)
    )
    return nn.Sequential(backbone, head)


def identity_adapters(
    channels: int, tasks: Sequence[ModelTask] = MODEL_TASKS
) -> nn.ModuleDict:
    """Create one identity channel projection per model task."""
    # Identity adapters must not perturb the backbone initialization RNG.
    with torch.random.fork_rng(devices=[]):
        adapters = nn.ModuleDict()
        for task in tasks:
            layer = nn.Conv2d(channels, channels, 1)
            nn.init.dirac_(layer.weight)
            assert layer.bias is not None
            nn.init.zeros_(layer.bias)
            adapters[task] = layer
    return adapters


def geometry_planes(
    context: Context, mask: WetMask
) -> Float[Tensor, "batch geometry height width"]:
    """Return spacing x/y, extent x/y, reserved, wet-any and wet-fraction planes.

    Context begins with unit-sphere x/y/z coordinates. Spacing is chord distance
    scaled by GEOMETRY_DISTANCE_SCALE; extent is measured in radians. Wetness is
    computed across physical channels. The reserved geometry plane is zero.
    """
    xyz = context[:, :SPHERICAL_COORDINATE_CHANNELS].float()
    h, w = xyz.shape[-2:]
    if min(h, w) < 2:
        raise ValueError("Geometry needs at least two cells in each direction")
    dx = (xyz[..., 1:] - xyz[..., :-1]).square().sum(1, keepdim=True).sqrt()
    dy = (xyz[..., 1:, :] - xyz[..., :-1, :]).square().sum(1, keepdim=True).sqrt()
    dx = F.pad(dx, (0, 1, 0, 0), mode="replicate")
    dy = F.pad(dy, (0, 0, 0, 1), mode="replicate")
    lon = torch.atan2(xyz[:, 1:2], xyz[:, 0:1])
    delta = lon[..., 1:] - lon[..., :-1]
    delta = torch.atan2(delta.sin(), delta.cos()).abs().mean((-2, -1), keepdim=True)
    lat = xyz[:, 2:3].clamp(-1, 1).asin()
    height = (lat[..., 1:, :] - lat[..., :-1, :]).abs().mean((-2, -1), keepdim=True) * h
    return torch.cat(
        (
            GEOMETRY_DISTANCE_SCALE * dx,
            GEOMETRY_DISTANCE_SCALE * dy,
            (delta * w).expand_as(dx),
            height.expand_as(dx),
            torch.zeros_like(dx),
            mask.any(0)[None, None].expand_as(dx).float(),
            mask.float().mean(0)[None, None].expand_as(dx),
        ),
        1,
    )


class HistoryInitializer(nn.Module):
    """Infer two physical states from a configured number of surface frames."""

    def __init__(
        self,
        names: Sequence[str],
        backbone: UNetBackboneConfig,
        pad: Padding,
        forcing_channels: int = MODEL_FORCING_CHANNELS,
        kernel_size: int = 1,
        history_steps: int = HISTORY_STEPS,
        tasks: Sequence[ModelTask] = MODEL_TASKS,
    ) -> None:
        super().__init__()
        self.history = history_steps
        self.channels = len(names)
        self.surface = [names.index(name) for name in SURFACE_NAMES]
        # Per step: measured surfaces, their validity, and physical forcing.
        history_channels = 2 * len(SURFACE_NAMES) + forcing_channels
        inputs = self.history * history_channels + CONTEXT_CHANNELS
        self.net = make_unet(
            inputs, STATE_HISTORY_STEPS * self.channels, backbone, pad, kernel_size
        )
        self.input_adapters = identity_adapters(inputs, tasks)

    def forward(
        self,
        surface: SurfaceHistory,
        past_forcing: ForcingHistory,
        context: Context,
        mask: WetMask,
        input_mask: SurfaceValidity | None = None,
        task: ModelTask = "observation",
    ) -> PhysicalStates:
        surface = surface[:, -self.history :]
        if surface.ndim != 5 or surface.shape[1:3] != (
            self.history,
            len(SURFACE_NAMES),
        ):
            raise ValueError(
                f"Initialization requires {self.history} frames of {SURFACE_NAMES}"
            )
        b, _, _, h, w = surface.shape
        masks = mask[self.surface].bool().expand_as(surface)
        if input_mask is not None:
            if input_mask[:, -self.history :].shape != surface.shape:
                raise ValueError("Per-frame surface validity must match the history")
            masks = masks & input_mask[:, -self.history :].bool()
        # Invalid values never enter the network, even if callers use NaN fill.
        surface = torch.where(masks, surface, 0)
        inputs = torch.cat(
            (
                surface.flatten(1, 2),
                masks.to(surface.dtype).flatten(1, 2),
                context,
                past_forcing[:, -self.history :].flatten(1, 2),
            ),
            1,
        )
        result = self.net(self.input_adapters[task](inputs)).float()
        result = result.reshape(b, STATE_HISTORY_STEPS, self.channels, h, w)
        # Copy measured wet surfaces; infer missing surfaces.
        result[:, :, self.surface] = torch.where(
            masks[:, -STATE_HISTORY_STEPS:],
            surface[:, -STATE_HISTORY_STEPS:],
            result[:, :, self.surface],
        )
        return result * mask


class Evolution(nn.Module):
    input_adapters: nn.ModuleDict

    def __init__(
        self,
        channels: int,
        backbone: UNetBackboneConfig,
        pad: Padding,
        forcing_channels: int = MODEL_FORCING_CHANNELS,
        kernel_size: int = 1,
    ) -> None:
        super().__init__()
        inputs = STATE_HISTORY_STEPS * channels + CONTEXT_CHANNELS + forcing_channels
        self.geometry = nn.Conv2d(GEOMETRY_CHANNELS, inputs, 1, bias=False)
        nn.init.zeros_(self.geometry.weight)
        self.net = make_unet(inputs, channels, backbone, pad, kernel_size)
        # Input adapters are attached after the atmospheric forcing adapter.

    def forward(
        self,
        states: PhysicalStates,
        forcing: ForcingHistory,
        context: Context,
        mask: WetMask,
        lead: int,
        task: ModelTask = "observation",
    ) -> Float[Tensor, "batch channels height width"]:
        inputs = torch.cat((states.flatten(1, 2), context, forcing[:, lead - 1]), 1)
        inputs = self.input_adapters[task](inputs)
        inputs = inputs + self.geometry(geometry_planes(context, mask))
        return self.net(inputs).float() * mask


class SurfaceInitializedModel(nn.Module):
    """Surface-initialized model; OM4 and CM4 share the ``om4-family`` adapter."""

    adapter: nn.Module

    def __init__(
        self,
        names: Sequence[str],
        *,
        backbone: UNetBackboneConfig,
        pad: Padding = "circular",
        activation_checkpointing: bool = True,
        initializer_backbone: UNetBackboneConfig | None = None,
        evolution_backbone: UNetBackboneConfig | None = None,
        forcing_mode: Literal["native", "shared_era5"] = "native",
        output_kernel_size: Literal[1, 3] = 1,
        history_steps: int = HISTORY_STEPS,
        tasks: tuple[ModelTask, ...] = MODEL_TASKS,
        residual: ResidualHead | None = None,
    ) -> None:
        super().__init__()
        self.names = tuple(names)
        if residual is not None and residual.scale.shape != (len(self.names),):
            raise ValueError("The residual head needs one scale per state channel")
        # Absent from the state dict when unset, so whole-state and residual
        # checkpoints refuse to load into each other's models.
        self.residual = residual
        config = SurfaceInitializedConfig(
            backbone=backbone,
            pad=pad,
            activation_checkpointing=activation_checkpointing,
            initializer_backbone=initializer_backbone,
            evolution_backbone=evolution_backbone,
            forcing_mode=forcing_mode,
            output_kernel_size=output_kernel_size,
            history_steps=history_steps,
            tasks=tasks,
        )
        self.history_steps = config.history_steps
        self.tasks = config.tasks
        self.forcing_mode = forcing_mode
        forcing_channels = (
            OBSERVATION_FORCING_CHANNELS
            if forcing_mode == "shared_era5"
            else MODEL_FORCING_CHANNELS
        )
        # Independently configured initializers must not change processor weights
        # or subsequent data RNG streams when their width changes.
        with (
            torch.random.fork_rng(devices=[])
            if initializer_backbone is not None
            else nullcontext()
        ):
            self.initializer = HistoryInitializer(
                names,
                initializer_backbone or config.backbone,
                config.pad,
                forcing_channels,
                output_kernel_size,
                history_steps,
                tasks,
            )
        self.evolution = Evolution(
            len(names),
            evolution_backbone or config.backbone,
            config.pad,
            forcing_channels,
            output_kernel_size,
        )
        if forcing_mode == "shared_era5":
            self.adapter = nn.Identity()
        else:
            self.adapter = nn.Sequential(
                nn.Conv2d(OBSERVATION_FORCING_CHANNELS, ERA5_ADAPTER_WIDTH, 1),
                nn.GELU(),
                nn.Conv2d(ERA5_ADAPTER_WIDTH, MODEL_FORCING_CHANNELS, 1),
            )
            final = self.adapter[-1]
            assert isinstance(final, nn.Conv2d) and final.bias is not None
            nn.init.zeros_(final.weight)
            nn.init.zeros_(final.bias)
        self.evolution.input_adapters = identity_adapters(
            STATE_HISTORY_STEPS * len(names) + CONTEXT_CHANNELS + forcing_channels,
            tasks,
        )
        self.activation_checkpointing = activation_checkpointing

    def loss_scale(self) -> Float[Tensor, " channels"] | None:
        """Divisor that puts forecast errors in the residual head's units.

        Errors divided by q are errors in units of each channel's typical
        one-step change, as in #1043. q is divided by its geometric mean, so
        the per-channel weighting is #1043's while the overall size of the
        forecast loss stays near that of a whole-state loss: the snapshot
        objective adds unscaled initializer terms to it, and the gradient is
        clipped. None for a model that predicts whole states.
        """
        if self.residual is None:
            return None
        scale = self.residual.scale
        return scale / scale.log().mean().exp()

    def call(
        self,
        function: Callable[OperationArgs, Tensor],
        *args: OperationArgs.args,
        **kwargs: OperationArgs.kwargs,
    ) -> Tensor:
        """Call a tensor operation, retaining activations according to config."""
        if self.training and self.activation_checkpointing and torch.is_grad_enabled():
            return cast(
                Tensor,
                checkpoint(partial(function, **kwargs), *args, use_reentrant=False),
            )
        return function(*args, **kwargs)

    def adapt(self, atmosphere: ForcingHistory) -> ForcingHistory:
        """Map ERA5 channels to model wind stress and surface heat-flux channels."""
        if self.forcing_mode == "shared_era5":
            return atmosphere
        b, t, _, h, w = atmosphere.shape
        return self.adapter(
            atmosphere.reshape(b * t, OBSERVATION_FORCING_CHANNELS, h, w)
        ).reshape(b, t, MODEL_FORCING_CHANNELS, h, w)

    def forcing(self, values: ForcingHistory, task: ModelTask) -> ForcingHistory:
        if task not in self.tasks:
            raise ValueError(f"Task must be one of {self.tasks}")
        expected = (
            OBSERVATION_FORCING_CHANNELS
            if task == "observation" or self.forcing_mode == "shared_era5"
            else MODEL_FORCING_CHANNELS
        )
        if values.ndim != 5 or values.shape[2] != expected:
            raise ValueError(f"{task} forcing requires {expected} channels")
        return (
            self.adapt(values)
            if task == "observation" and self.forcing_mode == "native"
            else values
        )

    def initialize(
        self,
        surface: SurfaceHistory,
        atmosphere: ForcingHistory,
        context: Context,
        mask: WetMask,
        validity: SurfaceValidity,
        task: ModelTask = "observation",
    ) -> PhysicalStates:
        return self.call(
            self.initializer,
            surface,
            self.forcing(atmosphere, task),
            context,
            mask,
            validity,
            task,
        )

    def continue_forecast(
        self,
        states: PhysicalStates,
        forcing: ForcingHistory,
        contexts: ContextHistory,
        mask: WetMask,
        start_lead: int = 1,
        task: ModelTask = "observation",
    ) -> ForecastContinuation:
        """Continue cached states and return predictions plus the final state pair.

        ``start_lead`` is the absolute first output lead (one-based processor
        steps). The loader supplies forcing and context for that lead onward.
        The caller owns detaching the final state pair before saving for replay.
        """
        if start_lead < 1 or int(start_lead) != start_lead:
            raise ValueError("start_lead must be a positive integer")
        if states.ndim != 5 or states.shape[1:3] != (
            STATE_HISTORY_STEPS,
            len(self.names),
        ):
            raise ValueError("Replay state must contain exactly two physical frames")
        if contexts.ndim != 5 or contexts.shape[:2] != forcing.shape[:2]:
            raise ValueError("Future forcing and context frames must align")
        if forcing.shape[1] == 0:
            raise ValueError("A continuation needs at least one future step")
        forcing = self.forcing(forcing, task)
        predictions: list[Tensor] = []
        for step in range(forcing.shape[1]):
            predicted = self.call(
                self.evolution,
                states,
                forcing[:, step : step + 1],
                contexts[:, step],
                mask,
                1,
                task,
            )
            if self.residual is not None:
                # The network's output is the change in units of q; land stays 0.
                predicted = self.residual(states.flatten(1, 2), predicted) * mask
            predictions.append(predicted)
            states = torch.stack((states[:, -1], predicted), 1)
        return ForecastContinuation(torch.stack(predictions, 1), states)

    def forecast(
        self,
        surface: SurfaceHistory,
        atmosphere: ForcingHistory,
        contexts: ContextHistory,
        mask: WetMask,
        validity: SurfaceValidity,
        task: ModelTask = "observation",
    ) -> InitializedForecast:
        history = self.history_steps
        initial = self.initialize(
            surface[:, :history],
            atmosphere[:, :history],
            contexts[:, history - 1],
            mask,
            validity[:, :history],
            task,
        )
        predictions, _ = self.continue_forecast(
            initial,
            atmosphere[:, history:],
            contexts[:, history:],
            mask,
            task=task,
        )
        return InitializedForecast(predictions, initial)

    def reconstruct_month(
        self,
        surface: SurfaceHistory,
        atmosphere: ForcingHistory,
        contexts: ContextHistory,
        mask: WetMask,
        validity: SurfaceValidity,
        month_weights: Sequence[float] | Tensor,
    ) -> Float[Tensor, "batch channels height width"]:
        """Weighted monthly interior reconstruction from contemporaneous history."""
        if len(month_weights) == 0:
            raise ValueError("Monthly reconstruction needs at least one weight")
        history = self.history_steps
        mean: Tensor | None = None
        for step, weight in enumerate(month_weights):
            end = history + 1 + step
            initial = self.initialize(
                surface[:, end - history : end],
                atmosphere[:, end - history : end],
                contexts[:, end - 1],
                mask,
                validity[:, end - history : end],
            )
            value = initial[:, -1] * weight
            mean = value if mean is None else mean + value
        assert mean is not None
        return mean
