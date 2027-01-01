# SPDX-FileCopyrightText: 2026 Samudra Authors
#
# SPDX-License-Identifier: Apache-2.0

"""A pure JEPA ocean emulator, written as a Samudra plugin.

A pure JEPA (joint-embedding predictive architecture) never rolls out in
physical space. An encoder maps each ocean state to a latent map; a predictor
advances the latent one five-day step at a time; the only dynamics loss
compares the predicted latent with what an EMA *teacher* encoder makes of the
true future state. Physical fields come from a readout decoder, trained on the
teacher's latents of true states with the gradient stopped, so the readout
never shapes the representation. See README.md for the equations.

The module registers two types, which a config picks by name:

* ``model: {type: pure_jepa}``: ``PureJEPA``, an emulator whose rollout state
  carries the latents as memory, so ``samudra eval``, rollout validation and
  ``Emulator.forecast`` decode a latent free run without knowing it is one;
* ``objective: {type: pure_jepa}``: ``PureJEPAObjective``, the latent loss,
  the detached readout and VICReg, and the teacher's EMA update.

List the module under ``plugins:`` and put this directory on ``PYTHONPATH``
(see README.md). Comments marked ``Library gap:`` are what the library made
this module do by hand.
"""

import copy
import math
from typing import Any, ClassVar

import torch
import torch.nn.functional as F
import torch.utils.checkpoint
from pydantic import Field
from torch import Tensor, nn

import samudra as sam
from samudra import ModelBatch
from samudra.config import (
    BaseModelConfig,
    BlockConfig,
    GlobePaddingConfig,
    ObjectiveConfig,
    PaddingSlot,
    UNetBackboneConfig,
)
from samudra.curriculum import TrainStage
from samudra.models import NetworkSpec
from samudra.models.modules.blocks import CoreBlockBuilder
from samudra.objective import TrainBatchOutput, TrainBatchProgress, Window
from samudra.targets import States, Target
from samudra.utils.loss import LossFnWithContext

SECONDS_PER_DAY = 86_400
DAYS_PER_YEAR = 365.25

Latents = tuple[Tensor, ...]  # one latent map per input step, oldest first


def channel_norm(z: Tensor) -> Tensor:
    """Per-pixel layer norm over channels, without affine weights.

    Every latent (encoder, teacher and predicted) lies on the same fixed-norm
    shell, so the latent's scale can't shrink to make the dynamics loss small.
    """
    return F.layer_norm(z.movedim(1, -1), z.shape[1:2]).movedim(-1, 1)


def blocks(
    create_block: CoreBlockBuilder,
    width: int,
    dilations: list[int],
    pad: sam.models.Padding,
) -> list[nn.Module]:
    return [
        create_block(
            in_channels=width,
            out_channels=width,
            dilation=d,
            n_layers=1,
            pad=pad,
            checkpoint_simple=False,
        )
        for d in dilations
    ]


class JEPANetwork(nn.Module):
    """Encoder, EMA teacher, latent predictor and readout decoder.

    The encoder and decoder are 1x1 projections around Samudra's ConvNeXt
    blocks; the predictor is Samudra's U-Net with its middle block replaced by
    a stack of dilated blocks, which see far at the coarsest grid.
    """

    def __init__(
        self,
        *,
        fields: int,
        forcing: int,
        input_steps: int,
        latent_channels: int,
        encoder_width: int,
        encoder_blocks: int,
        predictor: UNetBackboneConfig,
        middle_dilations: list[int],
        latent_step_scale: float,
        decoder_width: int,
        decoder_blocks: int,
        pad: sam.models.Padding,
    ) -> None:
        super().__init__()
        create_block = predictor.core_block.build()
        self.latent_step_scale = latent_step_scale
        self.encoder = nn.Sequential(
            nn.Conv2d(fields, encoder_width, 1),
            *blocks(
                create_block, encoder_width, [2**i for i in range(encoder_blocks)], pad
            ),
            nn.Conv2d(encoder_width, latent_channels, 1),
        )
        # Library gap: the trainer's EMA (utils/ema.py) keeps averaged weights
        # as a dict it swaps into the model for evaluation; nothing can run it
        # as a module, and the objective can't see it. A teacher is a runnable
        # EMA of one submodule, so the network keeps its own copy.
        self.teacher = copy.deepcopy(self.encoder).requires_grad_(False)
        # The predictor sees the input latents, the forcing at the input times,
        # geography (sin and cos of lat and lon) and the calendar of the step.
        context = input_steps * (latent_channels + forcing) + 4 + 2
        self.predictor = predictor.build(context, pad=pad, checkpointing=None)
        middle = self.predictor.middle
        self.predictor.middle.block = nn.Sequential(
            *blocks(create_block, middle.channels, middle_dilations, pad)
        )
        # Zero-initialized, so the first prediction is persistence in latent space.
        self.head = nn.Conv2d(self.predictor.out_channels, latent_channels, 1)
        for p in self.head.parameters():
            nn.init.zeros_(p)
        self.decoder = nn.Sequential(
            nn.Conv2d(latent_channels, decoder_width, 1),
            *blocks(
                create_block,
                decoder_width,
                [2 ** (i % 3) for i in range(decoder_blocks)],
                pad,
            ),
            nn.Conv2d(decoder_width, fields, 1),
        )

    def encode(self, states: Tensor) -> Tensor:
        """Latents of normalized states, (batch, fields, lat, lon), online encoder."""
        return channel_norm(self.encoder(states).float())

    @torch.no_grad()
    def encode_target(self, states: Tensor) -> Tensor:
        """The teacher's latents of ``states``: dynamics targets, never trained."""
        return channel_norm(self.teacher(states).float())

    def latent_step(
        self, latents: Latents, forcing: Tensor, time: Tensor, ctx: sam.StepContext
    ) -> Tensor:
        """The latent at the next time, from the input latents, the forcing at
        the input times and the next time, ``(batch, 1)`` seconds since 1970.
        """
        z = latents[-1]
        b, _, h, w = z.shape
        lat, lon = ctx.geometry.lat, ctx.geometry.lon
        if lat is None or lon is None:
            raise ValueError("pure_jepa's predictor needs the grid's cell centers")
        # Each cell's own center, so a curved grid's positions are right too.
        lat, lon = torch.deg2rad(lat.float()), torch.deg2rad(lon.float())
        geography = torch.stack((lat.sin(), lat.cos(), lon.sin(), lon.cos()), 1)
        day = (time[:, 0].double() / SECONDS_PER_DAY) % DAYS_PER_YEAR
        angle = (2 * math.pi * day / DAYS_PER_YEAR).float()
        calendar = torch.stack((angle.sin(), angle.cos()), 1)[:, :, None, None]
        context = torch.cat(
            (
                *latents,
                forcing,
                geography.expand(b, -1, -1, -1),
                calendar.expand(-1, -1, h, w),
            ),
            1,
        )
        update = self.head(self.predictor(context)).float()
        return channel_norm(z + self.latent_step_scale * update)

    def decode(self, z: Tensor) -> Tensor:
        """Normalized fields from latents: the readout."""
        return self.decoder(z).float()

    @torch.no_grad()
    def update_teacher(self, decay: float) -> None:
        """Teacher <- decay * teacher + (1 - decay) * encoder."""
        for t, s in zip(self.teacher.parameters(), self.encoder.parameters()):
            t.lerp_(s, 1 - decay)


class PureJEPA(sam.Emulator):
    """An emulator whose rollout lives in the latent.

    ``start`` encodes the input history into latents, which ride in the
    rollout state's memory; each ``predict`` advances them one step and
    decodes the new latent into fields. The decoded fields enter the history
    (``step`` does that for every emulator) but never feed back: the next step
    reads only the memory.
    """

    inputs: ClassVar[tuple[str, ...]] = ("time",)
    network: JEPANetwork

    def encode_history(self, history: Tensor) -> Latents:
        """One online latent per input state of a stacked history."""
        return tuple(self.network.encode(x) for x in history.chunk(self.input_steps, 1))

    def start(
        self, history: Tensor | None, ctx: sam.StepContext, **inputs: Any
    ) -> sam.RolloutState:
        if history is None or inputs:
            raise TypeError("pure_jepa starts from a history alone")
        return sam.RolloutState(history, self.encode_history(history))

    def predict(
        self,
        state: sam.RolloutState,
        forcing: Tensor,
        ctx: sam.StepContext,
        **inputs: Any,
    ) -> tuple[Tensor, Latents]:
        z = self.network.latent_step(state.memory, forcing, inputs["time"], ctx)
        return self.network.decode(z), (*state.memory[1:], z)


@sam.register_model("pure_jepa")
class PureJEPAConfig(BaseModelConfig):
    """A pure JEPA: encoder, EMA teacher, U-Net latent predictor, readout.

    The defaults are #1047's PJ1 network at 1 degree, built from Samudra's
    U-Net and ConvNeXt blocks rather than its own.
    """

    latent_channels: int = 48
    encoder_width: int = 96
    encoder_blocks: int = 1
    predictor: UNetBackboneConfig = Field(
        default=UNetBackboneConfig(
            ch_width=[96, 192],
            dilation=[1, 2],
            n_layers=[1, 1],
            core_block=BlockConfig(norm="instance", upscale_factor=2),
        ),
        description="The U-Net predictor: two levels, at 1 and 2 degrees, around "
        "a middle at 4. Its core_block also builds the encoder and decoder blocks.",
    )
    middle_dilations: list[int] = Field(
        default=[1, 2, 4, 8, 4, 2],
        description="Dilations of the blocks that replace the U-Net's middle block.",
    )
    latent_step_scale: float = Field(
        default=0.25, description="z' = norm(z + scale * head(predictor(...)))."
    )
    decoder_width: int = 192
    decoder_blocks: int = 4
    pad: PaddingSlot = Field(
        default=GlobePaddingConfig(), description="Every convolution's padding."
    )

    def build_network(self, spec: NetworkSpec) -> JEPANetwork:
        if spec.output_steps != 1:
            raise ValueError(
                "pure_jepa predicts one step per call: data.output_steps: 1"
            )
        return JEPANetwork(
            fields=spec.out_channels,
            forcing=spec.forcing_channels // spec.input_steps,
            input_steps=spec.input_steps,
            latent_channels=self.latent_channels,
            encoder_width=self.encoder_width,
            encoder_blocks=self.encoder_blocks,
            predictor=self.predictor,
            middle_dilations=self.middle_dilations,
            latent_step_scale=self.latent_step_scale,
            decoder_width=self.decoder_width,
            decoder_blocks=self.decoder_blocks,
            pad=self.pad.build(spec),
        )

    def build_emulator(
        self, network: nn.Module, *, data: sam.OceanData, target: Target
    ) -> PureJEPA:
        if not isinstance(target, States):
            raise ValueError("pure_jepa's readout decodes states: use target: states")
        emulator = PureJEPA.for_data(
            network, data, target=target, precision=self.precision
        )
        # Library gap: for_data is typed to return an Emulator until #1185.
        assert isinstance(emulator, PureJEPA)
        return emulator


def wet_mean(x: Tensor, ctx: sam.StepContext) -> Tensor:
    """Area-weighted mean over the surface's wet cells and over channels, per
    leading index: latent channels have no depth, so each is on level 0.
    """
    return ctx.geometry.mean(x, levels=[0] * x.shape[1]).mean(-1)


def vicreg(z: Tensor, wet: Tensor, gamma: float) -> tuple[Tensor, Tensor, Tensor]:
    """VICReg (Bardes et al. 2022) over latents of true states at different times.

    Per ocean pixel and channel, the std across samples must reach ``gamma``;
    the channel covariance of the anomalies is pushed toward diagonal.
    Returns the variance loss, the covariance loss and the mean std.
    """
    anomaly = (z - z.mean(0, keepdim=True))[:, :, wet]  # (n, channels, pixels)
    std = (anomaly.square().mean(0) + 1e-4).sqrt()
    features = anomaly.movedim(1, -1).reshape(-1, z.shape[1])[::7]
    cov = features.T @ features / max(len(features) - 1, 1)
    off_diagonal = cov - torch.diag_embed(cov.diagonal())
    return (
        F.relu(gamma - std).mean(),
        off_diagonal.square().sum() / z.shape[1],
        std.mean(),
    )


class PureJEPAObjective:
    """The pure-JEPA loss over a free latent rollout, with backprop through it.

    loss = latent * L_latent + readout * L_readout
           + vicreg_variance * L_var + vicreg_covariance * L_cov

    ``L_latent`` is the area-weighted MSE between predicted and teacher
    latents, divided by the teacher's mean squared one-step change, so a
    latent that barely moves gains nothing. ``L_readout`` is ``readout_loss``
    (the config's ``loss``) of the decoder on detached teacher latents of true
    states. VICReg acts on the online encoder's latents of true states. After
    each optimizer step the teacher moves toward the encoder.
    """

    #: Each term of the loss, unweighted, and the latent's mean std.
    metric_names: ClassVar[tuple[str, ...]] = (
        "latent",
        "readout",
        "vicreg_variance",
        "vicreg_covariance",
        "latent_std",
    )
    reports_loss_per_channel: ClassVar[bool] = True

    def __init__(
        self,
        readout_loss: LossFnWithContext,
        *,
        latent: float,
        readout: float,
        vicreg_variance: float,
        vicreg_covariance: float,
        vicreg_std_target: float,
        sample_every: int,
        teacher_decay: float,
        checkpoint_steps: bool,
    ) -> None:
        self.readout_loss = readout_loss
        self.weights = dict(
            latent=latent,
            readout=readout,
            vicreg_variance=vicreg_variance,
            vicreg_covariance=vicreg_covariance,
        )
        self.vicreg_std_target = vicreg_std_target
        self.sample_every = sample_every
        self.teacher_decay = teacher_decay
        self.checkpoint_steps = checkpoint_steps

    def window(self, stage: TrainStage) -> Window:
        return Window(steps=stage.length)

    def loss(self, emulator: PureJEPA, batch: ModelBatch) -> TrainBatchOutput:
        with emulator.autocast():
            return self._loss(emulator, batch)

    def _loss(self, emulator: PureJEPA, batch: ModelBatch) -> TrainBatchOutput:
        net = emulator.network
        ctx = batch.ctx
        first = batch[0]
        if ctx.geometry.wet.shape[0] != 1:
            raise ValueError("pure_jepa's VICReg compares pixels of one whole grid")
        wet = ctx.geometry.wet[0, 0]  # The surface's: latents have no depth.

        # Library gap: an objective can only run the emulator's step, which
        # decodes to fields every step; a latent rollout reaches past it to the
        # network's latent step, which predict shares with the free run.
        labels = [step.label for step in batch.steps]
        targets = [net.encode_target(label) for label in labels]
        newest = first.prognostic.chunk(emulator.input_steps, 1)[-1]
        with torch.no_grad():
            previous = [net.encode_target(newest), *targets[:-1]]
            unit = torch.stack(
                [wet_mean((t - p).square(), ctx) for t, p in zip(targets, previous)]
            ).mean()

        latents = emulator.encode_history(first.prognostic)
        latent_loss = torch.zeros((), device=wet.device)
        for step, target in zip(batch.steps, targets):
            args = (latents, step.forcing, step.inputs["time"], ctx)
            if self.checkpoint_steps and torch.is_grad_enabled():
                z = torch.utils.checkpoint.checkpoint(
                    net.latent_step, *args, use_reentrant=False
                )
            else:
                z = net.latent_step(*args)
            latent_loss = latent_loss + wet_mean((z - target).square(), ctx).mean()
            latents = (*latents[1:], z)
        latent_loss = latent_loss / (len(targets) * unit.clamp_min(1e-8))

        # The readout sees teacher latents of true states, made without a
        # gradient, so its loss trains the decoder alone.
        every = self.sample_every
        readout = self.readout_loss(
            net.decode(torch.cat(targets[::every])), torch.cat(labels[::every]), ctx
        )
        states = torch.cat([newest, *labels[every - 1 :: every]])
        variance, covariance, std = vicreg(
            net.encode(states), wet, self.vicreg_std_target
        )

        parts = dict(
            latent=latent_loss,
            readout=readout.mean(),
            vicreg_variance=variance,
            vicreg_covariance=covariance,
        )
        total = sum(
            (w * parts[k] for k, w in self.weights.items() if w),
            torch.zeros((), device=wet.device),
        )
        metrics = {k: v.detach() for k, v in parts.items()}
        metrics["latent_std"] = std.detach()
        return TrainBatchOutput(
            total, loss_per_channel=readout.detach(), metrics=metrics
        )

    def after_batch(
        self,
        emulator: PureJEPA,
        batch: ModelBatch,
        output: TrainBatchOutput,
        progress: TrainBatchProgress,
    ) -> None:
        # The teacher moves once per optimizer step, not per micro-batch.
        if progress.optimizer_stepped:
            emulator.network.update_teacher(self.teacher_decay)


@sam.register_objective("pure_jepa")
class PureJEPAObjectiveConfig(ObjectiveConfig):
    """The pure-JEPA objective. The config's ``loss`` is the readout's."""

    latent: float = Field(default=1.0, description="Weight of the latent loss.")
    readout: float = Field(default=1.0, description="Weight of the readout loss.")
    vicreg_variance: float = 1.0
    vicreg_covariance: float = 0.1
    vicreg_std_target: float = Field(
        default=0.3,
        description="The std across samples each latent channel must reach at "
        "each ocean pixel.",
    )
    sample_every: int = Field(
        default=6,
        ge=1,
        description="Stride over a window's states for the readout and VICReg samples.",
    )
    teacher_decay: float = Field(default=0.995, ge=0, le=1)
    checkpoint_steps: bool = Field(
        default=True, description="Recompute each rollout step in the backward pass."
    )

    # Library gap: ObjectiveConfig.build is typed to return an objective over
    # any Emulator, so one over its own emulator needs the ignore until #1185.
    def build(  # type: ignore[override]
        self, loss: LossFnWithContext, data: sam.OceanData
    ) -> PureJEPAObjective:
        return PureJEPAObjective(
            loss,
            latent=self.latent,
            readout=self.readout,
            vicreg_variance=self.vicreg_variance,
            vicreg_covariance=self.vicreg_covariance,
            vicreg_std_target=self.vicreg_std_target,
            sample_every=self.sample_every,
            teacher_decay=self.teacher_decay,
            checkpoint_steps=self.checkpoint_steps,
        )
