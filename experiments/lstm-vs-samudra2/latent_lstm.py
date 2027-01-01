# SPDX-FileCopyrightText: 2026 Samudra Authors
#
# SPDX-License-Identifier: Apache-2.0

r"""Q2 of the LSTM experiment: autoregression across latents, with an LSTM.

WeatherMesh-3 (Du et al. 2025) encodes the atmosphere once into a coarse
latent, steps that latent forward with a processor, and decodes it only for
output: the forecast is never re-encoded from its own predictions. Here the
latent is an LSTM's cell and hidden state on a 1/4-resolution grid (4° at 1°),
so its gates give every channel a learned memory timescale:

    c_0 = E(x_{t-1}, x_t),  h_0 = tanh(c_0)
    f, i, o, g = P(h_t, F(forcing_t))
    c_{t+1} = f c_t + i g,  h_{t+1} = o tanh(c_{t+1})
    x_{t+1} = x_t + q D(h_{t+1}, F(forcing_t))     (the control's residual head)

E encodes the two starting states, F the forcing (to the latent grid, with
finer features for the decoder, since forcing is known at every step), P is a
stack of dilated ConvNeXt blocks on the latent grid that ends in the LSTM's
gates, and D decodes to the full grid.

Three arms share one network, ``LatentLSTM`` (``type: latent_lstm``), and
differ in whether its latent carries from call to call (``carry``), and in the
anchored arm's guards:

- ``latent``: the latent rolls forward; the encoder sees only the two true
  starting states, as Samudra 2 does. Its memory is ``(c, h)``.
- ``markov``: ``carry: false``, so the latent is re-encoded from the newest two
  states at every call and the network is Markovian, like the control.
- ``anchored``: ``latent``, kept near the states training saw. Its forget gate
  is capped (``forget_max``), so every channel's memory settles within the
  longest training rollout, and training adds a consistency loss that pulls the
  rolled latent toward the encoding of the true state (``objective: {type:
  consistent_rollout, weight: 0.1}``).

This script stands alone: it imports only ``samudra``, and repeats what the
other two scripts also need. Comments marked "Each script repeats this" name
what the library lacks. Importing it registers the ``latent_lstm`` model and
the ``consistent_rollout`` objective.
"""

from typing import Any, ClassVar, cast

import torch
import torch.nn.functional as F
import torch.utils.checkpoint
from pydantic import Field
from torch import nn

import samudra as sam
from samudra import ModelBatch
from samudra.config import BaseModelConfig, RolloutObjectiveConfig
from samudra.constants import Boundary, Prognostic
from samudra.data import OceanData
from samudra.emulator import Emulator, RolloutState
from samudra.models import NetworkSpec
from samudra.models.modules.blocks import ZonallyPeriodicBilinearUpsample
from samudra.objective import Objective, Rollout, TrainBatchOutput
from samudra.targets import Target

# The forget gate's starting bias: sigmoid(1) ≈ 0.73, the usual LSTM start.
FORGET_BIAS = 1.0

# Periodic in longitude, zeros in latitude, as the control pads.
PAD = sam.models.GlobePadding("circular")


class Block(nn.Module):
    """A ConvNeXt block on the globe: a dilated 7x7 depthwise convolution,
    LayerNorm over channels, and an inverted-bottleneck MLP, added to its input.

    LayerNorm, not the control's BatchNorm: a recurrent latent's statistics
    shift along a rollout, and BatchNorm's running averages would freeze one
    point of it into evaluation. ``sam.models.ConvNeXtBlock`` can't stand in:
    its convolutions are full k×k ones, not depthwise, whatever its norm.
    """

    def __init__(self, channels: int, dilation: int = 1) -> None:
        super().__init__()
        self.dilation = dilation
        self.depthwise = nn.Conv2d(
            channels, channels, 7, dilation=dilation, groups=channels
        )
        self.norm = nn.LayerNorm(channels)
        self.up = nn.Linear(channels, 4 * channels)
        self.down = nn.Linear(4 * channels, channels)
        self.scale = nn.Parameter(torch.full((channels,), 1e-2))

    def _update(self, x: torch.Tensor) -> torch.Tensor:
        y = self.depthwise(PAD(x, 3 * self.dilation)).permute(0, 2, 3, 1)
        y = self.down(F.gelu(self.up(self.norm(y))))
        return (self.scale * y).permute(0, 3, 1, 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Each script repeats this: there's no per-step checkpointing on main
        # (#1122), so a network that carries a latent checkpoints its own
        # blocks, keeping each block's input but not its activations.
        if torch.is_grad_enabled():
            return x + torch.utils.checkpoint.checkpoint(
                self._update, x, use_reentrant=False
            )
        return x + self._update(x)


def _level(channels: int, blocks: int) -> nn.Sequential:
    return nn.Sequential(*(Block(channels) for _ in range(blocks)))


class Encoder(nn.Module):
    """Full-resolution input to the 1/4-resolution grid, keeping each level's features."""

    def __init__(
        self, in_channels: int, widths: tuple[int, ...], blocks: tuple[int, ...]
    ):
        super().__init__()
        self.stem = nn.Conv2d(in_channels, widths[0], 3)
        self.levels = nn.ModuleList(_level(w, b) for w, b in zip(widths, blocks))
        self.widen = nn.ModuleList(
            nn.Conv2d(a, b, 1) for a, b in zip(widths[:-1], widths[1:])
        )

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        x = self.levels[0](self.stem(PAD(x, 1)))
        features = [x]
        for widen, level in zip(self.widen, self.levels[1:]):
            x = level(widen(F.avg_pool2d(x, 2)))
            features.append(x)
        return features


class Decoder(nn.Module):
    """The latent back to the full grid, with the forcing's features at each level."""

    def __init__(
        self,
        widths: tuple[int, ...],
        forcing: tuple[int, ...],
        blocks: tuple[int, ...],
        out_channels: int,
    ):
        super().__init__()
        self.levels = nn.ModuleList(_level(w, b) for w, b in zip(widths, blocks))
        self.narrow = nn.ModuleList(
            nn.Conv2d(b, a, 1) for a, b in zip(widths[:-1], widths[1:])
        )
        self.inject = nn.ModuleList(nn.Conv2d(f, w, 1) for f, w in zip(forcing, widths))
        self.upsample = ZonallyPeriodicBilinearUpsample()
        self.head = nn.Conv2d(widths[0], out_channels, 3)

    def forward(self, h: torch.Tensor, forcing: list[torch.Tensor]) -> torch.Tensor:
        x = self.levels[-1](h + self.inject[-1](forcing[-1]))
        for i in reversed(range(len(self.narrow))):
            # Cropped to the finer level's grid, which pooling may have floored.
            height, width = forcing[i].shape[-2:]
            x = self.narrow[i](self.upsample(x)[..., :height, :width])
            x = self.levels[i](x + self.inject[i](forcing[i]))
        return self.head(PAD(x, 1))


class Processor(nn.Module):
    """One LSTM step on the latent grid, its gates from dilated ConvNeXt blocks."""

    def __init__(
        self,
        channels: int,
        forcing: int,
        dilations: tuple[int, ...],
        forget_max: float | None = None,
    ):
        super().__init__()
        self.forget_max = forget_max
        self.mix = nn.Conv2d(channels + forcing, channels, 1)
        self.blocks = nn.Sequential(*(Block(channels, d) for d in dilations))
        self.gates = nn.Conv2d(channels, 4 * channels, 1)
        assert self.gates.bias is not None
        with torch.no_grad():
            self.gates.bias[:channels].fill_(FORGET_BIAS)

    def forward(
        self, c: torch.Tensor, h: torch.Tensor, forcing: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        x = self.blocks(self.mix(torch.cat((h, forcing), dim=1)))
        f, i, o, g = self.gates(x).chunk(4, dim=1)
        f, i = torch.sigmoid(f), torch.sigmoid(i)
        if self.forget_max is not None:
            f = self.forget_max * f
        c = f * c + i * torch.tanh(g)
        h = torch.sigmoid(o) * torch.tanh(c)
        return c, h


class LatentLSTM(nn.Module):
    """The encoder E, forcing encoder F, processor P and decoder D, as one call.

    Called with ``memory=None``, it encodes the history to start the latent;
    with a latent ``(c, h)``, it steps that one and ignores the history. It
    returns the decoded increment and the new latent.
    """

    def __init__(
        self, encoder: Encoder, forcing: Encoder, processor: Processor, decoder: Decoder
    ) -> None:
        super().__init__()
        self.encoder = encoder
        self.forcing = forcing
        self.processor = processor
        self.decoder = decoder

    def encode(self, history: Prognostic) -> tuple[torch.Tensor, torch.Tensor]:
        c = self.encoder(history)[-1]
        return c, torch.tanh(c)

    def forward(
        self,
        prognostic: Prognostic,
        boundary: Boundary,
        ctx: sam.StepContext,
        memory: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        c, h = self.encode(prognostic) if memory is None else memory
        features = self.forcing(boundary)
        c, h = self.processor(c, h, features[-1])
        return self.decoder(h, features), (c, h)


# Each script repeats this: the library has no emulator whose network carries
# memory, so each model that carries some defines one. Its network is called
# as `network(prognostic, boundary, ctx, memory)` and returns `(output,
# memory)`; with `carry: false` every call starts fresh.
class LatentEmulator(Emulator):
    """An emulator whose network's latent carries from call to call, if ``carry``."""

    def __init__(self, network: nn.Module, *, carry: bool, **kwargs: Any):
        super().__init__(network, **kwargs)
        self.carry = carry

    def predict(
        self,
        state: RolloutState,
        forcing: Boundary,
        ctx: sam.StepContext,
        **inputs: Any,
    ) -> tuple[torch.Tensor, Any]:
        if inputs:
            raise TypeError(f"This emulator takes no step inputs, got {sorted(inputs)}")
        memory = state.memory if self.carry else None
        output, memory = self.network(state.history, forcing, ctx, memory)
        return output, (memory if self.carry else None)


class ConsistentRollout(Rollout):
    """The rollout, plus a pull of the rolled latent toward the encoding of
    the true state.

    After each call the cell state ``c`` is compared with ``E`` of the true
    newest two states, which gets no gradient (as in BYOL and JEPA), so the
    encoder can't meet the latent halfway by collapsing. The error is divided
    by the target's power, so ``weight`` doesn't depend on the latent's scale;
    each call's term is added, as the rollout adds each call's loss.
    """

    #: The consistency term, summed over the rollout's calls like the loss.
    metric_names: ClassVar[tuple[str, ...]] = ("consistency",)

    def __init__(self, configured: Rollout, weight: float) -> None:
        super().__init__(
            configured.loss_fn,
            detach_every=configured.detach_every,
            delayed_loss_estimate=configured.delayed_loss_estimate,
        )
        self.weight = weight

    def loss(self, emulator: Emulator, batch: ModelBatch) -> TrainBatchOutput:
        if not (isinstance(emulator, LatentEmulator) and emulator.carry):
            raise ValueError("consistent_rollout needs a latent_lstm that carries")
        network = cast(LatentLSTM, emulator.network)
        # The recipe (docs/concepts/rollout-recipe.md), copied to add a term
        # over the whole rollout, as the recipe intends.
        loss_per_channel = torch.zeros(())
        consistency = torch.zeros(())
        state = emulator.start(batch[0].prognostic, batch.ctx, **batch.start_inputs)
        truth = batch[0].prognostic
        for index, step in enumerate(batch.steps):
            if index > 0 and self.detach_every > 0 and index % self.detach_every == 0:
                state = state.detach()
            pred, next_state = emulator.step(
                state, step.forcing, batch.ctx, **step.inputs
            )
            loss_per_channel = loss_per_channel + self.loss_fn(
                *emulator.loss_coordinates(state, pred, step.label, batch.ctx)
            )
            # The true history advances as the emulator's does.
            truth = emulator.advance_history(truth, step.label)
            with torch.no_grad():
                target, _ = network.encode(truth)
            c = next_state.memory[0]
            error = (c - target).float().pow(2).mean() / target.float().pow(2).mean()
            consistency = consistency.to(error.device) + error
            state = next_state
        total = torch.mean(loss_per_channel) + self.weight * consistency
        return TrainBatchOutput(
            total,
            loss_per_channel=loss_per_channel,
            metrics={"consistency": consistency.detach()},
        )


@sam.register_model("latent_lstm")
class LatentLSTMConfig(BaseModelConfig):
    """``LatentLSTM``'s widths and depths. The defaults are the experiment's,
    about 84M parameters in all, like the control's U-Net; tests set tiny ones.
    """

    carry: bool = Field(
        default=True, description="Whether the latent carries from call to call."
    )
    widths: tuple[int, ...] = Field(
        default=(192, 384, 768),
        description=(
            "Widths of the encoder's and decoder's levels (full, 1/2, 1/4 "
            "resolution); the last is the latent's."
        ),
    )
    forcing_widths: tuple[int, ...] = (64, 128, 256)
    dilations: tuple[int, ...] = Field(
        default=(1, 2, 4, 8) * 3,
        description=(
            "The processor's blocks and their dilations on the 45 x 90 latent "
            "grid: with 7x7 kernels, one cycle spans the whole latitude range."
        ),
    )
    level_blocks: tuple[int, ...] = Field(
        default=(1, 1, 2), description="Blocks at each level, coarsest last."
    )
    forget_max: float | None = Field(
        default=None,
        gt=0,
        le=1,
        description=(
            "A cap on the forget gate. The anchored arm's, 1 - 1/64, makes every "
            "channel forget at least 1/64 of its state a call, so its memory "
            "settles within the longest training rollout (64 calls)."
        ),
    )

    def build_network(self, spec: NetworkSpec) -> LatentLSTM:
        return LatentLSTM(
            encoder=Encoder(spec.history_channels, self.widths, self.level_blocks),
            forcing=Encoder(spec.forcing_channels, self.forcing_widths, (1, 1, 1)),
            processor=Processor(
                self.widths[-1],
                self.forcing_widths[-1],
                self.dilations,
                self.forget_max,
            ),
            decoder=Decoder(
                self.widths, self.forcing_widths, self.level_blocks, spec.out_channels
            ),
        )

    def build_emulator(
        self, network: nn.Module, *, data: OceanData, target: Target
    ) -> LatentEmulator:
        # Library gap: Emulator.for_data can't pass a subclass's own settings
        # (carry) until #1185, so this repeats what it reads from the data.
        target.check_land(data)
        return LatentEmulator(
            network,
            carry=self.carry,
            out_channels=data.out_channels,
            input_steps=data.input_steps,
            output_steps=data.output_steps,
            target=target,
            precision=self.precision,
        )


@sam.register_objective("consistent_rollout")
class ConsistentRolloutConfig(RolloutObjectiveConfig):
    """The rollout, plus a pull of the rolled latent toward the encoding of
    the true state (``ConsistentRollout``).
    """

    weight: float = Field(
        default=0.1,
        ge=0,
        description=(
            "The consistency loss's weight, on a scale-free error: small, so the "
            "latent can still hold more than the encoder extracts from two states."
        ),
    )

    def build(self, loss: Any, data: Any) -> Objective:
        rollout = super().build(loss, data)
        assert isinstance(rollout, Rollout)
        return ConsistentRollout(rollout, self.weight)
