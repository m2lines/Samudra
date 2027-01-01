# SPDX-FileCopyrightText: 2026 Samudra Authors
#
# SPDX-License-Identifier: Apache-2.0

r"""Q2b of the LSTM experiment: Samudra 2 with autoregression across latents.

Q2's latent arms change three things at once: the rollout, LSTM memory, and a
new encoder and decoder. This script changes only the rollout. It splits the
control's own U-Net (Samudra 2's ConvNeXt U-Net with the residual 2→1 head)
into an encoder E, its downward path to the bottleneck and the middle block,
and a decoder D, its upward path (``UNetBackbone.encode`` and ``decode``).
Samudra 2's call is then ``D(E(x, forcing))``. The latent is everything D
reads, a ``UNetFeatures``: the skip features at each of the four levels and
the bottleneck, ``z = (s_0, s_1, s_2, s_3, m)``.

- ``rolled_markov`` (``carry: false``) re-encodes every call:
  ``z_k = E(x_k, forcing_k)``. It is the control exactly (``test_rolled_unet.py``
  checks this).
- ``rolled`` (``carry: true``) encodes only the true starting states and then
  rolls the latent forward: ``z_0 = E(x_0, forcing_0)``,
  ``z_k = P(z_{k-1}, forcing_k)``. The forecast is never re-encoded from its own
  predictions, as in WeatherMesh-3. Each call still adds the decoded increment
  to the physical state, ``x_{k+1} = x_k + q D(z_k)``, which the loss and the
  forecast read.

The processor P rolls every level, not just the bottleneck: D takes most of its
fine-scale detail from the skips, and skips from the starting states would
freeze the fine scales at day 0. P runs coarse to fine, like D, so each level
sees the coarser levels' new state:

    m'   = m   + B_4(m + F_4)
    s_l' = s_l + B_l(s_l + F_l + U_l(s_{l+1}'))      for l = 3, 2, 1, 0

B_l is the residual branch of a block of the control's own type (ConvNeXt,
BatchNorm, capped GELU) at level l's width and dilation: the block computes
``x + B_l(x)``, and P adds only ``B_l(x)``, its last layer zeroed so P starts
as the identity. F_l is the forcing at level l, from one shared convolution,
pooled. U_l upsamples, and the U-Net's ``SkipMerge`` joins it to level l. P is
new; everything else is the control's.

This script stands alone: it imports only ``samudra``, and repeats what the
other two scripts also need. Comments marked "Each script repeats this" name
what the library lacks. Importing it registers ``rolled_unet``.
"""

import dataclasses
from typing import Any, cast

import torch
import torch.nn.functional as F
import torch.utils.checkpoint
from pydantic import Field
from torch import nn

import samudra as sam
from samudra.config import SamudraConfig
from samudra.constants import Boundary, Prognostic
from samudra.data import OceanData
from samudra.emulator import Emulator, RolloutState
from samudra.models import DownLevel, MiddleStage, NetworkSpec, SkipMerge, UNetFeatures
from samudra.models.modules.blocks import DropPath, ZonallyPeriodicBilinearUpsample
from samudra.targets import Target

# Channels of the shared forcing convolution, before each level's projection.
FORCING_WIDTH = 64


def latent_levels(features: UNetFeatures) -> list[torch.Tensor]:
    """The latent's levels, finest first: the skips, then the bottleneck."""
    return [*features.skips, features.bottleneck]


class Processor(nn.Module):
    """Rolls the whole latent forward one call, coarse to fine, given the forcing."""

    def __init__(self, forcing_in: int, unet: sam.models.UNetBackbone) -> None:
        super().__init__()
        # A level for each skip, then the bottleneck, at the U-Net's own widths
        # and dilations, with blocks and padding of its own kind.
        stages: list[DownLevel | MiddleStage] = [*unet.levels, unet.middle]
        widths = [stage.channels for stage in stages]
        self.padding = unet.padding
        self.checkpoint_all = unet.checkpoint_all
        self.forcing = nn.Conv2d(forcing_in, FORCING_WIDTH, 3)
        self.inject = nn.ModuleList(nn.Conv2d(FORCING_WIDTH, w, 1) for w in widths)
        self.blocks = nn.ModuleList()
        for stage in stages:
            block = unet.create_block(
                in_channels=stage.channels,
                out_channels=stage.channels,
                dilation=stage.dilation,
                n_layers=1,
                pad=unet.padding,
                checkpoint_simple=False,
            )
            if not isinstance(block, sam.models.ConvNeXtBlock):
                raise TypeError(f"Expected ConvNeXt blocks, got {type(block).__name__}")
            self.blocks.append(block.start_as_identity())
        # The U-Net keeps its block builder (create_block) but not its
        # upsampler builder, so P names the control's upsampler itself.
        self.upsample = ZonallyPeriodicBilinearUpsample()
        self.context = nn.ModuleList(
            nn.Conv2d(coarse, fine, 1) for fine, coarse in zip(widths[:-1], widths[1:])
        )
        # Joins a level's input and the coarser level's new state as the U-Net
        # joins a skip: padded to the finer grid, which pooling may have floored.
        self.merge = SkipMerge(DropPath())

    def _forcing(
        self, boundary: Boundary, latent: list[torch.Tensor]
    ) -> list[torch.Tensor]:
        g = F.gelu(self.forcing(self.padding(boundary, 1)))
        return [
            inject(F.adaptive_avg_pool2d(g, (z.shape[-2], z.shape[-1])))
            for inject, z in zip(self.inject, latent)
        ]

    def _branch(self, block: sam.models.ConvNeXtBlock, x: torch.Tensor) -> torch.Tensor:
        # Each script repeats this: there's no per-step checkpointing on main
        # (#1122), so a network that carries a latent checkpoints its own
        # blocks, as the U-Net does under `checkpointing: all`.
        if self.checkpoint_all and torch.is_grad_enabled():
            return torch.utils.checkpoint.checkpoint(
                block.branch, x, use_reentrant=False
            )
        return block.branch(x)

    def forward(self, features: UNetFeatures, boundary: Boundary) -> UNetFeatures:
        latent = latent_levels(features)
        forcing = self._forcing(boundary, latent)
        new: list[torch.Tensor] = [torch.empty(0)] * len(latent)
        for level in reversed(range(len(latent))):
            z = latent[level]
            x = z + forcing[level]
            if level < len(latent) - 1:
                coarse = self.context[level](self.upsample(new[level + 1]))
                x = self.merge(coarse, x)
            block = cast(sam.models.ConvNeXtBlock, self.blocks[level])
            new[level] = z + self._branch(block, x)
        return UNetFeatures(skips=tuple(new[:-1]), bottleneck=new[-1])


class RolledUNet(nn.Module):
    """The control's network split into E and D, with P to roll the latent.

    Called with ``memory=None``, it encodes the call's inputs; with a latent,
    it rolls that one forward instead and ignores the history. It returns the
    decoded output and the latent. ``samudra`` keeps its own weights.
    """

    def __init__(self, samudra: sam.models.Samudra, processor: Processor) -> None:
        super().__init__()
        self.samudra = samudra
        self.processor = processor

    def encode(
        self, prognostic: Prognostic, boundary: Boundary, ctx: sam.StepContext
    ) -> UNetFeatures:
        """E: the downward path, then the middle block, so D reads the result."""
        net, unet = self.samudra, self.samudra.unet
        fts = net.embed(prognostic, boundary, ctx)
        features = unet.encode(fts)
        middle = unet.middle.block(features.bottleneck)
        return dataclasses.replace(features, bottleneck=middle)

    def decode(self, latent: UNetFeatures) -> torch.Tensor:
        """D: the upward path and the output convolution."""
        fts = self.samudra.unet.decode(latent)
        return self.samudra.head(fts)

    def forward(
        self,
        prognostic: Prognostic,
        boundary: Boundary,
        ctx: sam.StepContext,
        memory: UNetFeatures | None = None,
    ) -> tuple[torch.Tensor, UNetFeatures]:
        if memory is None:
            latent = self.encode(prognostic, boundary, ctx)
        else:
            latent = self.processor(memory, boundary)
        return self.decode(latent), latent


# Each script repeats this: the library has no emulator whose network carries
# memory, so each model that carries some defines one. Its network is called
# as `network(prognostic, boundary, ctx, memory)` and returns `(output,
# memory)`; with `carry: false` every call starts fresh.
class RolledEmulator(Emulator):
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


@sam.register_model("rolled_unet")
class RolledUNetConfig(SamudraConfig):
    """The control's U-Net split into encoder and decoder, with a processor,
    sized from its U-Net, that rolls the latent forward.
    """

    carry: bool = Field(
        default=True, description="Whether the latent carries from call to call."
    )

    def build_network(self, spec: NetworkSpec) -> RolledUNet:
        samudra = super().build_network(spec)
        assert isinstance(samudra, sam.models.Samudra)
        return RolledUNet(samudra, Processor(spec.forcing_channels, samudra.unet))

    def build_emulator(
        self, network: nn.Module, *, data: OceanData, target: Target
    ) -> RolledEmulator:
        # Library gap: Emulator.for_data can't pass a subclass's own settings
        # (carry) until #1185, so this repeats what it reads from the data.
        target.check_land(data)
        return RolledEmulator(
            network,
            carry=self.carry,
            out_channels=data.out_channels,
            input_steps=data.input_steps,
            output_steps=data.output_steps,
            target=target,
            precision=self.precision,
        )
