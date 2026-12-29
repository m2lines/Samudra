# SPDX-FileCopyrightText: 2026 Samudra Authors
#
# SPDX-License-Identifier: Apache-2.0

r"""Samudra 2 with autoregression across latents: one change from the control.

Q2's latent arms changed three things at once: the rollout, LSTM memory, and a
new encoder and decoder. This script changes only the rollout. It splits the
control's own U-Net (Samudra 2's ConvNeXt U-Net with the residual 2→1 head)
into an encoder E, its downward path to the bottleneck and the middle block,
and a decoder D, its upward path (``UNetBackbone.encode`` and ``decode``).
Samudra 2's call is then ``D(E(x, forcing))``. The latent is everything D
reads, a ``UNetFeatures``: the skip features at each of the four levels and
the bottleneck, ``z = (s_0, s_1, s_2, s_3, m)``.

- ``markov`` (``carry: false``) re-encodes every call: ``z_k = E(x_k, forcing_k)``. It is the
  control exactly (``test_samudra_latent.py`` checks this). It isn't trained,
  but it can run ``rolled``'s weights without the roll.
- ``rolled`` (``type: rolled_unet``) encodes only the true starting states and then rolls the latent
  forward: ``z_0 = E(x_0, forcing_0)``, ``z_k = P(z_{k-1}, forcing_k)``. The
  forecast is never re-encoded from its own predictions, as in WeatherMesh-3.
  Each call still adds the decoded increment to the physical state,
  ``x_{k+1} = x_k + q D(z_k)``, which the loss and the forecast read.

The processor P rolls every level, not just the bottleneck: D takes most of its
fine-scale detail from the skips, and skips from the starting states would
freeze the fine scales at day 0. P runs coarse to fine, like D, so each level
sees the coarser levels' new state:

    m'   = m   + B_4(m + F_4)
    s_l' = s_l + B_l(s_l + F_l + U_l(s_{l+1}'))      for l = 3, 2, 1, 0

B_l is the residual branch of a block of the control's own type (ConvNeXt,
BatchNorm, capped GELU) at level l's width and dilation: the block computes
``x + B_l(x)``, and P adds only ``B_l(x)``, its last layer zeroed so P starts
as the identity. F_l is the forcing at level l, from one shared convolution, pooled.
U_l upsamples as the U-Net does. P is new; everything else is the control's.
The network, ``RolledUNet``, holds the control's ``Samudra`` and P; the arms
are that one network, with memory carried or not (common.py's ``Recurrent``).

This module is a plugin: importing it registers ``rolled_unet``. Training
checkpoints each rollout step (``objective.checkpoint_steps``), so a rollout
keeps each call's latent but not its activations.
"""

import dataclasses
import logging
from collections.abc import Callable
from typing import Any, ClassVar, cast

import common
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

import samudra as sam
from samudra.config import SamudraConfig
from samudra.constants import Boundary, Prognostic
from samudra.emulator import Emulator
from samudra.models import DownLevel, MiddleStage, UNetFeatures
from samudra.models.modules.blocks import ZonallyPeriodicBilinearUpsample
from samudra.utils.ctx import BatchGrid

logger = logging.getLogger(__name__)

# Channels of the shared forcing convolution, before each level's projection.
FORCING_WIDTH = 64

STATE_STATS = ("call", "level", "rms", "absmax", "update_rms")


def _pad_to(x: torch.Tensor, shape: torch.Size) -> torch.Tensor:
    """Zero-pad ``x`` to ``shape``'s grid, as the U-Net pads an upsampled map."""
    pads = np.array(shape[-2:]) - np.array(x.shape[-2:])
    return F.pad(
        x, [pads[1] // 2, pads[1] - pads[1] // 2, pads[0] // 2, pads[0] - pads[0] // 2]
    )


def _latent(features: UNetFeatures) -> list[torch.Tensor]:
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
            block.start_as_identity()
            self.blocks.append(block)
        self.upsample = ZonallyPeriodicBilinearUpsample()
        self.context = nn.ModuleList(
            nn.Conv2d(coarse, fine, 1) for fine, coarse in zip(widths[:-1], widths[1:])
        )

    def _forcing(
        self, boundary: Boundary, latent: list[torch.Tensor]
    ) -> list[torch.Tensor]:
        g = F.gelu(self.forcing(self.padding(boundary, 1)))
        return [
            inject(F.adaptive_avg_pool2d(g, (z.shape[-2], z.shape[-1])))
            for inject, z in zip(self.inject, latent)
        ]

    def forward(self, features: UNetFeatures, boundary: Boundary) -> UNetFeatures:
        latent = _latent(features)
        forcing = self._forcing(boundary, latent)
        new: list[torch.Tensor] = [torch.empty(0)] * len(latent)
        for level in reversed(range(len(latent))):
            z = latent[level]
            x = z + forcing[level]
            if level < len(latent) - 1:
                coarse = self.upsample(new[level + 1])
                x = x + self.context[level](_pad_to(coarse, z.shape))
            block = cast(sam.models.ConvNeXtBlock, self.blocks[level])
            new[level] = z + block.branch(x)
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
        self, prognostic: Prognostic, boundary: Boundary, ctx: BatchGrid
    ) -> UNetFeatures:
        """E: the downward path, then the middle block, so D reads the result."""
        net, unet = self.samudra, self.samudra.unet
        fts = net.embed(prognostic, boundary, ctx)
        with net.autocast():
            features = unet.encode(fts)
            middle = unet.middle.block(features.bottleneck)
        return dataclasses.replace(features, bottleneck=middle)

    def decode(self, latent: UNetFeatures) -> torch.Tensor:
        """D: the upward path and the output convolution."""
        with self.samudra.autocast():
            fts = self.samudra.unet.decode(latent)
        return self.samudra.head(fts)

    def forward(
        self,
        prognostic: Prognostic,
        boundary: Boundary,
        ctx: BatchGrid,
        memory: UNetFeatures | None = None,
    ) -> tuple[torch.Tensor, UNetFeatures]:
        if memory is None:
            latent = self.encode(prognostic, boundary, ctx)
        else:
            latent = self.processor(memory, boundary)
        return self.decode(latent), latent


def latent_stats(
    model: Emulator, rows: list[dict[str, float]]
) -> Callable[[sam.ForecastStep], None]:
    """A forecast's ``on_step`` that logs the rolled latent's size into ``rows``.

    Per roll and level: the new latent's RMS and largest magnitude, and the
    RMS of the roll's update. The first step encodes; each later one rolls.
    """
    if not (isinstance(model, common.Recurrent) and model.carry):
        raise ValueError("Only the rolled arm carries a latent to log")
    previous: list[torch.Tensor] = []

    def on_step(step: sam.ForecastStep) -> None:
        nonlocal previous
        latent = _latent(step.state.memory)
        for level, (a, b) in enumerate(zip(previous, latent)):
            rows.append(
                {
                    "call": step.index - 1,
                    "level": level,
                    "rms": b.float().pow(2).mean().sqrt().item(),
                    "absmax": b.float().abs().max().item(),
                    "update_rms": (b - a).float().pow(2).mean().sqrt().item(),
                }
            )
        previous = latent

    return on_step


@sam.register_model("rolled_unet")
class RolledUNetConfig(common.RecurrentConfig, SamudraConfig):
    """The control's U-Net split into encoder and decoder, with a processor,
    sized from its U-Net, that rolls the latent forward.
    """

    STATE_FIELDS: ClassVar[tuple[str, ...]] = STATE_STATS

    # SamudraConfig narrows build_network's return to Samudra (see memory.py).
    def build_network(  # type: ignore[override]
        self,
        prog_channels: int,
        boundary_channels: int,
        out_channels: int,
        input_steps: int,
        grid_sizes: Any,
    ) -> RolledUNet:
        samudra = super().build_network(
            prog_channels, boundary_channels, out_channels, input_steps, grid_sizes
        )
        return RolledUNet(samudra, Processor(boundary_channels, samudra.unet))

    def observe(
        self, emulator: Emulator, rows: list[dict[str, float]]
    ) -> Callable[[sam.ForecastStep], None]:
        return latent_stats(emulator, rows)
