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

- ``markov`` re-encodes every call: ``z_k = E(x_k, forcing_k)``. It is the
  control exactly (``test_samudra_latent.py`` checks this). It isn't trained,
  but it can run ``rolled``'s weights without the roll.
- ``rolled`` encodes only the true starting states and then rolls the latent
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
Training checkpoints each rollout step (``checkpoint_rollout_steps``), so a
rollout keeps each call's latent but not its activations.

Run inside the experiment branch's environment, from the repository root::

    python experiments/lstm-vs-samudra2/samudra_latent.py train --stage base \\
        --arm rolled -- --experiment.name=NAME ...
    python experiments/lstm-vs-samudra2/samudra_latent.py forecast --arm rolled \\
        --weights RUN/saved_nets/ema_ckpt.pt --out DIR -- --experiment.name=NAME ...
"""

import dataclasses
import logging
from collections.abc import Callable
from pathlib import Path
from typing import Any, cast

import common
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

import samudra as sam
from samudra.constants import Boundary, Prognostic
from samudra.emulator import Emulator
from samudra.models import DownLevel, MiddleStage, UNetFeatures
from samudra.models.modules.blocks import ZonallyPeriodicBilinearUpsample
from samudra.utils.ctx import BatchGrid

logger = logging.getLogger(__name__)


@dataclasses.dataclass(frozen=True)
class Arm:
    carry: bool  # Whether the latent rolls forward, or is re-encoded every call.


ARMS = {"rolled": Arm(carry=True), "markov": Arm(carry=False)}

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


def build(arm: Arm, configured: Emulator, data: Any) -> Emulator:
    """The arm's emulator, composed from the configured one's network and a
    processor sized from its U-Net.
    """
    samudra = configured.network
    if not isinstance(samudra, sam.models.Samudra):
        raise TypeError(f"Expected the Samudra network, got {type(samudra).__name__}")
    forcing_in = configured.input_steps * len(data.layout.boundary_var_names)
    network = RolledUNet(samudra, Processor(forcing_in, samudra.unet))
    return common.Recurrent(network, configured, carry=arm.carry)


def emulator_for(arm: str, init_from: str | None = None):
    """The function ``Trainer.from_config`` calls to build this arm's emulator.

    ``init_from`` names the weights a training run starts from.
    """

    def emulator(configured: Emulator, data: sam.OceanData) -> Emulator:
        built = build(ARMS[arm], configured, data)
        if init_from is not None:
            built.load_state_dict(common.read_weights(init_from))
        n = sum(p.numel() for p in built.parameters())
        logger.info("Samudra 2 latent, %s arm: %.1fM parameters", arm, n / 1e6)
        return built

    return emulator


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


def train(arm: str, init_from: str | None, overrides: list[str], config: Path) -> None:
    if not ARMS[arm].carry:
        raise ValueError("markov is the control; train the control instead")
    # The latent carries across the rollout, so keep each step's latent and
    # recompute its activations in the backward pass.
    overrides = [*overrides, "--checkpoint_rollout_steps=true"]
    common.fit(config, overrides, emulator=emulator_for(arm, init_from))


def forecast(
    arm: str,
    weights: str,
    out: Path,
    steps: int | None,
    overrides: list[str],
    config: Path = common.CONFIG,
    *,
    ema: bool = False,
    state_stats: Path | None = None,
) -> None:
    common.run_forecast(
        emulator_for(arm),
        arm,
        weights,
        out,
        steps,
        overrides,
        config,
        ema=ema,
        state_stats=state_stats,
        observe=latent_stats,
        fields=STATE_STATS,
    )


def main() -> None:
    parser, _ = common.parser(__doc__, list(ARMS), "the latent's size")
    args, overrides = common.parse(parser)
    if args.command == "train":
        train(args.arm, args.init_from, overrides, config=common.STAGES[args.stage])
    else:
        forecast(
            args.arm,
            args.weights,
            args.out,
            args.steps,
            overrides,
            ema=args.ema,
            state_stats=args.state_stats,
        )


if __name__ == "__main__":
    main()
