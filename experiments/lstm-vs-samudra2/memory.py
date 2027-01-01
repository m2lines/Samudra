# SPDX-FileCopyrightText: 2026 Samudra Authors
#
# SPDX-License-Identifier: Apache-2.0

r"""Q1 of the LSTM experiment: does recurrent memory help the residual 2→1 recipe?

Three arms share one network and one training run's settings (see README.md):

- ``control``: the residual 2→1 Samudra U-Net, as configured (``type: samudra``).
- ``mem``: ``type: unet_memory``, the same network with a min-gated ConvGRU cell
  at each of the decoder's three coarsest skip merges (1/8, 1/4 and 1/2
  resolution). The cells' hidden state rides in the rollout state from one call
  to the next, for the whole rollout.
- ``reset``: ``unet_memory`` with ``carry: false``, so its hidden state resets
  every call and the cells add parameters but no memory.

Every cell's readout starts at zero, so at initialization all three arms compute
exactly what the control does. A memory arm can start from the control's
weights, which lack the cells, through ``model.init_from``; the cells start
fresh.

A cell's state is a gated running average of values in [-1, 1], so it stays in
[-1, 1] however long the rollout runs. DLWP-HPX's ConvGRU state, by contrast,
had to be reset every day to keep it from exploding.

This script stands alone: it imports only ``samudra``, and repeats what the
other two scripts also need. Comments marked "Each script repeats this" name
what the library lacks. Importing it registers ``unet_memory``, so a config
that lists it under ``plugins:`` trains with the stock ``samudra train``::

    PYTHONPATH=experiments/lstm-vs-samudra2 samudra train \
        experiments/lstm-vs-samudra2/configs/finetune.yaml \
        --model=@experiments/lstm-vs-samudra2/configs/models/mem.yaml \
        --model.init_from=CONTROL/saved_nets/ema_ckpt.pt --experiment.name=NAME
"""

import logging
import os
from collections.abc import Sequence
from typing import Any

import torch
import torch.utils.checkpoint
from pydantic import Field
from torch import nn

import samudra as sam
from samudra.config import SamudraConfig
from samudra.constants import Boundary, Prognostic
from samudra.data import OceanData
from samudra.emulator import Emulator, RolloutState, migrate_checkpoint
from samudra.models import NetworkSpec
from samudra.targets import Target

logger = logging.getLogger(__name__)

# The update gate's starting bias: sigmoid(-3) ≈ 0.05, so a new state at first
# replaces about 5% of the old each call, a memory of roughly 20 calls (100
# days). This is the role of the LSTM's initial forget bias in NeuralHydrology.
GATE_BIAS = -3.0


class MinConvGRU(nn.Module):
    """A min-gated convolutional GRU cell with a residual readout.

    The gate and the candidate depend only on the input features ``x``, not on
    the state (minGRU; Feng et al. 2024):

        z = sigmoid(conv(x)),  h' = (1 - z) h + z tanh(conv(x)),  x' = x + W h'

    ``h'`` is a convex combination of ``h`` and a value in [-1, 1], so a state
    that starts at zero (``h=None``) stays in [-1, 1]. ``W``, a 1x1
    convolution, starts at zero, so the cell starts as the identity on ``x``.
    ``padding`` is the grid's: the U-Net's own.
    """

    def __init__(self, channels: int, hidden: int, padding: sam.models.Padding):
        super().__init__()
        self.hidden = hidden
        self.padding = padding
        self.gates = nn.Conv2d(channels, 2 * hidden, kernel_size=3)
        assert self.gates.bias is not None
        with torch.no_grad():
            self.gates.bias[:hidden].fill_(GATE_BIAS)
        self.readout = nn.Conv2d(hidden, channels, kernel_size=1)
        assert self.readout.bias is not None
        nn.init.zeros_(self.readout.weight)
        nn.init.zeros_(self.readout.bias)

    def forward(
        self, x: torch.Tensor, h: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if h is None:
            h = x.new_zeros(len(x), self.hidden, *x.shape[-2:])
        gate, candidate = self.gates(self.padding(x, 1)).chunk(2, dim=1)
        z = torch.sigmoid(gate)
        h = (1 - z) * h + z * torch.tanh(candidate)
        return x + self.readout(h), h


class UNetWithMemory(nn.Module):
    """A Samudra network with a memory cell right after each of its decoder's
    coarsest skip merges.

    It is called as ``Samudra`` is, plus the cells' state: ``memory`` holds a
    state per cell, coarsest first, or is ``None`` to start them at zero. It
    returns the output and the cells' new state. It runs the U-Net's own stages
    and adds only the cells, so ``samudra`` keeps its weights and their names.
    """

    def __init__(self, samudra: sam.models.Samudra, cells: Sequence[nn.Module]):
        super().__init__()
        if len(cells) > len(samudra.unet.up_levels):
            raise ValueError(
                f"{len(cells)} cells for {len(samudra.unet.up_levels)} skip merges"
            )
        self.samudra = samudra
        self.cells = nn.ModuleList(cells)

    def forward(
        self,
        prognostic: Prognostic,
        boundary: Boundary,
        ctx: sam.StepContext,
        memory: Sequence[torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, ...]]:
        net, unet = self.samudra, self.samudra.unet
        states = (None,) * len(self.cells) if memory is None else memory

        # Each script repeats this: UNetBackbone checkpoints its stages under
        # `checkpointing: all`, but the helper that does it is private, so a
        # loop over the stages copies it.
        def run(module: nn.Module, *args: Any) -> Any:
            if unet.checkpoint_all:
                return torch.utils.checkpoint.checkpoint(
                    module, *args, use_reentrant=False
                )
            return module(*args)

        # The U-Net's decode, with a cell between each coarse merge and block:
        # decode passes only features from level to level, not state.
        fts = net.embed(prognostic, boundary, ctx)
        updated = []
        features = unet.encode(fts)
        fts = run(unet.middle.block, features.bottleneck)
        for j, (level, skip) in enumerate(
            zip(unet.up_levels, reversed(features.skips))
        ):
            fts = level.merge(run(level.upsample, fts), skip)
            if j < len(self.cells):
                fts, h = run(self.cells[j], fts, states[j])
                updated.append(h)
            fts = run(level.block, fts)
        return net.head(fts), tuple(updated)


def memory_cells(
    unet: sam.models.UNetBackbone, levels: int, hidden: int
) -> list[MinConvGRU]:
    """A cell for each of the ``levels`` coarsest skip merges, as wide as its
    skip, padding as the U-Net does.
    """
    if len(unet.up_levels) < levels:
        raise ValueError(f"The U-Net has {len(unet.up_levels)} levels, not {levels}")
    return [
        MinConvGRU(level.skip_channels, hidden, unet.padding)
        for level in unet.up_levels[:levels]
    ]


# Each script repeats this: the library has no emulator whose network carries
# memory, so each model that carries some defines one. Its network is called
# as `network(prognostic, boundary, ctx, memory)` and returns `(output,
# memory)`; with `carry: false` every call starts fresh.
class MemoryEmulator(Emulator):
    """An emulator whose network's memory carries from call to call, if ``carry``."""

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


def read_weights(path: str | os.PathLike) -> dict[str, torch.Tensor]:
    """The emulator weights in a checkpoint, in this code's layout."""
    checkpoint = migrate_checkpoint(
        torch.load(path, map_location="cpu", weights_only=False)
    )
    return dict(checkpoint["model"])


@sam.register_model("unet_memory")
class UNetMemoryConfig(SamudraConfig):
    """The control's U-Net with a memory cell at each of its decoder's
    ``levels`` coarsest skip merges.
    """

    levels: int = Field(default=3, ge=1, description="How many merges get a cell.")
    hidden: int = Field(default=128, ge=1, description="Hidden channels per cell.")
    carry: bool = Field(
        default=True, description="Whether the cells' state carries from call to call."
    )
    init_from: str | None = Field(
        default=None,
        description=(
            "A checkpoint to start from: a memory arm's, or the control's, whose "
            "weights start the U-Net while the cells start fresh."
        ),
    )

    def build_network(self, spec: NetworkSpec) -> UNetWithMemory:
        samudra = super().build_network(spec)
        assert isinstance(samudra, sam.models.Samudra)
        return UNetWithMemory(
            samudra, memory_cells(samudra.unet, self.levels, self.hidden)
        )

    def build_emulator(
        self, network: nn.Module, *, data: OceanData, target: Target
    ) -> MemoryEmulator:
        # Library gap: Emulator.for_data can't pass a subclass's own settings
        # (carry) until #1185, so this repeats what it reads from the data.
        target.check_land(data)
        return MemoryEmulator(
            network,
            carry=self.carry,
            out_channels=data.out_channels,
            input_steps=data.input_steps,
            output_steps=data.output_steps,
            target=target,
            precision=self.precision,
        )

    def build(self, data: OceanData) -> Emulator:
        emulator = super().build(data)
        if self.init_from is not None:
            self.warm_start(emulator, read_weights(self.init_from))
        return emulator

    def warm_start(self, emulator: Emulator, weights: dict[str, torch.Tensor]) -> None:
        """A memory arm's weights load as they are. The control's start only
        the U-Net they share, and the cells start fresh.
        """
        if any(key.startswith("network.cells.") for key in weights):
            emulator.load_state_dict(weights)
            return
        shared = {
            "network.samudra." + key.removeprefix("network.")
            if key.startswith("network.")
            else key: value
            for key, value in weights.items()
        }
        missing, unexpected = emulator.load_state_dict(shared, strict=False)
        stray = unexpected + [k for k in missing if not k.startswith("network.cells.")]
        if stray:
            raise RuntimeError(f"Error loading the control's state_dict: {stray}")
        logger.info("Loaded the control's weights; the memory cells start fresh")
