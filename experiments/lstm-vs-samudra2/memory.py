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
exactly what the control does. Training comes in two stages, the same for every
arm: ``configs/train.yaml`` (the control's recipe, from fresh weights) and
``configs/finetune.yaml`` (from base weights). The control fine-tunes from its
base checkpoint the stock way (``resume_ckpt_path`` with ``finetune: true``). A
memory arm can start from the control's weights, which lack the cells, so it
takes them through ``model.init_from`` instead, and the cells start fresh.

This module is a plugin: importing it registers ``unet_memory``. The network,
``UNetWithMemory``, is the configured U-Net with the cells inserted: it takes
the cells' state and returns their new state. The emulator, common.py's
``Recurrent``, decides whether that state carries to the next call.

A cell's state is a gated running average of values in [-1, 1], so it stays in
[-1, 1] however long the rollout runs. DLWP-HPX's ConvGRU state, by contrast,
had to be reset every day to keep it from exploding.

Train an arm with ``samudra train``, the experiment's directory on the import
path, and the arm's model as overrides (see README.md)::

    PYTHONPATH=experiments/lstm-vs-samudra2 samudra train \
        experiments/lstm-vs-samudra2/configs/finetune.yaml \
        --model.type=unet_memory --model.init_from=CONTROL/saved_nets/ema_ckpt.pt \
        --experiment.name=NAME ...
"""

import logging
from collections.abc import Sequence
from typing import Any, ClassVar, cast

import common
import torch
import torch.utils.checkpoint
from pydantic import Field
from torch import nn

import samudra as sam
from samudra.config import SamudraConfig
from samudra.constants import Boundary, Prognostic
from samudra.emulator import Emulator
from samudra.utils.ctx import BatchGrid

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
    ``padding`` is the grid's, the U-Net's own.
    """

    def __init__(self, channels: int, hidden: int, padding: sam.models.Padding) -> None:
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
    (``UNetBackbone.encode``, ``middle``, ``up_levels``) and adds only the
    cells, so ``samudra`` keeps its weights and their names.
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
        ctx: BatchGrid,
        memory: Sequence[torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, ...]]:
        net, unet = self.samudra, self.samudra.unet
        states = (None,) * len(self.cells) if memory is None else memory

        def run(module: nn.Module, *args: Any) -> Any:
            # Each stage checkpointed, as the U-Net's own are under
            # ``checkpointing: all``.
            if unet.checkpoint_all:
                return torch.utils.checkpoint.checkpoint(
                    module, *args, use_reentrant=False
                )
            return module(*args)

        fts = net.embed(prognostic, boundary, ctx)
        updated = []
        with net.autocast():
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


STATE_STATS = (
    "cell",
    "call",
    "h_rms",
    "h_mean",
    "h_saturated",
    "dh_rms",
    "gate_mean",
    "readout_rms",
    "features_rms",
)


def record_state_stats(model: nn.Module, rows: list[dict[str, float]]) -> None:
    """Log each memory cell's state at every call, into ``rows``.

    Per cell and call: the state's RMS and mean, the share of it beyond ±0.95,
    the RMS change from the state it got, the mean update gate, and the RMS of
    what the readout adds to the features beside the features' own RMS. The
    gate and the readout are inside the cell, so a forward hook reads them.
    """
    cells = [m for m in model.modules() if isinstance(m, MinConvGRU)]
    if not cells:
        raise ValueError("This emulator has no memory cells to log")
    calls = [0] * len(cells)

    def rms(t: torch.Tensor) -> float:
        return t.float().pow(2).mean().sqrt().item()

    for i, cell in enumerate(cells):

        def hook(module: nn.Module, args: Any, output: Any, i: int = i) -> None:
            x, h_in = args
            x_out, h = output
            h_in = torch.zeros_like(h) if h_in is None else h_in
            with torch.no_grad():
                cell = cast(MinConvGRU, module)
                gate, _ = cell.gates(cell.padding(x, 1)).chunk(2, dim=1)
                rows.append(
                    {
                        "cell": i,
                        "call": calls[i],
                        "h_rms": rms(h),
                        "h_mean": h.float().mean().item(),
                        "h_saturated": (h.abs() > 0.95).float().mean().item(),
                        "dh_rms": rms(h - h_in),
                        "gate_mean": torch.sigmoid(gate.float()).mean().item(),
                        "readout_rms": rms(x_out - x),
                        "features_rms": rms(x),
                    }
                )
            calls[i] += 1

        cell.register_forward_hook(hook)


@sam.register_model("unet_memory")
class UNetMemoryConfig(common.RecurrentConfig, SamudraConfig):
    """The control's U-Net with a memory cell at each of its decoder's
    ``levels`` coarsest skip merges.
    """

    levels: int = Field(default=3, ge=1, description="How many merges get a cell.")
    hidden: int = Field(default=128, ge=1, description="Hidden channels per cell.")
    STATE_FIELDS: ClassVar[tuple[str, ...]] = STATE_STATS

    # SamudraConfig narrows build_network's return to Samudra, which a model
    # that extends the U-Net's network can't keep.
    def build_network(  # type: ignore[override]
        self,
        prog_channels: int,
        boundary_channels: int,
        out_channels: int,
        input_steps: int,
        grid_sizes: Any,
    ) -> UNetWithMemory:
        samudra = super().build_network(
            prog_channels, boundary_channels, out_channels, input_steps, grid_sizes
        )
        cells = memory_cells(samudra.unet, self.levels, self.hidden)
        return UNetWithMemory(samudra, cells)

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

    def observe(self, emulator: Emulator, rows: list[dict[str, float]]) -> None:
        record_state_stats(emulator, rows)
