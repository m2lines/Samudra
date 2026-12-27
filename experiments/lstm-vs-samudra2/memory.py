# SPDX-FileCopyrightText: 2026 Samudra Authors
#
# SPDX-License-Identifier: Apache-2.0

r"""Q1 of the LSTM experiment: does recurrent memory help the residual 2→1 recipe?

Three arms share one network and one training run's settings (see README.md):

- ``control``: the residual 2→1 Samudra U-Net, as configured.
- ``mem``: the same network with a min-gated ConvGRU cell at each of the
  decoder's three coarsest skip merges (1/8, 1/4 and 1/2 resolution). The cells'
  hidden state rides in the rollout state from one call to the next, for the
  whole rollout.
- ``reset``: ``mem``'s network with its hidden state reset every call, so the
  cells add parameters but no memory.

Every cell's readout starts at zero, so at initialization all three arms compute
exactly what the control does. Training comes in two stages, the same for every
arm: ``base`` (``configs/train.yaml``, the control's recipe, from fresh weights)
and ``finetune`` (``configs/finetune.yaml``, from base weights given by
``--init-from``). An arm trained with memory from the start takes both stages;
one that fine-tunes from the control's base weights takes only the second. The
arms differ only in the cells and in whether their state carries.

The code separates what a call computes from how memory lives. The network,
``UNetWithMemory``, is the configured U-Net with the cells inserted: it takes
the cells' state and returns their new state. The emulator, common.py's
``Recurrent``, decides whether that state carries to the next call. ``build``
composes the two, so ``mem`` and ``reset`` are the same network with one flag
changed.

A cell's state is a gated running average of values in [-1, 1], so it stays in
[-1, 1] however long the rollout runs. DLWP-HPX's ConvGRU state, by contrast,
had to be reset every day to keep it from exploding.

Run inside the experiment branch's environment, from the repository root::

    python experiments/lstm-vs-samudra2/memory.py train --stage base --arm mem \\
        -- --experiment.name=NAME ...
    python experiments/lstm-vs-samudra2/memory.py train --stage finetune --arm mem \\
        --init-from BASE/saved_nets/ema_ckpt.pt -- --experiment.name=NAME ...
    python experiments/lstm-vs-samudra2/memory.py forecast --arm mem \\
        --weights RUN/saved_nets/ema_ckpt.pt --out DIR -- --experiment.name=NAME ...

A forecast can take the EMA's weights from a periodic training checkpoint
(``--ema``, e.g. with ``ckpt_12.pt``), and can log each memory cell's state at
every call (``--state-stats FILE.csv``). A memory arm's weights can be run as
another arm: ``--arm reset`` with ``mem``'s weights runs its network with the
state zeroed every call.

Arguments after ``--`` override fields of the stage's config (the forecast
reads ``configs/finetune.yaml``), in the ``samudra train`` syntax. Training
runs under ``torchrun`` for several GPUs.
"""

import dataclasses
import logging
import os
from collections.abc import Sequence
from pathlib import Path
from typing import Any, cast

import common
import torch
import torch.utils.checkpoint
from torch import nn

import samudra as sam
from samudra.constants import Boundary, Prognostic
from samudra.emulator import Emulator
from samudra.utils.ctx import BatchGrid

logger = logging.getLogger(__name__)

PAD = common.PAD


@dataclasses.dataclass(frozen=True)
class Arm:
    cells: bool  # Whether the network has memory cells.
    carry: bool  # Whether their state carries from one call to the next.


ARMS = {
    "control": Arm(cells=False, carry=False),
    "mem": Arm(cells=True, carry=True),
    "reset": Arm(cells=True, carry=False),
}

# Hidden channels per cell, and how many decoder merges get one, coarsest first.
HIDDEN = 128
LEVELS = 3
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
    """

    def __init__(self, channels: int, hidden: int) -> None:
        super().__init__()
        self.hidden = hidden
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
        gate, candidate = self.gates(PAD(x, 1)).chunk(2, dim=1)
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


def memory_cells(unet: sam.models.UNetBackbone) -> list[MinConvGRU]:
    """A cell for each of the ``LEVELS`` coarsest skip merges, as wide as its skip."""
    if len(unet.up_levels) < LEVELS:
        raise ValueError(f"The U-Net has {len(unet.up_levels)} levels, not {LEVELS}")
    return [
        MinConvGRU(level.skip_channels, HIDDEN) for level in unet.up_levels[:LEVELS]
    ]


def build(arm: Arm, configured: Emulator) -> Emulator:
    """The arm's emulator, composed from the configured one's network."""
    if not arm.cells:
        return configured
    samudra = configured.network
    if not isinstance(samudra, sam.models.Samudra):
        raise TypeError(
            f"Memory cells go in a Samudra U-Net, not {type(samudra).__name__}"
        )
    network = UNetWithMemory(samudra, memory_cells(samudra.unet))
    return common.Recurrent(network, configured, carry=arm.carry)


def load_weights(
    emulator: Emulator, configured: Emulator, path: str | os.PathLike
) -> None:
    """Start ``emulator`` from ``path``'s weights: a memory arm's, or the
    control's, which start only the U-Net it shares with ``configured``.

    Either must fit exactly.
    """
    weights = common.read_weights(path)
    if emulator is not configured and weights.keys() == configured.state_dict().keys():
        configured.load_state_dict(weights)
        logger.info("Loaded the control's %s; the memory cells start fresh", path)
    else:
        emulator.load_state_dict(weights)


def emulator_for(arm_name: str, init_from: str | None = None):
    """The function ``Trainer.from_config`` calls to build this arm's emulator.

    ``init_from`` names the weights a training run starts from.
    """
    arm = ARMS[arm_name]

    def emulator(configured: Emulator, data: sam.OceanData) -> Emulator:
        built = build(arm, configured)
        if init_from is not None:
            load_weights(built, configured, init_from)
        return built

    return emulator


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
                gate, _ = cast(MinConvGRU, module).gates(PAD(x, 1)).chunk(2, dim=1)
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


def train(
    arm_name: str,
    init_from: str | None,
    overrides: list[str],
    config: Path = common.CONFIG,
) -> None:
    common.fit(config, overrides, emulator=emulator_for(arm_name, init_from))


def forecast(
    arm_name: str,
    weights: str,
    out: Path,
    steps: int | None,
    overrides: list[str],
    config: Path = common.CONFIG,
    *,
    ema: bool = False,
    state_stats: Path | None = None,
) -> None:
    """The free-running forecast through the config's inference window."""
    common.run_forecast(
        emulator_for(arm_name),
        arm_name,
        weights,
        out,
        steps,
        overrides,
        config,
        ema=ema,
        state_stats=state_stats,
        observe=record_state_stats,
        fields=STATE_STATS,
    )


def main() -> None:
    parser, _ = common.parser(__doc__, list(ARMS), "each memory cell's state")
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
