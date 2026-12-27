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
runs under ``torchrun`` for several GPUs. The command line, training and
forecast code that the experiment's scripts share is in common.py.
"""

import dataclasses
import importlib.util
import logging
import os
from collections.abc import Sequence
from pathlib import Path
from typing import Any, cast

import torch
import torch.utils.checkpoint
from torch import nn

import samudra as sam
from samudra.constants import Boundary, Prognostic
from samudra.emulator import Emulator, RolloutState
from samudra.utils.ctx import BatchGrid

logger = logging.getLogger(__name__)

_spec = importlib.util.spec_from_file_location(
    "common", Path(__file__).with_name("common.py")
)
assert _spec is not None and _spec.loader is not None
common = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(common)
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
    that starts at zero stays in [-1, 1]. ``W``, a 1x1 convolution, starts at
    zero, so the cell starts as the identity on ``x``.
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
        self, x: torch.Tensor, h: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        gate, candidate = self.gates(PAD(x, 1)).chunk(2, dim=1)
        z = torch.sigmoid(gate)
        h = (1 - z) * h + z * torch.tanh(candidate)
        return x + self.readout(h), h


class RecurrentEmulator(Emulator):
    """A configured Samudra emulator, with memory cells at its decoder's merges.

    The configured network keeps its own weights and names, so a checkpoint of
    the control loads into it; only ``cells.*`` are new. ``predict`` runs the
    network's own stages, as ``Samudra.forward`` does, and passes the features
    through a cell right after each of the first ``LEVELS`` skip merges.
    """

    def __init__(self, configured: Emulator, *, carry: bool) -> None:
        network = configured.network
        if not isinstance(network, sam.models.Samudra):
            raise TypeError(
                f"Memory cells go in a Samudra U-Net, not {type(network).__name__}"
            )
        super().__init__(
            network,
            out_channels=configured.out_channels,
            input_steps=configured.input_steps,
            target=configured.target,
        )
        up_levels = network.unet.up_levels
        if len(up_levels) < LEVELS:
            raise ValueError(
                f"The U-Net has {len(up_levels)} levels, fewer than {LEVELS}"
            )
        # The upward levels run coarsest first; each cell is as wide as its skip.
        self.cells = nn.ModuleList(
            MinConvGRU(level.skip_channels, HIDDEN) for level in up_levels[:LEVELS]
        )
        self.carry = carry
        self._shapes: dict[tuple[int, int], list[tuple[int, int]]] = {}

    def initial_memory(self, history: Prognostic) -> tuple[torch.Tensor, ...]:
        """Zero state for each cell, at its merge's resolution."""
        height, width = history.shape[-2:]
        shapes = self._merge_shapes((height, width))
        return tuple(
            history.new_zeros(len(history), HIDDEN, *shape) for shape in shapes
        )

    def start(self, history: Prognostic, ctx: BatchGrid) -> RolloutState:
        return RolloutState(history, self.initial_memory(history))

    def predict(
        self, state: RolloutState, forcing: Boundary, ctx: BatchGrid, **inputs: Any
    ) -> tuple[torch.Tensor, Any]:
        if inputs:
            raise TypeError(f"This emulator takes no step inputs, got {sorted(inputs)}")
        memory = state.memory if self.carry else self.initial_memory(state.history)
        output, updated = self._forward(state.history, forcing, ctx, memory)
        return output, (updated if self.carry else state.memory)

    def _forward(
        self,
        prognostic: Prognostic,
        boundary: Boundary,
        ctx: BatchGrid,
        memory: Sequence[torch.Tensor],
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, ...]]:
        """``Samudra.forward``, with a cell after each of the first skip merges."""
        net = cast(sam.models.Samudra, self.network)
        unet = net.unet

        def run(module: nn.Module, *args: torch.Tensor) -> Any:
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
                    fts, h = run(self.cells[j], fts, memory[j])
                    updated.append(h)
                fts = run(level.block, fts)
        return net.head(fts), tuple(updated)

    def _merge_shapes(self, grid: tuple[int, int]) -> list[tuple[int, int]]:
        """Each cell's spatial shape: its skip's, after that many downsamplings."""
        if grid not in self._shapes:
            unet = cast(sam.models.Samudra, self.network).unet
            probe = torch.zeros(1, 1, *grid)
            sizes = []  # Each level's skip's grid, finest first.
            for level in unet.levels:
                sizes.append(cast(tuple[int, int], tuple(probe.shape[-2:])))
                probe = level.downsample(probe)
            self._shapes[grid] = list(reversed(sizes))[: len(self.cells)]
        return self._shapes[grid]


def load_weights(emulator: Emulator, path: str | os.PathLike) -> None:
    """Start ``emulator`` from ``path``'s weights. The control's leave only new cells unset."""
    weights = common.read_weights(path)
    missing, unexpected = emulator.load_state_dict(weights, strict=False)
    stray = [k for k in missing if not k.startswith("cells.")]
    if unexpected or stray:
        raise ValueError(
            f"{path} doesn't fit this emulator: unexpected {unexpected}, missing {stray}"
        )
    if missing:
        logger.info("Loaded %s; %d new cell tensors start fresh", path, len(missing))


def emulator_for(arm_name: str, init_from: str | None = None):
    """The function ``Trainer.from_config`` calls to build this arm's emulator.

    ``init_from`` names the weights a training run starts from.
    """
    arm = ARMS[arm_name]

    def build(configured: Emulator, data: sam.OceanData) -> Emulator:
        emulator = (
            RecurrentEmulator(configured, carry=arm.carry) if arm.cells else configured
        )
        if init_from is not None:
            load_weights(emulator, init_from)
        return emulator

    return build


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
