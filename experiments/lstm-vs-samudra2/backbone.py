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

Three arms share every module:

- ``latent``: the latent rolls forward; the encoder sees only the two true
  starting states, as Samudra 2 does. Its memory is ``(c, h)``.
- ``markov``: the latent is re-encoded from the newest two states at every
  call, so the network is Markovian, like the control.
- ``anchored``: ``latent``, kept near the states training saw. Its forget gate
  is capped, so every channel's memory settles within the longest training
  rollout, and training adds a consistency loss that pulls the rolled latent
  toward the encoding of the true state (``ConsistentRollout``). Q1's memory
  arm drifted because its state, over years, left the range training showed
  it; these are two cheap guards against that.

Run inside the experiment branch's environment, from the repository root::

    python experiments/lstm-vs-samudra2/backbone.py train --stage base --arm latent \\
        -- --experiment.name=NAME ...
    python experiments/lstm-vs-samudra2/backbone.py forecast --arm latent \\
        --weights RUN/saved_nets/ema_ckpt.pt --out DIR -- --experiment.name=NAME ...

The stages and forecast options are memory.py's (``--init-from``, ``--ema``,
``--state-stats``); a latent forecast's ``--state-stats`` logs the LSTM's
state at every call. Training checkpoints each rollout step
(``checkpoint_rollout_steps``), so a rollout keeps each call's latent but not
its activations.
"""

import argparse
import dataclasses
import functools
import importlib.util
import json
import logging
import os
from pathlib import Path
from typing import Any, cast

import torch
import torch.nn.functional as F
from torch import nn

import samudra as sam
from samudra.constants import Boundary, Prognostic
from samudra.datasets import ModelBatch
from samudra.emulator import Emulator, RolloutState
from samudra.objective import Rollout, TrainBatchOutput
from samudra.utils.activation_checkpoint import checkpoint
from samudra.utils.ctx import BatchGrid

logger = logging.getLogger(__name__)

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("memory", HERE / "memory.py")
assert _spec is not None and _spec.loader is not None
memory = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(memory)


@dataclasses.dataclass(frozen=True)
class Arm:
    rolls: bool  # Whether the latent rolls forward, or is re-encoded every call.
    forget_max: float | None = None  # A cap on the forget gate, if any.
    consistency: float = 0.0  # The consistency loss's weight.


# The anchored arm's cap: every channel forgets at least 1/64 of its state a
# call, so its memory settles within the longest training rollout (64 calls).
FORGET_MAX = 1 - 1 / 64
# The anchored arm's consistency weight, on a scale-free error (see
# ConsistentRollout): small, so the latent can still hold more than the
# encoder extracts from two states.
CONSISTENCY = 0.1
ARMS = {
    "latent": Arm(rolls=True),
    "markov": Arm(rolls=False),
    "anchored": Arm(rolls=True, forget_max=FORGET_MAX, consistency=CONSISTENCY),
}

# Widths of the encoder's and decoder's three levels (full, 1/2, 1/4
# resolution); the last is the latent's. About 84M parameters in all, like the
# control's U-Net.
WIDTHS = (192, 384, 768)
FORCING_WIDTHS = (64, 128, 256)
# The processor's blocks and their dilations on the 45 x 90 latent grid: with
# 7x7 kernels, one cycle spans the whole latitude range.
DILATIONS = (1, 2, 4, 8) * 3
# Blocks at each encoder and decoder level, coarsest last.
LEVEL_BLOCKS = (1, 1, 2)
# The forget gate's starting bias: sigmoid(1) ≈ 0.73, the usual LSTM start.
FORGET_BIAS = 1.0

STATE_STATS = (
    "call",
    "c_rms",
    "c_absmax",
    "h_rms",
    "h_saturated",
    "forget_mean",
    "input_mean",
)


PAD = memory.PAD  # Periodic in longitude, zeros in latitude.


class Block(nn.Module):
    """A ConvNeXt block on the globe: a dilated 7x7 depthwise convolution,
    LayerNorm over channels, and an inverted-bottleneck MLP, added to its input.

    LayerNorm, not the control's BatchNorm: a recurrent latent's statistics
    shift along a rollout, and BatchNorm's running averages would freeze one
    point of it into evaluation.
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

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.depthwise(PAD(x, 3 * self.dilation)).permute(0, 2, 3, 1)
        y = self.down(F.gelu(self.up(self.norm(y))))
        return x + (self.scale * y).permute(0, 3, 1, 2)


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
        self.head = nn.Conv2d(widths[0], out_channels, 3)

    def forward(self, h: torch.Tensor, forcing: list[torch.Tensor]) -> torch.Tensor:
        x = self.levels[-1](h + self.inject[-1](forcing[-1]))
        for i in reversed(range(len(self.narrow))):
            x = self.narrow[i](_upsample(x, forcing[i].shape[-2:]))
            x = self.levels[i](x + self.inject[i](forcing[i]))
        return self.head(PAD(x, 1))


def _upsample(x: torch.Tensor, size: Any) -> torch.Tensor:
    """Bilinear upsampling, periodic in longitude."""
    padded = F.pad(x, (1, 1, 0, 0), mode="circular")
    up = F.interpolate(padded, scale_factor=2, mode="bilinear", align_corners=False)
    up = up[..., 2:-2]
    return up[..., : size[0], : size[1]]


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
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        x = self.blocks(self.mix(torch.cat((h, forcing), dim=1)))
        f, i, o, g = self.gates(x).chunk(4, dim=1)
        f, i = torch.sigmoid(f), torch.sigmoid(i)
        if self.forget_max is not None:
            f = self.forget_max * f
        c = f * c + i * torch.tanh(g)
        h = torch.sigmoid(o) * torch.tanh(c)
        return c, h, f, i


class LatentLSTM(nn.Module):
    """The encoder, forcing encoder, processor and decoder."""

    def __init__(
        self,
        prognostic_in: int,
        forcing_in: int,
        out_channels: int,
        forget_max: float | None = None,
    ):
        super().__init__()
        self.encoder = Encoder(prognostic_in, WIDTHS, LEVEL_BLOCKS)
        self.forcing = Encoder(forcing_in, FORCING_WIDTHS, (1, 1, 1))
        self.processor = Processor(
            WIDTHS[-1], FORCING_WIDTHS[-1], DILATIONS, forget_max
        )
        self.decoder = Decoder(WIDTHS, FORCING_WIDTHS, LEVEL_BLOCKS, out_channels)


class LatentEmulator(Emulator):
    """Steps an LSTM latent forward and decodes each step's increment."""

    def __init__(self, configured: Emulator, data: Any, *, arm: Arm) -> None:
        layout = data.layout
        steps = configured.input_steps
        network = LatentLSTM(
            steps * len(layout.prognostic_var_names),
            steps * len(layout.boundary_var_names),
            configured.out_channels,
            arm.forget_max,
        )
        super().__init__(
            network,
            out_channels=configured.out_channels,
            input_steps=steps,
            target=configured.target,
        )
        self.rolls = arm.rolls

    @property
    def net(self) -> LatentLSTM:
        return cast(LatentLSTM, self.network)

    def encode(self, history: Prognostic) -> tuple[torch.Tensor, torch.Tensor]:
        c = self.net.encoder(history)[-1]
        return c, torch.tanh(c)

    def start(self, history: Prognostic, ctx: BatchGrid) -> RolloutState:
        if not self.rolls:
            return RolloutState(history)
        if self.training and torch.is_grad_enabled():
            # Outside the rollout's checkpointed steps, so checkpointed here.
            return RolloutState(history, checkpoint(self, lambda: self.encode(history)))
        return RolloutState(history, self.encode(history))

    def predict(
        self, state: RolloutState, forcing: Boundary, ctx: BatchGrid, **inputs: Any
    ) -> tuple[torch.Tensor, Any]:
        if inputs:
            raise TypeError(f"This emulator takes no step inputs, got {sorted(inputs)}")
        c, h = state.memory if self.rolls else self.encode(state.history)
        features = self.net.forcing(forcing)
        c, h, _, _ = self.net.processor(c, h, features[-1])
        output = self.net.decoder(h, features)
        return output, ((c, h) if self.rolls else None)


def record_state_stats(model: Emulator, rows: list[dict[str, float]]) -> None:
    """Log the LSTM's state at every call, into ``rows``.

    Per call: the cell state's RMS and largest magnitude, the hidden state's
    RMS and share beyond ±0.95, and the mean forget and input gates. The gates
    are inside the processor, so a forward hook reads them.
    """
    calls = 0

    def hook(module: nn.Module, args: Any, output: Any) -> None:
        nonlocal calls
        c, h, f, i = output
        rows.append(
            {
                "call": calls,
                "c_rms": c.float().pow(2).mean().sqrt().item(),
                "c_absmax": c.float().abs().max().item(),
                "h_rms": h.float().pow(2).mean().sqrt().item(),
                "h_saturated": (h.abs() > 0.95).float().mean().item(),
                "forget_mean": f.float().mean().item(),
                "input_mean": i.float().mean().item(),
            }
        )
        calls += 1

    cast(LatentEmulator, model).net.processor.register_forward_hook(hook)


def emulator_for(arm: str, init_from: str | None = None):
    """The function ``Trainer.from_config`` calls to build this arm's emulator.

    ``init_from`` names the weights a training run starts from.
    """

    def build(configured: Emulator, data: sam.OceanData) -> Emulator:
        emulator = LatentEmulator(configured, data, arm=ARMS[arm])
        if init_from is not None:
            emulator.load_state_dict(memory.read_weights(init_from))
        n = sum(p.numel() for p in emulator.parameters())
        logger.info("Q2 %s arm: %.1fM parameters", arm, n / 1e6)
        return emulator

    return build


class ConsistentRollout(Rollout):
    """The configured rollout, plus a pull of the rolled latent toward the
    encoding of the true state.

    After each call the cell state ``c`` is compared with ``E`` of the true
    newest two states, which gets no gradient (as in BYOL and JEPA), so the
    encoder can't meet the latent halfway by collapsing. The error is divided
    by the target's power, so ``weight`` doesn't depend on the latent's scale;
    each call's term is added, as the rollout adds each call's loss.
    """

    def __init__(self, configured: Rollout, weight: float) -> None:
        super().__init__(
            configured.loss_fn,
            detach_every=configured.detach_every,
            delayed_loss_estimate=configured.delayed_loss_estimate,
            checkpoint_steps=configured.checkpoint_steps,
        )
        self.weight = weight

    def loss(self, emulator: Emulator, batch: ModelBatch) -> TrainBatchOutput:
        latent = cast(LatentEmulator, emulator)
        loss_per_channel = torch.tensor(torch.nan)
        consistency = torch.zeros(())
        state = latent.start(batch[0].prognostic, batch.ctx)
        truth = batch[0].prognostic
        for index, step in enumerate(batch.steps):
            if index > 0 and self.detach_every > 0 and index % self.detach_every == 0:
                state = state.detach()
            call = functools.partial(
                latent.step, state, step.forcing, batch.ctx, **step.inputs
            )
            if self.checkpoint_steps and torch.is_grad_enabled():
                pred, next_state = checkpoint(latent, call)
            else:
                pred, next_state = call()
            step_loss = self.loss_fn(
                *latent.loss_coordinates(state.history, pred, step.label), batch.ctx
            )
            loss_per_channel = step_loss if index == 0 else loss_per_channel + step_loss
            truth = latent._advance_history(truth, step.label)
            with torch.no_grad():
                target, _ = latent.encode(truth)
            c = next_state.memory[0]
            error = (c - target).float().pow(2).mean() / target.float().pow(2).mean()
            consistency = consistency.to(error.device) + error
            state = next_state
        total = torch.mean(loss_per_channel) + self.weight * consistency
        return TrainBatchOutput(total, loss_per_channel)


def train(arm: str, init_from: str | None, overrides: list[str], config: Path) -> None:
    weight = ARMS[arm].consistency
    # The latent carries across the rollout, so keep each step's latent and
    # recompute its activations in the backward pass.
    overrides = [*overrides, "--checkpoint_rollout_steps=true"]
    replace: dict[str, Any] = {"emulator": emulator_for(arm, init_from)}
    if weight:
        replace["objective"] = lambda rollout: ConsistentRollout(rollout, weight)
    trainer = sam.Trainer.from_yaml(config, overrides, **replace)
    trainer.fit()
    if torch.cuda.is_available():
        peak = torch.cuda.max_memory_allocated() / 2**30
        logger.info("Peak GPU memory on %s: %.1f GiB", trainer.device, peak)


def forecast(
    arm: str,
    weights: str,
    out: Path,
    steps: int | None,
    overrides: list[str],
    config: Path = memory.CONFIG,
    *,
    ema: bool = False,
    state_stats: Path | None = None,
) -> None:
    rows: list[dict[str, float]] = []

    def observe(model: Emulator) -> None:
        if not cast(LatentEmulator, model).rolls:
            raise ValueError("Only the latent arm carries a state to log")
        record_state_stats(model, rows)

    memory.run_forecast(
        emulator_for(arm),
        weights,
        out,
        steps,
        overrides,
        config,
        ema=ema,
        attrs={"arm": arm, "weights": str(weights), "ema": int(ema)},
        observe=observe if state_stats is not None else None,
    )
    if state_stats is not None:
        memory.write_records(state_stats, rows, STATE_STATS)


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    t = commands.add_parser("train")
    t.add_argument("--stage", choices=memory.STAGES, required=True)
    t.add_argument("--arm", choices=ARMS, required=True)
    t.add_argument("--init-from", help="Checkpoint whose weights the arm starts from")
    f = commands.add_parser("forecast")
    f.add_argument("--arm", choices=ARMS, required=True)
    f.add_argument("--weights", required=True, help="The arm's EMA checkpoint")
    f.add_argument("--out", type=Path, required=True)
    f.add_argument("--steps", type=int, help="Default: the whole inference window")
    f.add_argument(
        "--ema",
        action="store_true",
        help="Take the EMA's weights from a training checkpoint (ckpt_N.pt)",
    )
    f.add_argument(
        "--state-stats", type=Path, help="CSV to log the LSTM's state to, at every call"
    )
    args, overrides = parser.parse_known_args()
    overrides = [o for o in overrides if o != "--"]
    record = {
        "command": args.command,
        "stage": getattr(args, "stage", None),
        "arm": args.arm,
        "commit": os.environ.get("CODE_COMMIT"),
    }
    logger.info("Experiment: %s", json.dumps(record))
    if args.command == "train":
        if (args.stage == "finetune") != (args.init_from is not None):
            parser.error("--init-from is required for --stage finetune, and only there")
        train(args.arm, args.init_from, overrides, config=memory.STAGES[args.stage])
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
