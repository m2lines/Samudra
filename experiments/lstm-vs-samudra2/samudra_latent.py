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
  control exactly, weight for weight, so the control's checkpoints load into
  it. It isn't trained; ``check`` uses it to show the split is faithful.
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
Training checkpoints each rollout step (``checkpoint_rollout_steps``), so a
rollout keeps each call's latent but not its activations.

Run inside the experiment branch's environment, from the repository root::

    python experiments/lstm-vs-samudra2/samudra_latent.py train --stage base \\
        --arm rolled -- --experiment.name=NAME ...
    python experiments/lstm-vs-samudra2/samudra_latent.py forecast --arm rolled \\
        --weights RUN/saved_nets/ema_ckpt.pt --out DIR -- --experiment.name=NAME ...
    python experiments/lstm-vs-samudra2/samudra_latent.py check \\
        --weights CONTROL/saved_nets/ema_ckpt.pt --steps 8 -- ...

``check`` forecasts with the control and with ``markov`` from the control's
weights and fails unless they agree.
"""

import argparse
import dataclasses
import importlib.util
import json
import logging
import os
from collections.abc import Callable
from pathlib import Path
from typing import Any, cast

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

import samudra as sam
from samudra.constants import Boundary, Prognostic
from samudra.emulator import Emulator, RolloutState
from samudra.models import DownLevel, MiddleStage, UNetFeatures
from samudra.models.modules.blocks import ZonallyPeriodicBilinearUpsample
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


ARMS = {"rolled": Arm(rolls=True), "markov": Arm(rolls=False)}

# Channels of the shared forcing convolution, before each level's projection.
FORCING_WIDTH = 64

STATE_STATS = ("call", "level", "rms", "absmax", "update_rms")

# What a forecast calls after each step (``Emulator.forecast``'s ``on_step``).
OnStep = Callable[[sam.ForecastStep], None]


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
        features = []
        for inject, z in zip(self.inject, latent):
            features.append(
                inject(F.adaptive_avg_pool2d(g, (z.shape[-2], z.shape[-1])))
            )
        return features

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


class SamudraLatent(Emulator):
    """The control's emulator, with its latent rolled forward instead of re-encoded.

    It holds the control's network as ``network``, so the control's weights load
    into it by the same names; the rolled arm adds ``processor``.
    """

    def __init__(self, configured: Emulator, data: Any, *, arm: Arm):
        network = configured.network
        if not isinstance(network, sam.models.Samudra):
            raise TypeError(
                f"Expected the Samudra network, got {type(network).__name__}"
            )
        super().__init__(
            network,
            out_channels=configured.out_channels,
            input_steps=configured.input_steps,
            target=configured.target,
        )
        self.rolls = arm.rolls
        if arm.rolls:
            forcing_in = configured.input_steps * len(data.layout.boundary_var_names)
            self.processor = Processor(forcing_in, network.unet)

    @property
    def net(self) -> sam.models.Samudra:
        return cast(sam.models.Samudra, self.network)

    def encode(
        self, prognostic: Prognostic, boundary: Boundary, ctx: BatchGrid
    ) -> UNetFeatures:
        """E: the downward path, then the middle block, so D reads the result."""
        unet = self.net.unet
        fts = self.net.embed(prognostic, boundary, ctx)
        with self.net.autocast():
            features = unet.encode(fts)
            middle = unet.middle.block(features.bottleneck)
        return dataclasses.replace(features, bottleneck=middle)

    def decode(self, latent: UNetFeatures) -> torch.Tensor:
        """D: the upward path and the output convolution."""
        with self.net.autocast():
            fts = self.net.unet.decode(latent)
        return self.net.head(fts)

    def start(self, history: Prognostic, ctx: BatchGrid) -> RolloutState:
        return RolloutState(history)

    def predict(
        self, state: RolloutState, forcing: Boundary, ctx: BatchGrid, **inputs: Any
    ) -> tuple[torch.Tensor, Any]:
        if inputs:
            raise TypeError(f"This emulator takes no step inputs, got {sorted(inputs)}")
        if not self.rolls or state.memory is None:
            latent = self.encode(state.history, forcing, ctx)
        else:
            latent = self.processor(state.memory, forcing)
        return self.decode(latent), (latent if self.rolls else None)


def emulator_for(arm: str, init_from: str | None = None):
    """The function ``Trainer.from_config`` calls to build this arm's emulator.

    ``init_from`` names the weights a training run starts from.
    """

    def build(configured: Emulator, data: sam.OceanData) -> Emulator:
        emulator = SamudraLatent(configured, data, arm=ARMS[arm])
        if init_from is not None:
            emulator.load_state_dict(memory.read_weights(init_from))
        n = sum(p.numel() for p in emulator.parameters())
        logger.info("Samudra 2 latent, %s arm: %.1fM parameters", arm, n / 1e6)
        return emulator

    return build


def latent_stats(rows: list[dict[str, float]]) -> OnStep:
    """A forecast's ``on_step`` that logs the rolled latent's size into ``rows``.

    Per roll and level: the new latent's RMS and largest magnitude, and the
    RMS of the roll's update. The first step encodes; each later one rolls.
    """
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
    if not ARMS[arm].rolls:
        raise ValueError("markov is the control; train the control instead")
    # The latent carries across the rollout, so keep each step's latent and
    # recompute its activations in the backward pass.
    overrides = [*overrides, "--checkpoint_rollout_steps=true"]
    trainer = sam.Trainer.from_yaml(
        config, overrides, emulator=emulator_for(arm, init_from)
    )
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

    def observe(model: Emulator) -> OnStep:
        if not cast(SamudraLatent, model).rolls:
            raise ValueError("Only the rolled arm carries a latent to log")
        return latent_stats(rows)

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


def check(weights: str, out: Path, steps: int, overrides: list[str]) -> None:
    """Forecast with the control and with markov from the same weights; fail
    unless they agree.
    """
    import xarray as xr

    memory.forecast("control", weights, out / "control", steps, overrides)
    forecast("markov", weights, out / "markov", steps, overrides)
    a = xr.open_zarr(out / "control" / "predictions.zarr")
    b = xr.open_zarr(out / "markov" / "predictions.zarr")
    worst = 0.0
    for name in a.data_vars:
        x, y = a[name].values, b[name].values
        if not np.array_equal(np.isnan(x), np.isnan(y)):
            raise AssertionError(f"{name}: the forecasts' land masks differ")
        scale = float(np.nanstd(x)) or 1.0
        error = float(np.nanmax(np.abs(x - y))) / scale
        logger.info("check %s: max |control - markov| = %.3g of its std", name, error)
        worst = max(worst, error)
    if worst > 1e-3:
        raise AssertionError(f"markov differs from the control by {worst:.3g} of a std")
    logger.info("check passed: markov reproduces the control (worst %.3g)", worst)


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
        "--state-stats",
        type=Path,
        help="CSV to log the latent's size to, at every call",
    )
    c = commands.add_parser("check")
    c.add_argument("--weights", required=True, help="The control's EMA checkpoint")
    c.add_argument("--out", type=Path, required=True)
    c.add_argument("--steps", type=int, default=8)
    args, overrides = parser.parse_known_args()
    overrides = [o for o in overrides if o != "--"]
    record = {
        "command": args.command,
        "stage": getattr(args, "stage", None),
        "arm": getattr(args, "arm", None),
        "commit": os.environ.get("CODE_COMMIT"),
    }
    logger.info("Experiment: %s", json.dumps(record))
    if args.command == "train":
        if (args.stage == "finetune") != (args.init_from is not None):
            parser.error("--init-from is required for --stage finetune, and only there")
        train(args.arm, args.init_from, overrides, config=memory.STAGES[args.stage])
    elif args.command == "forecast":
        forecast(
            args.arm,
            args.weights,
            args.out,
            args.steps,
            overrides,
            ema=args.ema,
            state_stats=args.state_stats,
        )
    else:
        check(args.weights, args.out, args.steps, overrides)


if __name__ == "__main__":
    main()
