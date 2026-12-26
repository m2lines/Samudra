# SPDX-FileCopyrightText: 2026 Samudra Authors
#
# SPDX-License-Identifier: Apache-2.0

r"""Samudra 2 with autoregression across latents: one change from the control.

Q2's latent arms changed three things at once: the rollout, LSTM memory, and a
new encoder and decoder. This script changes only the rollout. It splits the
control's own U-Net (Samudra 2's ConvNeXt U-Net with the residual 2→1 head)
into an encoder E, its downward path to the bottleneck, and a decoder D, its
upward path. Samudra 2's call is then ``D(E(x, forcing))``. The latent is
everything D reads: the bottleneck and the skip features at each of the four
levels, ``z = (s_0, s_1, s_2, s_3, m)``.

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
from pathlib import Path
from typing import Any, cast

import numpy as np
import torch
import torch.nn.functional as F
import torch.utils.checkpoint
from torch import nn

import samudra as sam
from samudra.constants import Boundary, Prognostic
from samudra.emulator import Emulator, RolloutState
from samudra.models.modules.blocks import (
    BilinearUpsample,
    ConvNeXtBlock,
    CoreBlock,
    TransposedConvUpsample,
    ZonallyPeriodicBilinearUpsample,
)
from samudra.models.modules.unet_backbone import UNetBackbone
from samudra.models.samudra import Samudra
from samudra.utils.ctx import BatchGrid
from samudra.utils.device import autocast

logger = logging.getLogger(__name__)

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("memory", HERE / "memory.py")
assert _spec is not None and _spec.loader is not None
memory = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(memory)

UPSAMPLERS = (BilinearUpsample, TransposedConvUpsample, ZonallyPeriodicBilinearUpsample)


@dataclasses.dataclass(frozen=True)
class Arm:
    rolls: bool  # Whether the latent rolls forward, or is re-encoded every call.


ARMS = {"rolled": Arm(rolls=True), "markov": Arm(rolls=False)}

# Channels of the shared forcing convolution, before each level's projection.
FORCING_WIDTH = 64

STATE_STATS = ("call", "level", "rms", "absmax", "update_rms")


def _pad_to(x: torch.Tensor, shape: torch.Size) -> torch.Tensor:
    """Zero-pad ``x`` to ``shape``'s grid, as the U-Net pads an upsampled map."""
    pads = np.array(shape[-2:]) - np.array(x.shape[-2:])
    return F.pad(
        x, [pads[1] // 2, pads[1] - pads[1] // 2, pads[0] // 2, pads[0] - pads[0] // 2]
    )


class Split:
    """The control's network as an encoder and a decoder, sharing its modules.

    ``decode(encode(...))`` computes what ``Samudra.forward`` does, layer for
    layer: ``UNetBackbone.forward``'s down path, middle block, and up path with
    its skip connections, then the output convolution.
    """

    def __init__(self, network: Samudra) -> None:
        if not isinstance(network, Samudra):
            raise TypeError(
                f"Expected the Samudra network, got {type(network).__name__}"
            )
        unet = network.unet
        if any(isinstance(layer, nn.Conv2d) for layer in unet.layers):
            raise ValueError("UNetBackbone pads bare Conv2d layers; this split doesn't")
        self.network = network
        self.unet: UNetBackbone = unet
        self.levels = unet.num_steps
        self.down = list(unet.layers[: 2 * self.levels])
        self.middle = unet.layers[2 * self.levels]
        self.up = list(unet.layers[2 * self.levels + 1 :])

    def encode(
        self, prognostic: Prognostic, boundary: Boundary, ctx: BatchGrid
    ) -> list[torch.Tensor]:
        """The latent: each level's skip features, finest first, then the bottleneck."""
        net = self.network
        fts = torch.cat((prognostic, boundary), dim=1)
        with autocast(enabled=net.use_bfloat16, dtype=torch.bfloat16):
            if net.positional_params is not None:
                pos = net.positional_params.unsqueeze(0).expand(
                    fts.shape[0], -1, -1, -1
                )
                fts = torch.cat([fts, pos], dim=1)
            if net.add_3d_coordinates is not None:
                fts = net.add_3d_coordinates(fts, ctx.input_resolution_cpu)
            latent = []
            for layer in self.down:
                fts = layer(fts)
                if isinstance(layer, CoreBlock):
                    latent.append(fts)
            latent.append(self.middle(fts))
        return latent

    def decode(self, latent: list[torch.Tensor]) -> torch.Tensor:
        """The network's output, from a latent ``encode``'s shape."""
        net = self.network
        skips = latent[:-1]
        fts = latent[-1]
        with autocast(enabled=net.use_bfloat16, dtype=torch.bfloat16):
            for layer in self.up:
                fts = layer(fts)
                if isinstance(layer, UPSAMPLERS):
                    skip = skips.pop()
                    fts = _pad_to(fts, skip.shape) + self.unet.drop_path(skip)
            fts = F.pad(fts, (net.N_pad, net.N_pad, 0, 0), mode=net.pad)
            fts = F.pad(fts, (0, 0, net.N_pad, net.N_pad), mode="constant")
        assert not skips
        return net.decoder(fts.to(torch.float32))


def _identity_at_start(block: ConvNeXtBlock) -> ConvNeXtBlock:
    """Zero the last layer of the block's branch, so ``block(x) == x`` until it trains."""
    if block.in_channels != block.out_channels:
        raise ValueError("Only a same-width block adds its input back")
    last = block.convblock[-1]
    assert isinstance(last, nn.Conv2d)
    nn.init.zeros_(last.weight)
    if last.bias is not None:
        nn.init.zeros_(last.bias)
    return block


class Processor(nn.Module):
    """Rolls the whole latent forward one call, coarse to fine, given the forcing."""

    def __init__(self, forcing_in: int, config: Any) -> None:
        super().__init__()
        unet_cfg = config.unet
        widths = [*unet_cfg.ch_width, unet_cfg.ch_width[-1]]
        dilations = [*unet_cfg.dilation, unet_cfg.dilation[-1]]
        create_block = unet_cfg.core_block.build()
        self.pad = config.pad
        self.forcing = nn.Conv2d(forcing_in, FORCING_WIDTH, 3)
        self.inject = nn.ModuleList(nn.Conv2d(FORCING_WIDTH, w, 1) for w in widths)
        self.blocks = nn.ModuleList(
            _identity_at_start(
                create_block(
                    in_channels=w,
                    out_channels=w,
                    dilation=d,
                    n_layers=1,
                    pad=config.pad,
                    checkpoint_simple=False,
                )
            )
            for w, d in zip(widths, dilations)
        )
        self.context = nn.ModuleList(
            nn.Conv2d(coarse, fine, 1) for fine, coarse in zip(widths[:-1], widths[1:])
        )
        self.records: list[dict[str, float]] | None = None
        self.calls = 0

    def _forcing(
        self, boundary: Boundary, latent: list[torch.Tensor]
    ) -> list[torch.Tensor]:
        g = F.pad(boundary, (1, 1, 0, 0), mode=self.pad)
        g = F.gelu(self.forcing(F.pad(g, (0, 0, 1, 1), mode="constant")))
        features = []
        for inject, z in zip(self.inject, latent):
            features.append(
                inject(F.adaptive_avg_pool2d(g, (z.shape[-2], z.shape[-1])))
            )
        return features

    def forward(
        self, latent: list[torch.Tensor], boundary: Boundary
    ) -> list[torch.Tensor]:
        forcing = self._forcing(boundary, latent)
        new: list[torch.Tensor] = [torch.empty(0)] * len(latent)
        for level in reversed(range(len(latent))):
            z = latent[level]
            x = z + forcing[level]
            if level < len(latent) - 1:
                coarse = _upsample(new[level + 1])
                x = x + self.context[level](_pad_to(coarse, z.shape))
            # The block returns x + branch(x); the update is the branch alone.
            new[level] = z + (self.blocks[level](x) - x)
        if self.records is not None:
            self._record(latent, new)
        return new

    @torch.no_grad()
    def _record(self, old: list[torch.Tensor], new: list[torch.Tensor]) -> None:
        assert self.records is not None
        for level, (a, b) in enumerate(zip(old, new)):
            self.records.append(
                {
                    "call": self.calls,
                    "level": level,
                    "rms": b.float().pow(2).mean().sqrt().item(),
                    "absmax": b.float().abs().max().item(),
                    "update_rms": (b - a).float().pow(2).mean().sqrt().item(),
                }
            )
        self.calls += 1


def _upsample(x: torch.Tensor) -> torch.Tensor:
    """Bilinear upsampling by 2, periodic in longitude, as the U-Net's upsampler."""
    padded = F.pad(x, (1, 1, 0, 0), mode="circular")
    up = F.interpolate(padded, scale_factor=2, mode="bilinear", align_corners=False)
    return up[..., 2:-2]


class SamudraLatent(Emulator):
    """The control's emulator, with its latent rolled forward instead of re-encoded.

    It holds the control's network as ``network``, so the control's weights load
    into it by the same names; the rolled arm adds ``processor``.
    """

    def __init__(self, configured: Emulator, data: Any, *, arm: Arm, config: Any):
        super().__init__(
            configured.network,
            out_channels=configured.out_channels,
            input_steps=configured.input_steps,
            target=configured.target,
        )
        self.split = Split(cast(Samudra, self.network))
        self.rolls = arm.rolls
        if arm.rolls:
            forcing_in = configured.input_steps * len(data.layout.boundary_var_names)
            self.processor = Processor(forcing_in, config)

    def start(self, history: Prognostic, ctx: BatchGrid) -> RolloutState:
        if self.rolls:
            self.processor.calls = 0
        return RolloutState(history)

    def predict(
        self, state: RolloutState, forcing: Boundary, ctx: BatchGrid, **inputs: Any
    ) -> tuple[torch.Tensor, Any]:
        if inputs:
            raise TypeError(f"This emulator takes no step inputs, got {sorted(inputs)}")
        if not self.rolls or state.memory is None:
            latent = self._run(self.split.encode, state.history, forcing, ctx)
        else:
            latent = self._run(self._roll, forcing, *state.memory)
        output = self._run(self._decode, *latent)
        return output, (list(latent) if self.rolls else None)

    def _roll(self, forcing: Boundary, *latent: torch.Tensor) -> list[torch.Tensor]:
        return self.processor(list(latent), forcing)

    def _decode(self, *latent: torch.Tensor) -> torch.Tensor:
        return self.split.decode(list(latent))

    def _run(self, fn: Any, *args: Any) -> Any:
        """``fn(*args)``, recomputed in the backward pass when training, so a
        rollout keeps each call's latent but not its activations.
        """
        if self.training and torch.is_grad_enabled():
            return torch.utils.checkpoint.checkpoint(fn, *args, use_reentrant=False)
        return fn(*args)


class Log(list):
    """State records that a copy of the emulator (a forecast deep-copies it)
    still appends to.
    """

    def __deepcopy__(self, memo: Any) -> "Log":
        return self


def emulator_for(arm: str, init_from: str | None, config: Path, *, ema: bool = False):
    """The function ``Trainer.from_config`` calls to build this arm's emulator."""
    from samudra.config import TrainConfig

    model_config = TrainConfig.from_yaml_and_cli([str(config)]).model

    def build(configured: Emulator, data: sam.OceanData) -> Emulator:
        emulator = SamudraLatent(configured, data, arm=ARMS[arm], config=model_config)
        if init_from is not None:
            emulator.load_state_dict(memory.read_weights(init_from, ema=ema))
        n = sum(p.numel() for p in emulator.parameters())
        logger.info("Samudra 2 latent, %s arm: %.1fM parameters", arm, n / 1e6)
        return emulator

    return build


def train(arm: str, init_from: str | None, overrides: list[str], config: Path) -> None:
    if not ARMS[arm].rolls:
        raise ValueError("markov is the control; train the control instead")
    trainer = sam.Trainer.from_yaml(
        config, overrides, emulator=emulator_for(arm, init_from, config)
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
    def observe(model: nn.Module) -> list[dict[str, float]]:
        emulator = cast(SamudraLatent, model)
        if not emulator.rolls:
            raise ValueError("Only the rolled arm carries a latent to log")
        emulator.processor.records = Log()
        return emulator.processor.records

    rows = memory.run_forecast(
        emulator_for(arm, weights, config, ema=ema),
        out,
        steps,
        overrides,
        config,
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
