# SPDX-FileCopyrightText: 2026 Samudra Authors
#
# SPDX-License-Identifier: Apache-2.0

r"""A conditional diffusion Samudra, written as a Samudra plugin.

The network denoises the next step's increment, given the input history and
forcing; the emulator samples an increment with a few Heun steps at every call
and adds it to the newest state. Importing this module registers three types,
which a config picks by name:

- ``model: {type: samudra_diffusion}``: the stock Samudra U-Net as an EDM
  denoiser (Karras et al. 2022). It takes the noisy increment as extra input
  channels, and every normalization layer is modulated by an embedding of the
  noise level. Its emulator's ``predict`` runs the sampler, so ``forecast``,
  rollout validation and ``samudra eval`` all sample.
- ``objective: {type: denoising}``: the one-step EDM denoising loss at random
  noise levels, through the configured loss (``loss: mse`` gives EDM's
  weighted L2 over wet cells).
- ``callbacks: [{type: denoising_validation}]``: the denoising loss on the
  validation set at fixed noise levels, a cheap view of what training
  optimizes, beside the stock validation, which samples.

Train with ``samudra train`` and this directory on ``PYTHONPATH`` (the configs
list ``plugins: [diffusion]``). Running this file scores a checkpoint as an
ensemble on the validation year::

    python diffusion.py configs/eval.yaml --members 8 --steps 72 \
        --model=@configs/models/diffusion.yaml --ckpt_path=RUN/saved_nets/ema_ckpt.pt

Comments marked ``Library gap:`` name what Samudra could provide instead.
See README.md for the method and the arms.
"""

import argparse
import contextlib
import csv
import logging
import math
import re
from collections import OrderedDict
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path
from typing import Any

import pandas as pd
import torch
import torch.utils.checkpoint
from pydantic import Field, model_validator
from torch import nn

import samudra as sam
from samudra.backend import init_eval_backend
from samudra.callbacks import Callback, EpochEnd
from samudra.config import CallbackConfig, EvalConfig, ObjectiveConfig, SamudraConfig
from samudra.constants import GridSize
from samudra.curriculum import TrainStage
from samudra.datasets import ModelBatch
from samudra.emulator import migrate_checkpoint
from samudra.losses import LossFnWithContext
from samudra.objective import TrainBatchOutput, Window
from samudra.utils.ctx import BatchGrid
from samudra.utils.distributed import is_main_process

logger = logging.getLogger(__name__)

# --- EDM: preconditioning, noise levels, and the sampler -----------------------


def edm_coefficients(
    sigma: torch.Tensor, sigma_data: float
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """EDM's preconditioning for noise levels ``sigma`` (any shape).

    The denoiser is ``D(x; sigma) = c_skip x + c_out F(c_in x, c_noise)``,
    with ``F`` the network. ``c_in`` gives ``F`` a unit-variance input and
    ``c_skip``, ``c_out`` a unit-variance target at every noise level, for
    data of standard deviation ``sigma_data``. At ``sigma = 0``, ``c_skip`` is
    exactly 1 and ``c_out`` exactly 0, so ``D`` returns its input. ``c_noise``
    is ``ln(sigma) / 4``, floored so that ``sigma = 0`` stays finite.
    """
    total = sigma.square() + sigma_data**2
    c_skip = sigma_data**2 / total
    c_out = sigma * sigma_data / total.sqrt()
    c_in = total.rsqrt()
    c_noise = sigma.clamp_min(1e-20).log() / 4
    return c_skip, c_out, c_in, c_noise


def karras_sigmas(
    steps: int, sigma_min: float, sigma_max: float, rho: float
) -> list[float]:
    """The ``steps`` noise levels of EDM's sampler, largest first, then 0.

    ``sigma_i = (sigma_max^(1/rho) + i/(N-1) (sigma_min^(1/rho) -
    sigma_max^(1/rho)))^rho``: spaced densely near ``sigma_min``, where the
    fine structure is decided. One step goes from ``sigma_max`` straight to 0.
    """
    if steps < 1:
        raise ValueError(f"the sampler needs at least one step, got {steps}")
    if not 0 < sigma_min < sigma_max:
        raise ValueError(
            f"need 0 < sigma_min < sigma_max, got {sigma_min}, {sigma_max}"
        )
    if steps == 1:
        return [sigma_max, 0.0]
    hi, lo = sigma_max ** (1 / rho), sigma_min ** (1 / rho)
    levels = [(hi + i / (steps - 1) * (lo - hi)) ** rho for i in range(steps)]
    levels[-1] = sigma_min  # Exactly, not to rounding.
    return [*levels, 0.0]


def heun_sample(
    denoise: Callable[[torch.Tensor, float], torch.Tensor],
    x: torch.Tensor,
    sigmas: Sequence[float],
) -> torch.Tensor:
    """Integrate EDM's probability-flow ODE from ``x`` at ``sigmas[0]`` to 0.

    EDM's deterministic sampler (Algorithm 1): an Euler step along
    ``dx/dsigma = (x - D(x; sigma)) / sigma``, corrected by the slope at its
    end (Heun's method), except on the last step to ``sigma = 0``, which is
    plain Euler and so returns ``D`` at the last noise level. ``N`` levels cost
    ``2N - 1`` denoiser calls. ``x`` is the initial noise times ``sigmas[0]``.
    """
    for sigma, sigma_next in zip(sigmas[:-1], sigmas[1:]):
        slope = (x - denoise(x, sigma)) / sigma
        x_next = x + (sigma_next - sigma) * slope
        if sigma_next > 0:
            slope_next = (x_next - denoise(x_next, sigma_next)) / sigma_next
            x_next = x + (sigma_next - sigma) * (slope + slope_next) / 2
        x = x_next
    return x


# --- Noise-level conditioning ----------------------------------------------------


class NoiseLevelContext:
    """The noise-level embedding of the network call under way, shared by its norms.

    Library gap: a U-Net calls each block with its features only, so per-call
    conditioning (the noise level here; ensemble noise or a date elsewhere)
    can't be passed down. The denoiser sets it here around the U-Net call,
    and every conditioned norm reads it. Outside that call it is unset, and
    reading it raises rather than returning a stale embedding.
    """

    def __init__(self) -> None:
        self._embedding: torch.Tensor | None = None

    @contextlib.contextmanager
    def use(self, embedding: torch.Tensor) -> Iterator[None]:
        if self._embedding is not None:
            raise RuntimeError("a noise-level embedding is already in use")
        self._embedding = embedding
        try:
            yield
        finally:
            self._embedding = None

    def get(self, batch: int) -> torch.Tensor:
        if self._embedding is None:
            raise RuntimeError(
                "a noise-level norm ran outside its denoiser's forward, with no "
                "embedding set (activation checkpointing that replays single "
                "blocks does this; see checkpoint_unet)"
            )
        if self._embedding.shape[0] != batch:
            raise ValueError(f"embedding batch {self._embedding.shape[0]} != {batch}")
        return self._embedding


class NoiseLevelNorm(nn.Module):
    """A norm, then a per-channel scale and shift from the noise-level embedding.

    ``(1 + gamma) * norm(x) + beta``, with ``[gamma, beta]`` a linear map of
    the embedding: EDM's adaptive normalization. The map starts at zero, so the
    layer starts as the norm it wraps.
    """

    def __init__(
        self, norm: nn.Module, channels: int, width: int, context: NoiseLevelContext
    ) -> None:
        super().__init__()
        self.norm = norm
        self.film = nn.Linear(width, 2 * channels)
        nn.init.zeros_(self.film.weight)
        nn.init.zeros_(self.film.bias)
        self.context = context

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        embedding = self.context.get(x.shape[0])
        gamma, beta = self.film(embedding).to(x.dtype)[:, :, None, None].chunk(2, 1)
        return (1 + gamma) * self.norm(x) + beta


def condition_norms(unet: nn.Module, width: int, context: NoiseLevelContext) -> int:
    """Wrap every InstanceNorm in ``unet``'s ConvNeXt blocks; returns how many.

    Library gap: ``norm=`` takes a factory only when blocks are built by hand.
    A config's ``core_block.norm`` is a name, so a U-Net built from config gets
    its norms replaced after building.
    """
    wrapped = 0
    for block in unet.modules():
        if not isinstance(block, sam.models.ConvNeXtBlock):
            continue
        for index, layer in enumerate(block.convblock):
            if isinstance(layer, nn.InstanceNorm2d):
                block.convblock[index] = NoiseLevelNorm(
                    layer, layer.num_features, width, context
                )
                wrapped += 1
    return wrapped


class NoiseLevelEmbedding(nn.Module):
    """``c_noise`` per sample to a vector: sinusoidal features, then a small MLP,
    as EDM's networks embed it.
    """

    def __init__(self, width: int) -> None:
        super().__init__()
        if width < 4 or width % 2:
            raise ValueError(f"the embedding width must be even and >= 4, got {width}")
        half = width // 2
        self.frequencies: torch.Tensor
        # Frequencies from 1 down to 1/10000, as EDM's positional embedding.
        self.register_buffer(
            "frequencies",
            (1 / 10_000) ** (torch.arange(half) / (half - 1)),
            persistent=False,
        )
        self.mlp = nn.Sequential(
            nn.Linear(width, width), nn.SiLU(), nn.Linear(width, width), nn.SiLU()
        )

    def forward(self, c_noise: torch.Tensor) -> torch.Tensor:
        angles = c_noise[:, None].float() * self.frequencies[None]
        return self.mlp(torch.cat((angles.cos(), angles.sin()), dim=1))


# --- The denoiser and the emulator ------------------------------------------------


class Denoiser(nn.Module):
    """Samudra's network as an EDM denoiser of the next increment.

    ``forward(history, forcing, ctx, noisy=x, sigma=s)`` is ``D(x; s)``, the
    denoised estimate of the clean increment, zero on land. The U-Net's input
    is the history, the scaled noisy increment and the forcing, stacked by
    channel; the noise level reaches it through every norm.
    """

    def __init__(
        self,
        samudra: sam.models.Samudra,
        *,
        sigma_data: float,
        embedding_width: int,
        checkpoint_unet: bool,
    ) -> None:
        super().__init__()
        self.samudra = samudra
        self.sigma_data = sigma_data
        self.checkpoint_unet = checkpoint_unet
        self.embedding = NoiseLevelEmbedding(embedding_width)
        self.context = NoiseLevelContext()
        if condition_norms(samudra.unet, embedding_width, self.context) == 0:
            raise ValueError(
                "the U-Net has no InstanceNorm layers to condition on the noise "
                "level; set unet.core_block.norm to instance"
            )

    def network_output(
        self,
        history: torch.Tensor,
        forcing: torch.Tensor,
        ctx: BatchGrid,
        *,
        noisy: torch.Tensor,
        sigma: torch.Tensor,
    ) -> torch.Tensor:
        """``F(c_in x, c_noise)``, the raw network output; ``sigma`` is per sample."""
        _, _, c_in, c_noise = edm_coefficients(sigma.view(-1, 1, 1, 1), self.sigma_data)
        fts = self.samudra.embed(
            torch.cat((history, c_in * noisy), dim=1), forcing, ctx
        )
        embedding = self.embedding(c_noise.flatten())
        with self.samudra.autocast():
            if self.checkpoint_unet and torch.is_grad_enabled():
                # Library gap: the U-Net's own checkpointing replays each block
                # with its features only, after the embedding is unset.
                # Checkpoint the whole call instead, with the embedding as an
                # input, so the recomputation sees the same noise level.
                fts = torch.utils.checkpoint.checkpoint(
                    self._unet, fts, embedding, use_reentrant=False
                )
            else:
                fts = self._unet(fts, embedding)
        return self.samudra.head(fts)

    def _unet(self, fts: torch.Tensor, embedding: torch.Tensor) -> torch.Tensor:
        with self.context.use(embedding):
            return self.samudra.unet(fts)

    def forward(
        self,
        history: torch.Tensor,
        forcing: torch.Tensor,
        ctx: BatchGrid,
        *,
        noisy: torch.Tensor,
        sigma: torch.Tensor,
    ) -> torch.Tensor:
        c_skip, c_out, _, _ = edm_coefficients(sigma.view(-1, 1, 1, 1), self.sigma_data)
        output = self.network_output(history, forcing, ctx, noisy=noisy, sigma=sigma)
        denoised = c_skip * noisy + c_out * output
        return torch.where(ctx.label_mask, denoised, 0.0)


class DiffusionEmulator(sam.Emulator):
    """An emulator whose every step samples the next increment with Heun's method.

    ``predict`` starts from Gaussian noise, zero on land, and integrates the
    probability-flow ODE in ``sampling_steps`` steps (``2 * steps - 1``
    denoiser calls); ``step`` then adds the sample to the newest state through
    the target, as for any emulator. ``noise=`` passes the initial noise
    explicitly. ``set_seed(seed)`` makes the draws reproducible; with no seed
    they come from PyTorch's global generator, which training seeds.
    """

    def __init__(
        self,
        network: Denoiser,
        *,
        sampling_steps: int,
        sigma_min: float,
        sigma_max: float,
        rho: float,
        **kwargs: Any,
    ) -> None:
        super().__init__(network, **kwargs)
        self.sigmas = karras_sigmas(sampling_steps, sigma_min, sigma_max, rho)
        # Library gap: step and forecast take no generator or seed, so
        # reproducible samples need a generator the emulator owns.
        self.generator: torch.Generator | None = None

    def set_seed(self, seed: int | None) -> None:
        """Draw noise from a generator seeded with ``seed`` (None: the global one)."""
        if seed is None:
            self.generator = None
        else:
            self.generator = torch.Generator(self.device).manual_seed(seed)

    def predict(self, state, forcing, ctx, **inputs):
        history = state.history
        noise = inputs.pop("noise", None)
        if noise is None:
            b, _, h, w = history.shape
            noise = torch.randn(
                (b, self.out_channels, h, w),
                generator=self.generator,
                device=history.device,
                dtype=torch.float32,
            )
        # Land starts at zero and stays there: the denoiser zeroes it, so each
        # update to it is zero. step's mask, after predict, would be too late
        # for the intermediate states the denoiser sees.
        start = torch.where(ctx.label_mask, noise, 0.0) * self.sigmas[0]

        def denoise(x: torch.Tensor, sigma: float) -> torch.Tensor:
            levels = torch.full((x.shape[0],), sigma, device=x.device)
            return self.network(history, forcing, ctx, noisy=x, sigma=levels, **inputs)

        return heun_sample(denoise, start, self.sigmas), state.memory


@sam.register_model("samudra_diffusion")
class DiffusionSamudraConfig(SamudraConfig):
    """Samudra as an EDM denoiser of the next increment, sampled at every step."""

    sigma_data: float = Field(
        default=1.0,
        gt=0,
        description=(
            "The standard deviation of the clean target. Increments scaled by "
            "their RMS (target.scale: increment_rms) have about 1 by construction."
        ),
    )
    sigma_min: float = Field(
        default=0.002, gt=0, description="The sampler's last level."
    )
    sigma_max: float = Field(
        default=80.0, gt=0, description="The sampler's first level."
    )
    rho: float = Field(default=7.0, gt=0, description="The schedule's curvature.")
    sampling_steps: int = Field(
        default=18,
        ge=1,
        description=(
            "Noise levels of the Heun sampler; each call of the emulator costs "
            "2 * sampling_steps - 1 denoiser calls. An inference setting: change "
            "it at evaluation without retraining."
        ),
    )
    embedding_width: int = Field(
        default=64, ge=4, description="Width of the noise-level embedding (even)."
    )
    checkpoint_unet: bool = Field(
        default=True,
        description=(
            "Recompute each U-Net call in the backward pass, with its noise "
            "level, rather than keeping its activations. It replaces "
            "`checkpointing`, which this model can't use."
        ),
    )

    @model_validator(mode="after")
    def _check(self) -> "DiffusionSamudraConfig":
        if self.checkpointing is not None:
            raise ValueError(
                "samudra_diffusion can't use checkpointing: it recomputes single "
                "blocks after the call's noise level is gone. Set checkpointing: "
                "null and keep checkpoint_unet: true to save memory"
            )
        if self.unet.core_block.norm != "instance":
            raise ValueError(
                "samudra_diffusion needs unet.core_block.norm: instance. Batch "
                "norm would mix samples at different noise levels in training, "
                "and its running statistics would average over noise levels"
            )
        if self.sigma_min >= self.sigma_max:
            raise ValueError("sigma_min must be below sigma_max")
        return self

    def build_network(  # type: ignore[override]
        self,
        prog_channels: int,
        boundary_channels: int,
        out_channels: int,
        input_steps: int,
        grid_sizes: list[GridSize],
    ) -> Denoiser:
        # The U-Net also reads the noisy increment: out_channels more inputs.
        samudra = super().build_network(
            prog_channels + out_channels,
            boundary_channels,
            out_channels,
            input_steps,
            grid_sizes,
        )
        return Denoiser(
            samudra,
            sigma_data=self.sigma_data,
            embedding_width=self.embedding_width,
            checkpoint_unet=self.checkpoint_unet,
        )

    def build(self, data: sam.OceanData) -> DiffusionEmulator:
        # Library gap: a model config can't choose the emulator class; the
        # stock build wraps build_network's network in a plain Emulator. So
        # this builds that one and moves its parts into the diffusion emulator.
        stock = super().build(data)
        network = stock.network
        assert isinstance(network, Denoiser)
        return DiffusionEmulator(
            network,
            sampling_steps=self.sampling_steps,
            sigma_min=self.sigma_min,
            sigma_max=self.sigma_max,
            rho=self.rho,
            out_channels=stock.out_channels,
            input_steps=stock.input_steps,
            target=stock.target,
        )


# --- The denoising objective -------------------------------------------------------


class Denoising:
    """EDM's denoising loss for one step, at a random noise level per sample.

    The clean target is the label in the target's coordinates (the scaled
    increment, for ``Increments``). Noise levels are log-normal,
    ``ln sigma ~ N(p_mean, p_std^2)``. EDM weights the squared error of ``D``
    by ``lambda(sigma) = 1 / c_out^2``, which equals the unweighted error of
    the network output ``F`` against its effective target
    ``(x0 - c_skip x) / c_out``. The configured loss compares those two, so
    ``loss: mse`` is EDM's loss over wet cells.
    """

    def __init__(self, loss_fn: LossFnWithContext, *, p_mean: float, p_std: float):
        self.loss_fn = loss_fn
        self.p_mean = p_mean
        self.p_std = p_std

    def window(self, stage: TrainStage) -> Window:
        # Library gap: the objective learns the rollout length only here, when
        # training starts, so a config with steps > 1 passes validation.
        if stage.length != 1:
            raise ValueError(
                f"the denoising objective trains one step; set steps: 1, got "
                f"{stage.length}"
            )
        return Window(steps=1)

    def loss(self, emulator: sam.Emulator, batch: ModelBatch) -> TrainBatchOutput:
        x0 = self.clean_target(emulator, batch)
        b = x0.shape[0]
        sigma = (torch.randn(b, device=x0.device) * self.p_std + self.p_mean).exp()
        per_channel = self.denoising_loss(
            emulator, batch, sigma, torch.randn_like(x0), x0
        )
        return TrainBatchOutput(per_channel.mean(), per_channel)

    @staticmethod
    def clean_target(emulator: sam.Emulator, batch: ModelBatch) -> torch.Tensor:
        first = batch[0]
        x0 = emulator.target.encode(first.prognostic, first.label)
        return x0.masked_fill(~batch.ctx.label_mask, 0.0)

    def denoising_loss(
        self,
        emulator: sam.Emulator,
        batch: ModelBatch,
        sigma: torch.Tensor,
        noise: torch.Tensor,
        x0: torch.Tensor,
    ) -> torch.Tensor:
        """The per-channel loss at noise levels ``sigma`` (per sample) and ``noise``."""
        # Library gap: an emulator has one forward path, predict, which here
        # samples. Training calls the denoiser directly, so this objective
        # knows the emulator's network type and keyword inputs.
        denoiser = emulator.network
        if not isinstance(denoiser, Denoiser):
            raise TypeError(
                f"objective denoising needs model type samudra_diffusion, got a "
                f"{type(denoiser).__name__} network"
            )
        first, ctx = batch[0], batch.ctx
        noisy = torch.where(ctx.label_mask, x0 + sigma.view(-1, 1, 1, 1) * noise, 0.0)
        output = denoiser.network_output(
            first.prognostic, first.forcing, ctx, noisy=noisy, sigma=sigma
        )
        c_skip, c_out, _, _ = edm_coefficients(
            sigma.view(-1, 1, 1, 1), denoiser.sigma_data
        )
        # Library gap: losses reduce over the batch, so a per-sample weight
        # such as lambda(sigma) can't be applied to their result. EDM's
        # effective-target form has unit weight, so it needs none.
        return self.loss_fn(output, (x0 - c_skip * noisy) / c_out, ctx)


@sam.register_objective("denoising")
class DenoisingObjectiveConfig(ObjectiveConfig):
    """EDM's one-step denoising loss at log-normal noise levels."""

    p_mean: float = Field(default=-1.2, description="Mean of ln(sigma) in training.")
    p_std: float = Field(default=1.2, gt=0, description="Std of ln(sigma) in training.")

    def build(self, loss: LossFnWithContext, data: sam.OceanData) -> Denoising:
        return Denoising(loss, p_mean=self.p_mean, p_std=self.p_std)


# --- Validating what training optimizes ----------------------------------------------


class DenoisingValidation(Callback):
    """After each epoch, the denoising loss on the validation set at fixed noise
    levels, with fixed noise, under the evaluation weights.

    It costs one denoiser call per level and batch, where the stock one-step
    validation runs the whole sampler. Library gap: a config's callbacks run
    after the checkpoint and the W&B logger at the end of an epoch, so metrics
    added here reach neither; and validation_score can't name them. So this
    logs them and appends them to a CSV in the run's output directory.
    """

    def __init__(self, sigmas: Sequence[float], seed: int, path: Path) -> None:
        self.sigmas = list(sigmas)
        self.seed = seed
        self.path = path

    def on_epoch_end(self, trainer: Any, end: EpochEnd) -> None:
        objective = trainer.objective
        if not isinstance(objective, Denoising):
            raise TypeError("denoising_validation needs objective: denoising")
        totals = torch.zeros(len(self.sigmas), device=trainer.device)
        batches = 0
        generator = torch.Generator(trainer.device).manual_seed(self.seed)
        trainer.model.eval()
        with torch.no_grad(), trainer.eval_weights():
            for batch in trainer.val_loader:
                x0 = objective.clean_target(trainer.model, batch)
                noise = torch.randn(
                    x0.shape, generator=generator, device=x0.device, dtype=x0.dtype
                )
                for index, level in enumerate(self.sigmas):
                    sigma = torch.full((x0.shape[0],), level, device=x0.device)
                    loss = objective.denoising_loss(
                        trainer.model, batch, sigma, noise, x0
                    )
                    totals[index] += loss.mean()
                batches += 1
        if not is_main_process() or batches == 0:
            return
        row = {"epoch": end.epoch}
        for level, total in zip(self.sigmas, (totals / batches).tolist()):
            row[f"sigma_{level:g}"] = total
            logger.info(f"Denoising validation loss at sigma {level:g}: {total:.4f}")
        new = not self.path.exists()
        with open(self.path, "a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(row))
            if new:
                writer.writeheader()
            writer.writerow(row)


@sam.register_callback("denoising_validation")
class DenoisingValidationConfig(CallbackConfig):
    """The validation denoising loss at fixed noise levels, after each epoch."""

    sigmas: list[float] = Field(
        default=[0.1, 1.0, 10.0], description="Noise levels to score."
    )
    seed: int = Field(default=0, description="Seed of the fixed noise.")

    def build(self, data: sam.OceanData, output_dir: Path) -> DenoisingValidation:
        return DenoisingValidation(
            self.sigmas, self.seed, output_dir / "denoising_validation.csv"
        )


# --- Ensemble evaluation --------------------------------------------------------------


def area_mean(
    values: torch.Tensor, area: torch.Tensor, wet: torch.Tensor
) -> torch.Tensor:
    """Per-channel mean of ``values`` (batch, channel, lat, lon) over ocean
    cells, each weighted by its area. Land is filled before weighting.
    """
    wet = torch.broadcast_to(wet.to(values.device, torch.bool), values.shape)
    weights = area.to(values.device, values.dtype) * wet
    total = (values.masked_fill(~wet, 0) * weights).sum(dim=(0, 2, 3))
    return total / weights.sum(dim=(0, 2, 3)).clamp_min(torch.finfo(values.dtype).tiny)


def fair_crps(
    members: torch.Tensor, label: torch.Tensor, area: torch.Tensor, wet: torch.Tensor
) -> torch.Tensor:
    """Per-channel fair CRPS (Ferro 2014) of ``members`` (batch, M, channel,
    lat, lon), area-weighted over ocean; one member scores its absolute error.

    ``(1/M) sum_i |x_i - y| - 1/(M(M-1)) sum_{i<j} |x_i - x_j|``.
    """
    land = ~torch.broadcast_to(wet.to(label.device, torch.bool), label.shape)
    label = label.float().masked_fill(land, 0)
    members = members.float().masked_fill(land[:, None], 0)
    m = members.shape[1]
    skill = (members - label[:, None]).abs().mean(dim=1)
    if m == 1:
        return area_mean(skill, area, wet)
    # sum_{i<j} |x_i - x_j| = sum_k (2k - M + 1) x_(k), over the sorted members.
    rank = torch.arange(m, device=members.device, dtype=members.dtype)
    weights = (2 * rank - m + 1).view(1, m, 1, 1, 1)
    pairwise = (weights * members.sort(dim=1).values).sum(dim=1)
    return area_mean(skill - pairwise / (m * (m - 1)), area, wet)


def ensemble_scores(
    emulator: sam.Emulator,
    data: sam.OceanData,
    *,
    members: int,
    steps: int,
    seed: int,
) -> pd.DataFrame:
    """Score an ensemble forecast through the validation split, per lead and channel.

    ``members`` members start from the split's first state and run ``steps``
    model calls, each from its own samples. Scores are in normalized units,
    area-weighted over ocean: ``mse`` is the ensemble mean's squared error,
    ``variance`` the members' unbiased variance (zero for one member), and
    ``crps`` the fair CRPS. ``lead`` counts stored time steps.
    """
    # Library gap: forecast() and `samudra eval` run one trajectory: no
    # members, no seeds, and no ensemble metrics. This repeats forecast's loop
    # over the validation rollout, with the members as the batch.
    if not isinstance(emulator, DiffusionEmulator) and members != 1:
        raise ValueError(f"{type(emulator).__name__} is deterministic: use members=1")
    dataset = data.validation_rollout()
    if not 1 <= steps <= len(dataset):
        raise ValueError(f"steps must be in [1, {len(dataset)}], got {steps}")
    device = emulator.device
    dataset.to(device)
    if isinstance(emulator, DiffusionEmulator):
        emulator.set_seed(seed)
    area = data.validation_source.spherical_area_weights.to(device)
    names = data.layout.prognostic_var_names
    wet = dataset.ctx.label_mask

    rows = []
    modes = [(module, module.training) for module in emulator.modules()]
    emulator.eval()
    try:
        with torch.no_grad():
            history = dataset[0][0].to(device).repeat(members, 1, 1, 1)
            state = emulator.start(history, dataset.ctx)
            for step in range(steps):
                forcing = dataset.get_boundary(step).to(device).repeat(members, 1, 1, 1)
                inputs = dataset.step_inputs(step, emulator.inputs)
                prediction, state = emulator.step(
                    state,
                    forcing,
                    dataset.ctx,
                    **{k: v.to(device).repeat(members, 1) for k, v in inputs.items()},
                )
                label = dataset.inference_target(step).to(device)
                mean = prediction.mean(dim=0, keepdim=True)
                mse = area_mean((mean - label).square(), area, wet)
                variance = (
                    area_mean(prediction.var(dim=0, keepdim=True), area, wet)
                    if members > 1
                    else torch.zeros_like(mse)
                )
                crps = fair_crps(prediction[None], label, area, wet)
                for channel in range(mse.shape[0]):
                    rows.append(
                        {
                            "lead": step * data.output_steps
                            + channel // len(names)
                            + 1,
                            "channel": names[channel % len(names)],
                            "mse": mse[channel].item(),
                            "variance": variance[channel].item(),
                            "crps": crps[channel].item(),
                        }
                    )
    finally:
        for module, training in modes:
            module.training = training
    return pd.DataFrame(rows)


def summarize(scores: pd.DataFrame, members: int) -> pd.DataFrame:
    """Per variable, over its levels and every lead: the ensemble mean's RMSE,
    the spread, the spread/skill ratio and the CRPS.

    The ratio is sqrt((M + 1) / M) * spread / RMSE, 1 in expectation for a
    reliable ensemble of M members (Fortin et al. 2014).
    """
    variable = scores["channel"].map(lambda name: re.sub(r"_\d+$", "", name))
    grouped = scores.groupby(variable)
    table = pd.DataFrame(
        {
            "rmse": grouped["mse"].mean() ** 0.5,
            "spread": grouped["variance"].mean() ** 0.5,
            "crps": grouped["crps"].mean(),
        }
    )
    correction = math.sqrt((members + 1) / members) if members > 1 else math.nan
    table["spread_skill"] = correction * table["spread"] / table["rmse"]
    return table


def load_weights(emulator: sam.Emulator, path: str, device: torch.device) -> None:
    """Load a training checkpoint's model weights (the EMA's, in ema_ckpt.pt)."""
    # Library gap: there is no public way to load an emulator's weights from
    # a checkpoint; this repeats Eval.load_checkpoint.
    checkpoint = migrate_checkpoint(
        torch.load(path, map_location=device, weights_only=False)
    )
    state = OrderedDict(
        (key.removeprefix("module."), value)
        for key, value in checkpoint["model"].items()
    )
    emulator.load_state_dict(state)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Score a checkpoint as an ensemble forecast through the validation "
            "split. Other options (--model, --ckpt_path, --model.sampling_steps, "
            "...) override the eval config."
        )
    )
    parser.add_argument("config", help="an eval config, e.g. configs/eval.yaml")
    parser.add_argument("--members", type=int, default=8)
    parser.add_argument("--steps", type=int, default=72, help="model calls")
    parser.add_argument(
        "--seed", type=int, default=None, help="default: experiment.rand_seed"
    )
    args, overrides = parser.parse_known_args(argv)
    logging.basicConfig(level=logging.INFO)

    cfg = EvalConfig.from_yaml_and_cli([args.config, *overrides])
    if cfg.ckpt_path is None:
        raise ValueError("set --ckpt_path to the checkpoint to score")
    cfg.prepare_output_dirs()
    device = init_eval_backend(cfg.backend)
    data = cfg.data.build(cfg.experiment.resolved_data_root, include_inference=False)
    emulator = cfg.model.build(data).to(device)
    load_weights(emulator, cfg.ckpt_path, device)

    seed = cfg.experiment.rand_seed if args.seed is None else args.seed
    scores = ensemble_scores(
        emulator, data, members=args.members, steps=args.steps, seed=seed
    )
    path = cfg.experiment.output_dir / f"ensemble_scores_m{args.members}.csv"
    scores.to_csv(path, index=False)
    logger.info("Wrote %s", path)
    print(summarize(scores, args.members).to_string(float_format="{:.4f}".format))


if __name__ == "__main__":
    main()
