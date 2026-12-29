# SPDX-FileCopyrightText: 2026 Samudra Authors
#
# SPDX-License-Identifier: Apache-2.0

r"""A probabilistic Samudra trained with the CRPS, written as a Samudra plugin.

Importing this module registers three types, which a config picks by name:

- ``model: {type: samudra_crps}``: the stock Samudra U-Net with every
  normalization layer modulated by a noise field. The emulator draws fresh
  noise for every member at every step, so each call is a sample.
- ``loss: {type: crps}``: the area-weighted, almost-fair CRPS over ocean cells.
- ``objective: {type: crps_ensemble, members: M}``: rolls out ``M`` members
  per sample from the same initial state, each from its own predictions, and
  sums the CRPS of the ensemble over the rollout's steps.

Train with ``samudra train`` and this directory on ``PYTHONPATH`` (the configs
list ``plugins: [crps]``). Running this file evaluates a checkpoint as an
ensemble on the validation year::

    python crps.py configs/eval.yaml --members 8 --steps 36 \
        --model=@configs/models/crps.yaml --ckpt_path=RUN/saved_nets/ema_ckpt.pt

Comments marked ``Library gap:`` name what Samudra could provide instead.
See README.md for the method and the arms.
"""

import argparse
import contextlib
import logging
import math
import re
from collections import OrderedDict
from collections.abc import Iterator, Sequence
from typing import Any

import pandas as pd
import torch
import torch.nn.functional as F
import torch.utils.checkpoint
from pydantic import Field, model_validator
from torch import nn

import samudra as sam
from samudra.backend import init_eval_backend
from samudra.config import (
    BaseModelConfig,
    EvalConfig,
    LossConfig,
    ObjectiveConfig,
    SamudraConfig,
)
from samudra.constants import GridSize
from samudra.curriculum import TrainStage
from samudra.datasets import ModelBatch
from samudra.emulator import migrate_checkpoint
from samudra.objective import TrainBatchOutput, Window
from samudra.utils.ctx import BatchGrid

logger = logging.getLogger(__name__)

# --- The fair CRPS ------------------------------------------------------------


def area_mean(
    values: torch.Tensor, area: torch.Tensor, wet: torch.Tensor
) -> torch.Tensor:
    """Per-channel mean of ``values`` (batch, channel, lat, lon) over ocean
    cells, each weighted by its area; an all-land channel gives zero.

    Land is filled before weighting, so non-finite land values can't leak in.
    """
    wet = torch.broadcast_to(wet.to(values.device, torch.bool), values.shape)
    weights = area.to(values.device, values.dtype) * wet
    total = (values.masked_fill(~wet, 0) * weights).sum(dim=(0, 2, 3))
    return total / weights.sum(dim=(0, 2, 3)).clamp_min(torch.finfo(values.dtype).tiny)


def fair_crps(
    members: torch.Tensor,
    label: torch.Tensor,
    area: torch.Tensor,
    wet: torch.Tensor,
    alpha: float = 1.0,
) -> torch.Tensor:
    """Per-channel almost-fair CRPS of an ensemble, area-weighted over ocean.

    ``members`` is (batch, M, channel, lat, lon) and ``label`` (batch,
    channel, lat, lon). At each cell the score is the skill minus the spread::

        (1/M) sum_i |x_i - y|  -  c(M, alpha) sum_{i<j} |x_i - x_j|

    with ``c = alpha / (M (M-1)) + (1 - alpha) / M**2``: the fair (unbiased)
    estimator at ``alpha = 1``, the empirical distribution's CRPS at
    ``alpha = 0``. One member has no spread term: its score is its absolute
    error, the CRPS of a point forecast.
    """
    if members.ndim != 5 or members.shape[2:] != label.shape[1:]:
        raise ValueError(
            f"members must be (batch, M, *label.shape[1:]) for a label of shape "
            f"{tuple(label.shape)}, got {tuple(members.shape)}"
        )
    if not 0.0 <= alpha <= 1.0:
        raise ValueError(f"alpha must be in [0, 1], got {alpha}")
    dtype = torch.promote_types(members.dtype, torch.float32)
    # Zero land first, so a non-finite land value reaches neither the score
    # nor its gradient.
    land = ~torch.broadcast_to(wet.to(label.device, torch.bool), label.shape)
    label = label.to(dtype).masked_fill(land, 0)
    members = members.to(dtype).masked_fill(land[:, None], 0)
    m = members.shape[1]
    skill = (members - label[:, None]).abs().mean(dim=1)
    if m == 1:
        return area_mean(skill, area, wet)
    # sum_{i<j} |x_i - x_j| = sum_k (2k - M + 1) x_(k), over the sorted members.
    rank = torch.arange(m, device=members.device, dtype=dtype)
    weights = (2 * rank - m + 1).view(1, m, 1, 1, 1)
    pairwise = (weights * members.sort(dim=1).values).sum(dim=1)
    spread = (alpha / (m * (m - 1)) + (1 - alpha) / m**2) * pairwise
    return area_mean(skill - spread, area, wet)


class CRPS:
    """The ``crps`` loss: an ensemble's almost-fair CRPS, area-weighted.

    ``ensemble(members, label, ctx)`` scores an ensemble; the objective calls
    it. ``self(prediction, label, ctx)`` scores a single prediction, the CRPS
    of a point forecast (its absolute error): one-step validation calls the
    loss that way.
    """

    # Library gap: a loss is ``(prediction, label, ctx) -> per channel``, with
    # no ensemble axis, and the trainer calls the configured loss itself for
    # one-step validation with one prediction. So an ensemble loss has two
    # entry points, and only an objective that knows to call ``ensemble`` uses
    # the second.

    def __init__(self, area: torch.Tensor, alpha: float) -> None:
        self.area = area
        self.alpha = alpha

    def ensemble(
        self, members: torch.Tensor, label: torch.Tensor, ctx: BatchGrid
    ) -> torch.Tensor:
        return fair_crps(members, label, self.area, ctx.label_mask, self.alpha)

    def __call__(
        self, pred: torch.Tensor, target: torch.Tensor, ctx: BatchGrid
    ) -> torch.Tensor:
        return self.ensemble(pred[:, None], target, ctx)


@sam.register_loss("crps")
class CRPSLossConfig(LossConfig):
    """The almost-fair CRPS of an ensemble, area-weighted over ocean cells."""

    alpha: float = Field(
        default=0.95,
        ge=0.0,
        le=1.0,
        description=(
            "1 is the fair CRPS. Below 1 it adds a small penalty on spread, "
            "which removes the fair score's flat directions with few members "
            "(AIFS-CRPS uses 0.95)."
        ),
    )

    def build(
        self, data: sam.OceanData, model: BaseModelConfig, device: torch.device
    ) -> CRPS:
        if len(data.train_sources) != 1:
            raise ValueError("the crps loss weights one grid: use one data source")
        # Library gap: the batch context carries the wet mask but no cell
        # areas, and the library's losses aren't area-weighted. The only area
        # weights on offer are cos(latitude) from 1-D axes, which assumes a
        # rectilinear grid.
        area = data.primary_source.spherical_area_weights.to(device)
        return CRPS(area, self.alpha)


# --- Noise-conditioned normalization -------------------------------------------


class NoiseContext:
    """The noise field of the network call under way, shared by its norms.

    Library gap: a U-Net calls each block with its features only, so per-call
    conditioning (noise here; a flow time or a date elsewhere) can't be passed
    down. The network sets it here around the U-Net call, and every
    conditioned norm reads it. Outside that call it is unset, and reading it
    raises rather than returning a stale field.
    """

    def __init__(self) -> None:
        self._noise: torch.Tensor | None = None

    @contextlib.contextmanager
    def use(self, noise: torch.Tensor) -> Iterator[None]:
        if self._noise is not None:
            raise RuntimeError("a noise field is already in use")
        self._noise = noise
        try:
            yield
        finally:
            self._noise = None

    def at(self, size: Sequence[int], batch: int) -> torch.Tensor:
        """The noise averaged onto a ``size`` grid, rescaled to unit variance.

        Averaging k independent unit normals gives variance 1/k, so the
        average is multiplied by sqrt(k). Coarse levels see the average of the
        noise the fine levels see, so the scales are consistent.
        """
        if self._noise is None:
            raise RuntimeError(
                "a noise-conditioned norm ran outside its network's forward, "
                "with no noise set (activation checkpointing that replays "
                "single blocks does this; see checkpoint_unet)"
            )
        noise = self._noise
        if noise.shape[0] != batch:
            raise ValueError(f"noise batch {noise.shape[0]} != features {batch}")
        h, w = size
        k = noise.shape[-2] * noise.shape[-1] / (h * w)
        return F.adaptive_avg_pool2d(noise, (h, w)) * math.sqrt(k)


class NoiseConditionedNorm(nn.Module):
    """A norm, then a per-cell scale and shift from the noise field.

    ``(1 + gamma) * norm(x) + beta``, where ``gamma`` and ``beta`` are a 1x1
    convolution of the noise at ``x``'s grid. The convolution starts at zero,
    so the layer starts as the norm it wraps.
    """

    def __init__(
        self, norm: nn.Module, channels: int, noise_channels: int, context: NoiseContext
    ) -> None:
        super().__init__()
        self.norm = norm
        self.film = nn.Conv2d(noise_channels, 2 * channels, kernel_size=1)
        for parameter in self.film.parameters():
            nn.init.zeros_(parameter)
        self.context = context

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        noise = self.context.at(x.shape[-2:], x.shape[0])
        gamma, beta = self.film(noise.to(x.dtype)).chunk(2, dim=1)
        return (1 + gamma) * self.norm(x) + beta


def condition_norms(unet: nn.Module, noise_channels: int, context: NoiseContext) -> int:
    """Wrap every norm in ``unet``'s ConvNeXt blocks with the noise; returns
    how many it wrapped.

    Library gap: ``norm=`` takes a factory (a function of the channel count)
    only when building blocks by hand. A config's ``core_block.norm`` is a
    name, so a U-Net built from config gets its norms replaced after building.
    """
    wrapped = 0
    blocks = [m for m in unet.modules() if isinstance(m, sam.models.ConvNeXtBlock)]
    for block in blocks:
        for index, layer in enumerate(block.convblock):
            if isinstance(layer, nn.GroupNorm):
                channels = layer.num_channels
            elif isinstance(layer, (nn.BatchNorm2d, nn.InstanceNorm2d)):
                channels = layer.num_features
            else:
                continue
            block.convblock[index] = NoiseConditionedNorm(
                layer, channels, noise_channels, context
            )
            wrapped += 1
    return wrapped


class NoisySamudra(nn.Module):
    """Samudra's network, its U-Net's norms conditioned on a noise field.

    ``forward(prognostic, boundary, ctx, noise=...)`` takes the noise, ``(batch,
    noise_channels, lat, lon)``, as a keyword input; the emulator draws it.
    """

    def __init__(
        self, samudra: sam.models.Samudra, noise_channels: int, checkpoint_unet: bool
    ) -> None:
        super().__init__()
        self.samudra = samudra
        self.noise_channels = noise_channels
        self.checkpoint_unet = checkpoint_unet
        self.context = NoiseContext()
        if condition_norms(samudra.unet, noise_channels, self.context) == 0:
            raise ValueError(
                "the U-Net has no normalization layers to condition on noise; "
                "set unet.core_block.norm to batch or instance"
            )

    def forward(
        self,
        prognostic: torch.Tensor,
        boundary: torch.Tensor,
        ctx: BatchGrid,
        *,
        noise: torch.Tensor,
    ) -> torch.Tensor:
        fts = self.samudra.embed(prognostic, boundary, ctx)
        with self.samudra.autocast():
            if self.checkpoint_unet and torch.is_grad_enabled():
                # Library gap: the U-Net's own checkpointing replays each block
                # with its features only, after the noise is unset. Checkpoint
                # the whole call instead, with the noise as an input, so the
                # recomputation sees the same noise.
                fts = torch.utils.checkpoint.checkpoint(
                    self._unet, fts, noise, use_reentrant=False
                )
            else:
                fts = self._unet(fts, noise)
        return self.samudra.head(fts)

    def _unet(self, fts: torch.Tensor, noise: torch.Tensor) -> torch.Tensor:
        with self.context.use(noise):
            return self.samudra.unet(fts)


class EnsembleEmulator(sam.Emulator):
    """An emulator whose every step is a sample: it draws fresh noise per call.

    Members are rows of the batch: a batch of ``B * M`` rows advances ``M``
    members of ``B`` samples, each with its own noise. ``noise=`` passes a
    field explicitly instead. ``set_noise_seed(seed)`` makes the draws
    reproducible; with no seed they come from PyTorch's global generator,
    which training seeds.
    """

    def __init__(self, network: NoisySamudra, **kwargs: Any) -> None:
        super().__init__(network, **kwargs)
        self.noise_channels = network.noise_channels
        # Library gap: step and forecast take no generator or seed, so
        # reproducible members need a generator the emulator owns.
        self.generator: torch.Generator | None = None

    def set_noise_seed(self, seed: int | None) -> None:
        """Draw noise from a generator seeded with ``seed`` (None: the global one)."""
        if seed is None:
            self.generator = None
        else:
            self.generator = torch.Generator(self.device).manual_seed(seed)

    def predict(self, state, forcing, ctx, **inputs):
        noise = inputs.pop("noise", None)
        if noise is None:
            b, _, h, w = state.history.shape
            noise = torch.randn(
                (b, self.noise_channels, h, w),
                generator=self.generator,
                device=state.history.device,
                dtype=state.history.dtype,
            )
        output = self.network(state.history, forcing, ctx, noise=noise, **inputs)
        return output, state.memory


@sam.register_model("samudra_crps")
class CRPSSamudraConfig(SamudraConfig):
    """Samudra with noise-conditioned norms, which samples a member per call."""

    noise_channels: int = Field(
        default=4, ge=1, description="Channels of the noise field drawn per call."
    )
    checkpoint_unet: bool = Field(
        default=True,
        description=(
            "Recompute each U-Net call in the backward pass, with its noise, "
            "rather than keeping its activations. It replaces `checkpointing`, "
            "which this model can't use."
        ),
    )

    @model_validator(mode="after")
    def _no_block_checkpointing(self) -> "CRPSSamudraConfig":
        if self.checkpointing is not None:
            raise ValueError(
                "samudra_crps can't use checkpointing: it recomputes single "
                "blocks after the call's noise is gone. Set checkpointing: null "
                "and keep checkpoint_unet: true to save memory"
            )
        return self

    def build_network(  # type: ignore[override]
        self,
        prog_channels: int,
        boundary_channels: int,
        out_channels: int,
        input_steps: int,
        grid_sizes: list[GridSize],
    ) -> NoisySamudra:
        samudra = super().build_network(
            prog_channels, boundary_channels, out_channels, input_steps, grid_sizes
        )
        return NoisySamudra(samudra, self.noise_channels, self.checkpoint_unet)

    def build(self, data: sam.OceanData) -> EnsembleEmulator:
        # Library gap: a model config can't choose the emulator class; the
        # stock build wraps build_network's network in a plain Emulator. So
        # this builds that one and moves its parts into the ensemble emulator.
        stock = super().build(data)
        network = stock.network
        assert isinstance(network, NoisySamudra)
        return EnsembleEmulator(
            network,
            out_channels=stock.out_channels,
            input_steps=stock.input_steps,
            target=stock.target,
        )


# --- The ensemble objective ---------------------------------------------------


class EnsembleRollout:
    """Roll out ``members`` members per sample and sum their CRPS over steps.

    Every member starts from the sample's history and then feeds back its own
    predictions; each step draws fresh noise for every member. ``detach_every``
    cuts the gradient through the rollout state, as ``Rollout``'s does.
    """

    def __init__(self, loss: CRPS, *, members: int, detach_every: int = 0) -> None:
        if members < 2:
            raise ValueError(f"an ensemble needs at least 2 members, got {members}")
        self.crps = loss
        self.members = members
        self.detach_every = detach_every

    def window(self, stage: TrainStage) -> Window:
        return Window(steps=stage.length)

    def loss(self, emulator: sam.Emulator, batch: ModelBatch) -> TrainBatchOutput:
        def expand(x: torch.Tensor) -> torch.Tensor:
            return x.repeat_interleave(self.members, dim=0)

        per_step = []
        state = emulator.start(expand(batch[0].prognostic), batch.ctx)
        for index, step in enumerate(batch.steps):
            if index > 0 and self.detach_every and index % self.detach_every == 0:
                state = state.detach()
            inputs = {name: expand(value) for name, value in step.inputs.items()}
            prediction, state = emulator.step(
                state, expand(step.forcing), batch.ctx, **inputs
            )
            # Score in the target's coordinates, relative to the true history:
            # it is the same for every member, so all members share one label.
            # For one trajectory this equals what Rollout compares.
            members, labels = emulator.loss_coordinates(
                expand(step.prognostic), prediction, expand(step.label)
            )
            members = members.unflatten(0, (-1, self.members))
            label = labels.unflatten(0, (-1, self.members))[:, 0]
            per_step.append(self.crps.ensemble(members, label, batch.ctx))
        total = torch.stack(per_step).sum(dim=0)
        return TrainBatchOutput(total.mean(), total)


@sam.register_objective("crps_ensemble")
class EnsembleObjectiveConfig(ObjectiveConfig):
    """The CRPS of ``members`` free-running members, summed over the rollout."""

    members: int = Field(default=2, ge=2, description="Members per sample.")
    detach_every: int = Field(
        default=0, ge=0, description="Detach the rollout every this many steps."
    )

    def build(self, loss, data: sam.OceanData) -> EnsembleRollout:
        # Library gap: an objective gets the configured loss as an opaque
        # callable. One that needs a kind of loss can only check its type.
        if not isinstance(loss, CRPS):
            raise TypeError(
                f"objective crps_ensemble needs `loss: crps`, got {type(loss).__name__}"
            )
        return EnsembleRollout(
            loss, members=self.members, detach_every=self.detach_every
        )


# --- Ensemble evaluation ---------------------------------------------------------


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
    model calls. Scores are in normalized units, area-weighted over ocean:
    ``mse`` is the ensemble mean's squared error, ``variance`` the members'
    unbiased variance (zero for one member), and ``crps`` the fair CRPS (the
    absolute error for one member). ``lead`` counts stored time steps.
    """
    # Library gap: forecast() and `samudra eval` run one trajectory: no
    # members, no seeds, and no ensemble metrics. This repeats forecast's loop
    # over the validation rollout, with the members as the batch.
    if not isinstance(emulator, EnsembleEmulator) and members != 1:
        raise ValueError(f"{type(emulator).__name__} is deterministic: use members=1")
    dataset = data.validation_rollout()
    if not 1 <= steps <= len(dataset):
        raise ValueError(f"steps must be in [1, {len(dataset)}], got {steps}")
    device = emulator.device
    dataset.to(device)
    if isinstance(emulator, EnsembleEmulator):
        emulator.set_noise_seed(seed)
    area = data.validation_source.spherical_area_weights.to(device)
    names = data.layout.prognostic_var_names
    out_steps = data.output_steps

    rows = []
    modes = [(module, module.training) for module in emulator.modules()]
    emulator.eval()
    try:
        with torch.no_grad():
            history = dataset[0][0].to(device).repeat(members, 1, 1, 1)
            state = emulator.start(history, dataset.ctx)
            for step in range(steps):
                forcing = dataset.get_boundary(step).to(device)
                inputs = dataset.step_inputs(step, emulator.inputs)
                prediction, state = emulator.step(
                    state,
                    forcing.repeat(members, 1, 1, 1),
                    dataset.ctx,
                    **{k: v.to(device).repeat(members, 1) for k, v in inputs.items()},
                )
                label = dataset.inference_target(step).to(device)
                wet = dataset.ctx.label_mask
                mean = prediction.mean(dim=0, keepdim=True)
                mse = area_mean((mean - label).square(), area, wet)
                variance = (
                    area_mean(prediction.var(dim=0, keepdim=True), area, wet)
                    if members > 1
                    else torch.zeros_like(mse)
                )
                crps = fair_crps(prediction[None], label, area, wet, alpha=1.0)
                for channel in range(mse.shape[0]):
                    rows.append(
                        {
                            "lead": step * out_steps + channel // len(names) + 1,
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

    The ratio is sqrt((M + 1) / M) * spread / RMSE, which is 1 in expectation
    for a reliable ensemble of M members (Fortin et al. 2014).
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
            "split. Other options (--model, --ckpt_path, ...) override the "
            "eval config."
        )
    )
    parser.add_argument("config", help="an eval config, e.g. configs/eval.yaml")
    parser.add_argument("--members", type=int, default=8)
    parser.add_argument("--steps", type=int, default=36, help="model calls")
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
