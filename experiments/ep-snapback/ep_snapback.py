# SPDX-FileCopyrightText: 2026 Samudra Authors
#
# SPDX-License-Identifier: Apache-2.0

"""Error-persistence labels, snap back, the multiscale loss and the band bias
penalty, as Samudra plugins.

A training rollout feeds each prediction back in as the next input. The
standard rollout, *snap back*, grades every step against the data's next state,
so from the second step on it asks the model to erase all the error it has
accumulated in one step. *Error-persistence labels* grade each later step on
the step the model takes from its own state against the step the data took.
Snap back is the built-in ``rollout`` objective, so it needs no code here.

This module registers three types, so configs pick them by name once it is
imported (``plugins: [ep_snapback]``, with this directory on ``PYTHONPATH``):

- ``objective: error_persistence``: the rollout, with error-persistence labels.
- ``loss: multiscale``: a cell loss plus block-mean error terms for every
  channel, which see the error many cells share and a cell MSE barely does.
- ``objective: band_bias``: snap back plus a penalty on each depth band's signed
  heat-content error, averaged over the whole rollout before it is squared.

The band bias penalty is an objective, not a loss, because a loss sees one step
at a time: ``loss(prediction, label, grid)``. The penalty squares the mean of
the signed errors over every step, and a sum of per-step squares is a different
quantity: E[e²] = (E e)² + Var(e), and the step-to-step jitter Var(e) would
swamp the persistent bias (E e)² it is meant to charge.

Comments marked ``Library gap`` name what Samudra should arguably provide.
"""

import logging
from collections.abc import Sequence
from typing import Annotated, Literal

import torch
import torch.nn.functional as F
from pydantic import Field, model_validator

import samudra as sam

# Library gap: ModelBatch, what every objective's loss receives, isn't in
# samudra's public namespace (nor is TrainBatchOutput, what it returns).
from samudra import ModelBatch
from samudra.config import BaseModelConfig, LossConfig, RolloutObjectiveConfig
from samudra.config_base import BaseConfig
from samudra.curriculum import TrainStage
from samudra.objective import Rollout, TrainBatchOutput, Window
from samudra.utils.loss import LossFnWithContext
from samudra.variables import VariableView

logger = logging.getLogger(__name__)


def wet_area(ctx: sam.StepContext, device: torch.device) -> torch.Tensor:
    """Each prediction channel's wet cells' areas, zero on land, float64:
    ``(1|B, channels, y, x)``, from the step's geometry, so any grid works.
    """
    area = ctx.geometry.area
    if area is None:
        raise ValueError("this grid's cell areas are unknown (see samudra.Geometry)")
    wet = ctx.label_mask.to(device=device, dtype=torch.bool)
    return torch.where(wet, area.to(device, torch.float64)[:, None], 0.0)


def error_persistent_label(
    history: torch.Tensor, data_history: torch.Tensor, label: torch.Tensor, n_var: int
) -> torch.Tensor:
    """``label`` shifted at every output step by the newest input's error.

    The error is the model's newest state minus the data's. It isn't detached,
    so the shift moves with the model's state: with an increments target the
    anchors cancel, and each step is graded only on the increment it takes.
    """
    error = history[:, -n_var:] - data_history[:, -n_var:]
    return label + error.repeat(1, label.shape[1] // n_var, 1, 1)


class LabelledRollout(Rollout):
    """The rollout objective, with error-persistence labels from the second step
    on, a band bias penalty on the whole rollout, or both.
    """

    def __init__(
        self,
        loss_fn: LossFnWithContext,
        *,
        error_persistence: bool = False,
        penalty: "BandBiasPenalty | None" = None,
        detach_every: int = 0,
        delayed_loss_estimate: bool = False,
    ) -> None:
        super().__init__(
            loss_fn,
            detach_every=detach_every,
            delayed_loss_estimate=delayed_loss_estimate,
        )
        self.error_persistence = error_persistence
        self.penalty = penalty

    @property
    def metric_names(self) -> tuple[str, ...]:  # type: ignore[override]
        """The band bias penalty and each band's rollout-mean signed error;
        none without the penalty.
        """
        if self.penalty is None:
            return ()
        return ("band_bias", *self.penalty.band_names)

    def window(self, stage: TrainStage) -> Window:
        if self.error_persistence and stage.length == 1:
            # Library gap: an objective's config can't see the run's curriculum,
            # so it can't reject error-persistence labels when no stage rolls
            # out past one step, where they do nothing.
            logger.warning(
                "Curriculum stage %d rolls out one step: error-persistence labels "
                "change nothing there",
                stage.index,
            )
        return super().window(stage)

    def loss(self, emulator: sam.Emulator, batch: ModelBatch) -> TrainBatchOutput:
        # The rollout recipe (docs/concepts/rollout-recipe.md), copied to change
        # a step's label and to add a term over the whole rollout.
        state = emulator.start(batch[0].prognostic, batch.ctx, **batch.start_inputs)
        n_var = state.history.shape[1] // emulator.input_steps
        loss_per_channel: torch.Tensor | None = None
        band_errors = []
        for index, step in enumerate(batch.steps):
            if index > 0 and self.detach_every > 0 and index % self.detach_every == 0:
                state = state.detach()
            pred, next_state = emulator.step(
                state, step.forcing, batch.ctx, **step.inputs
            )
            label = step.label
            if self.error_persistence and index > 0:
                label = error_persistent_label(
                    state.history, step.prognostic, label, n_var
                )
            step_loss = self.loss_fn(
                *emulator.loss_coordinates(state, pred, label, batch.ctx)
            )
            loss_per_channel = (
                step_loss if loss_per_channel is None else loss_per_channel + step_loss
            )
            if self.penalty is not None:
                # The penalty compares states with the data, whatever the label.
                band_errors.append(
                    self.penalty.signed_errors(pred, step.label, batch.ctx)
                )
            state = next_state

        assert loss_per_channel is not None  # A window has at least one step.
        loss = loss_per_channel.mean()
        metrics: dict[str, torch.Tensor] = {}
        if self.penalty is not None:
            penalty, mean_error = self.penalty(band_errors)
            loss = loss + penalty
            metrics["band_bias"] = penalty.detach()
            for name, error in zip(self.penalty.band_names, mean_error.detach()):
                metrics[name] = error.float()
        return TrainBatchOutput(
            loss, loss_per_channel=loss_per_channel, metrics=metrics
        )


@sam.register_objective("error_persistence")
class ErrorPersistenceConfig(RolloutObjectiveConfig):
    """The loss summed over a rollout, with error-persistence labels: from the
    second step on, each step is graded on the step it takes from the model's
    own state against the step the data took.
    """

    def build(self, loss: LossFnWithContext, data: sam.OceanData) -> LabelledRollout:
        return LabelledRollout(
            loss,
            error_persistence=True,
            detach_every=self.detach_every,
            delayed_loss_estimate=self.delayed_loss_estimate,
        )


# The multiscale loss.

Block = Literal["global"] | Annotated[int, Field(ge=1)]


def block_mean_error(
    pred: torch.Tensor, target: torch.Tensor, ctx: sam.StepContext, block: Block
) -> torch.Tensor:
    """Per channel, the mean square of block-mean errors, scaled to the cell MSE.

    The grid is cut into ``block`` × ``block`` tiles (``"global"`` is one tile
    spanning the grid; edge tiles may be smaller). A tile's error is the
    area-weighted mean of ``pred - target`` over its wet cells. Its square is
    multiplied by the tile's effective cell count, ``(Σw)² / Σw²``, so errors
    independent from cell to cell score their variance at every block size, as
    a cell MSE does, while an error shared by N cells scores N times more.
    Tiles are averaged weighted by wet area, then over the batch.
    """
    dtype = torch.promote_types(
        torch.promote_types(pred.dtype, target.dtype), torch.float32
    )
    wet = torch.broadcast_to(
        ctx.label_mask.to(device=pred.device, dtype=torch.bool), pred.shape
    )
    # The scores don't depend on the areas' scale, so they run in ``dtype``
    # relative to the largest cell.
    area = wet_area(ctx, pred.device)
    weight = torch.broadcast_to((area / area.max()).to(dtype), pred.shape)
    error = pred.to(dtype).masked_fill(~wet, 0) - target.to(dtype).masked_fill(~wet, 0)

    height, width = pred.shape[-2:]

    def tile_sum(x: torch.Tensor) -> torch.Tensor:
        if block == "global":
            return x.sum(dim=(-2, -1), keepdim=True)
        kernel = (min(block, height), min(block, width))
        return F.avg_pool2d(
            x, kernel, stride=kernel, ceil_mode=True, divisor_override=1
        )

    w_sum = tile_sum(weight)
    has_area = w_sum > 0
    w_sum = torch.where(has_area, w_sum, 0)
    tile_error = tile_sum(weight * error) / torch.where(has_area, w_sum, 1)
    effective_cells = w_sum.square() / torch.where(
        has_area, tile_sum(weight.square()), 1
    )
    score = torch.where(has_area, effective_cells * tile_error.square(), 0)
    tiny = torch.finfo(dtype).tiny
    return (score * w_sum).sum(dim=(0, 2, 3)) / w_sum.sum(dim=(0, 2, 3)).clamp_min(tiny)


class MultiscaleLoss:
    """A mean-square cell loss plus weighted block-mean error terms.

    ``legacy_mse`` averages over every cell with land as zero error, so it is
    the wet-cell MSE times the channel's wet fraction; the block terms are
    scaled by that fraction too, so cell-to-cell noise scores the cell term at
    every block size either way.
    """

    def __init__(
        self, metric: Literal["mse", "legacy_mse"], scales: dict[Block, float]
    ) -> None:
        self.cell_loss = sam.losses.from_metric(metric)
        self.land_counts_as_zero = metric == "legacy_mse"
        self.scales = scales

    def __call__(
        self, pred: torch.Tensor, target: torch.Tensor, ctx: sam.StepContext
    ) -> torch.Tensor:
        loss = self.cell_loss(pred, target, ctx)
        blocks = sum(
            weight * block_mean_error(pred, target, ctx, block)
            for block, weight in self.scales.items()
        )
        assert isinstance(blocks, torch.Tensor)
        if self.land_counts_as_zero:
            wet = ctx.label_mask.to(device=pred.device, dtype=blocks.dtype)
            blocks = blocks * wet.mean(dim=(-2, -1)).mean(dim=0)
        return loss + blocks.to(loss.dtype)


class BlockScale(BaseConfig):
    block: Block = Field(
        description="Block width in cells, or 'global' for the whole grid."
    )
    weight: float = Field(default=1.0, gt=0.0)


@sam.register_loss("multiscale")
class MultiscaleLossConfig(LossConfig):
    """A cell loss plus, for every channel, block-mean error terms."""

    metric: Literal["mse", "legacy_mse"] = Field(
        default="mse",
        description="The cell term; block terms match it only for a mean square.",
    )
    scales: list[BlockScale] = Field(min_length=1)

    @model_validator(mode="after")
    def _unique_blocks(self) -> "MultiscaleLossConfig":
        blocks = [scale.block for scale in self.scales]
        if len(set(blocks)) != len(blocks):
            raise ValueError(f"multiscale loss blocks must be unique, got {blocks}")
        return self

    def build(
        self, data: sam.OceanData, model: BaseModelConfig, device: torch.device
    ) -> MultiscaleLoss:
        # Library gap: a plugin loss can't say it is dynamically weighted, so
        # TrainConfig's check that validation_loss scoring doesn't use one would
        # miss a multiscale loss wrapped in DynamicLoss. This port leaves the
        # feature branch's `dynamic: true` out; the experiment didn't use it.
        return MultiscaleLoss(
            self.metric, {scale.block: scale.weight for scale in self.scales}
        )


# The band bias penalty.


class BandBiasPenalty:
    """A penalty on the rollout-mean, signed heat-content error per depth band.

    A band's error at one step is the sum over its cells of (prediction −
    label) × cell area × wet mask × the level's thickness inside the band, in
    physical units, divided by the whole ocean's volume: units of whole-ocean
    mean temperature, so 1 ZJ costs the same in any band. A level straddling a
    band edge is split between the bands. The penalty is
    ``weight · steps · Σ_b (mean_b / scale)²``, where ``mean_b`` averages the
    signed errors over every step and sample before squaring, as NeuralGCM's
    bias loss does (Kochkov et al. 2024, §7.4). The data loss sums over steps,
    so the factor ``steps`` keeps the two in proportion across a curriculum.

    The mean covers one micro-batch on one rank: ranks and accumulation
    micro-batches each square their own mean.
    """

    def __init__(
        self,
        *,
        channels: Sequence[int],
        std: Sequence[float],
        dz: Sequence[float],
        band_edges_m: Sequence[float],
        num_prognostic: int,
        weight: float,
        scale: float,
    ) -> None:
        if not (len(channels) == len(std) == len(dz) > 0):
            raise ValueError(
                f"need one std and thickness per level, got {len(channels)} "
                f"channels, {len(std)} stds and {len(dz)} thicknesses"
            )
        dz64 = torch.tensor(dz, dtype=torch.float64)
        top = torch.cumsum(dz64, 0) - dz64
        uppers = torch.tensor(band_edges_m, dtype=torch.float64)
        lowers = torch.cat([uppers[1:], torch.tensor([torch.inf], dtype=torch.float64)])
        # thickness[b, k]: the part of level k inside band b, in meters.
        self.thickness = (
            torch.minimum((top + dz64)[None], lowers[:, None])
            - torch.maximum(top[None], uppers[:, None])
        ).clamp_min(0)
        if bool((self.thickness.sum(dim=1) == 0).any()):
            raise ValueError(
                f"every band must overlap a level; levels reach "
                f"{float((top + dz64)[-1])} m and the band edges are {list(band_edges_m)}"
            )
        edges = [f"{edge:g}" for edge in band_edges_m] + ["bottom"]
        self.band_names = tuple(
            f"band_error_{top}_{bottom}m"
            if bottom != "bottom"
            else f"band_error_{top}m_bottom"
            for top, bottom in zip(edges, edges[1:])
        )
        self.channels = torch.tensor(list(channels), dtype=torch.long)
        self.std = torch.tensor(std, dtype=torch.float64)
        self.dz = dz64
        self.num_prognostic = num_prognostic
        self.weight = weight
        self.scale = scale

    def signed_errors(
        self, pred: torch.Tensor, target: torch.Tensor, ctx: sam.StepContext
    ) -> torch.Tensor:
        """Each sample's signed band errors at one step, ``(batch, band)``.

        ``pred`` and ``target`` are normalized states, output steps stacked
        time-major along channels; output steps are averaged. Land is ignored,
        non-finite values included.
        """
        batch, channels, height, width = pred.shape
        steps = channels // self.num_prognostic
        device = pred.device
        idx = self.channels.to(device)
        # Each cell's area where its level is wet: (1|B, step, level, y, x).
        area = wet_area(ctx, device)
        area = area.reshape(-1, steps, self.num_prognostic, height, width)[:, :, idx]
        shape = (batch, steps, self.num_prognostic, height, width)
        error = (pred.reshape(shape) - target.reshape(shape))[:, :, idx]
        # where, not a product: land's values, NaN included, never reach a sum.
        # Sums accumulate in float64: the bias is a tiny fraction of the field.
        weighted = torch.where(area > 0, error.double() * area, 0.0)
        level_error = weighted.sum(dim=(-2, -1)) * self.std.to(device)
        volume = (area.sum(dim=(-2, -1)) * self.dz.to(device)).sum(dim=-1)
        band_error = level_error @ self.thickness.to(device).T  # (batch, step, band)
        safe = volume.clamp_min(torch.finfo(torch.float64).tiny)
        return (band_error / safe[:, :, None]).mean(dim=1)

    def __call__(
        self, step_errors: Sequence[torch.Tensor]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """The penalty for a rollout, from each step's ``signed_errors``, and
        each band's rollout-mean signed error, ``(band,)``.
        """
        mean_error = torch.stack(list(step_errors)).mean(dim=(0, 1))
        steps = len(step_errors)
        penalty = self.weight * steps * ((mean_error / self.scale) ** 2).sum()
        return penalty.to(torch.float32), mean_error


@sam.register_objective("band_bias")
class BandBiasConfig(RolloutObjectiveConfig):
    """Snap back, plus a penalty on each depth band's signed heat-content error,
    averaged over the rollout before it is squared (``BandBiasPenalty``).
    """

    variable: str = Field(
        default="thetao", description="The 3-D prognostic variable penalized."
    )
    band_edges_m: list[float] = Field(
        default=[0.0, 700.0, 2000.0],
        description="Bands' upper edges in meters, from 0, increasing; the last "
        "band reaches the bottom.",
    )
    weight: float = Field(gt=0.0)
    scale: float = Field(
        default=1e-3,
        gt=0.0,
        description="Error scale in the variable's units (whole-ocean mean).",
    )

    @model_validator(mode="after")
    def _edges_increase(self) -> "BandBiasConfig":
        edges = self.band_edges_m
        if not edges or edges[0] != 0 or any(b <= a for a, b in zip(edges, edges[1:])):
            raise ValueError(f"band_edges_m must start at 0 and increase, got {edges}")
        return self

    def build(self, loss: LossFnWithContext, data: sam.OceanData) -> LabelledRollout:
        # Library gap: a batch doesn't say which source it came from, so a loss
        # in physical units can't pick that source's statistics and must refuse
        # multi-source training.
        if len(data.train_sources) != 1:
            raise ValueError(
                "the band bias penalty converts errors to physical units with "
                "one source's std, so it needs exactly one training source"
            )
        names = list(data.layout.prognostic_var_names)
        view = VariableView.of(names, steps=1)
        levels = view.levels_of(self.variable)
        if sorted(levels) != list(range(len(levels))):
            raise ValueError(
                f"the band bias penalty needs every level of {self.variable!r} from "
                f"the surface down; it has levels {levels}"
            )
        channels = [
            view.index(self.variable, depth_level=k) for k in range(len(levels))
        ]
        std = data.primary_source.statistics(names).std
        penalty = BandBiasPenalty(
            channels=channels,
            std=[float(std[c]) for c in channels],
            dz=list(data.layout.depth_thickness[: len(channels)]),
            band_edges_m=self.band_edges_m,
            num_prognostic=len(names),
            weight=self.weight,
            scale=self.scale,
        )
        return LabelledRollout(
            loss,
            penalty=penalty,
            detach_every=self.detach_every,
            delayed_loss_estimate=self.delayed_loss_estimate,
        )
