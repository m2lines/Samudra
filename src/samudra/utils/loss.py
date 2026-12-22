# SPDX-FileCopyrightText: 2026 Samudra Authors
#
# SPDX-License-Identifier: Apache-2.0

from collections.abc import Callable
from typing import Literal, Protocol, assert_never

import torch
import torch.nn.functional as F
from jaxtyping import Float

from samudra.utils.ctx import BatchGrid

LossFn = Callable[[torch.Tensor, torch.Tensor], torch.Tensor]


class LossFnWithContext(Protocol):
    def __call__(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        ctx: BatchGrid,
    ) -> torch.Tensor: ...


LossMetric = Literal[
    "mse",
    "legacy_mse",
    "mae",
    "mse_mae",
    "mse_diff_weighted",
]


def loss_fn_from_metric(metric: LossMetric) -> LossFnWithContext:
    match metric:
        case "mse":
            return wet_cell_mse
        case "legacy_mse":
            loss_fn: LossFn = decomposed_mse
        case "mae":
            loss_fn = decomposed_mae
        case "mse_mae":
            loss_fn = decomposed_mse_mae
        case "mse_diff_weighted":
            loss_fn = decomposed_mse_diff_weighted
        case _:
            assert_never(metric)

    def loss_fn_with_ctx(
        pred: torch.Tensor,
        target: torch.Tensor,
        ctx: BatchGrid,
    ) -> torch.Tensor:
        wet = ctx.label_mask.to(device=pred.device)
        pred = pred * wet
        target = target * wet
        return loss_fn(pred, target)

    return loss_fn_with_ctx


def wet_cell_mse(
    pred: torch.Tensor, target: torch.Tensor, ctx: BatchGrid
) -> torch.Tensor:
    """Per-channel MSE over wet batch/grid entries, with no cell-area weighting.

    All-dry channels return zero with zero gradients. Mask before subtraction
    so nonfinite land values cannot contaminate the loss or its gradients.
    Accumulate low-precision inputs in float32 to avoid overflowing cell counts
    or squared-error sums on large grids.
    """
    wet = torch.broadcast_to(
        ctx.label_mask.to(device=pred.device, dtype=torch.bool), pred.shape
    )
    dtype = torch.promote_types(
        torch.promote_types(pred.dtype, target.dtype), torch.float32
    )
    error = pred.to(dtype).masked_fill(~wet, 0) - target.to(dtype).masked_fill(~wet, 0)
    count = wet.sum(dim=(0, 2, 3)).clamp_min(1)
    return error.square().sum(dim=(0, 2, 3)) / count


def decomposed_mse(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Unmasked per-channel MSE; legacy_mse uses this after zeroing land."""
    return F.mse_loss(pred, target, reduction="none").mean(dim=(0, 2, 3))


def decomposed_mae(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Standard MAE loss (l1) computed per channel."""
    return F.l1_loss(pred, target, reduction="none").mean(dim=(0, 2, 3))


# TODO(alxmrs): This used to assume that hist=1; it may need to be fixed in the future.
def decomposed_mse_diff_weighted(
    pred: torch.Tensor, target: torch.Tensor
) -> torch.Tensor:
    """MSE loss with weighted differences."""
    # Compute standard MSE
    mse = F.mse_loss(pred, target, reduction="none")

    # Weight the differences more heavily
    diff_weight = 2.0  # Adjustable weight factor
    diff_mse = (
        F.mse_loss(
            pred[:, 1:] - pred[:, :-1], target[:, 1:] - target[:, :-1], reduction="none"
        )
        * diff_weight
    )

    # Combine losses
    combined_loss = torch.cat([mse[:, :1], diff_mse], dim=1)
    return combined_loss.mean(dim=(0, 2, 3))


def decomposed_mse_scaled(
    pred: torch.Tensor, target: torch.Tensor, scaling: torch.Tensor
) -> torch.Tensor:
    """MSE loss with scaled residuals."""
    scaled_pred = pred * scaling.view(1, -1, 1, 1)
    scaled_target = target * scaling.view(1, -1, 1, 1)
    return F.mse_loss(scaled_pred, scaled_target, reduction="none").mean(dim=(0, 2, 3))


def decomposed_mse_mae(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Combined MSE and MAE loss."""
    mse = F.mse_loss(pred, target, reduction="none")
    mae = F.l1_loss(pred, target, reduction="none")
    combined = (mse + mae) / 2
    return combined.mean(dim=(0, 2, 3))


def _spatial_gradients(
    tensor: torch.Tensor, *, pad_mode: str
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute forward differences along y and x axes with configurable x padding."""
    grad_y = tensor[:, :, 1:, :] - tensor[:, :, :-1, :]
    grad_y = F.pad(grad_y, (0, 0, 0, 1), mode="constant")

    padded_x = F.pad(tensor, (0, 1, 0, 0), mode=pad_mode)
    grad_x = padded_x[:, :, :, 1:] - padded_x[:, :, :, :-1]

    return grad_y, grad_x


def gradient_l1_loss(
    pred: torch.Tensor, target: torch.Tensor, pad_mode: str
) -> torch.Tensor:
    """L1 loss on spatial gradients, averaged per channel."""
    pred_grad_y, pred_grad_x = _spatial_gradients(pred, pad_mode=pad_mode)
    target_grad_y, target_grad_x = _spatial_gradients(target, pad_mode=pad_mode)

    grad_loss_y = F.l1_loss(pred_grad_y, target_grad_y, reduction="none")
    grad_loss_x = F.l1_loss(pred_grad_x, target_grad_x, reduction="none")

    grad_loss = (grad_loss_y.mean(dim=(0, 2, 3)) + grad_loss_x.mean(dim=(0, 2, 3))) / 2
    return grad_loss


def decomposed_mae_gradient_weighted(
    pred: torch.Tensor,
    target: torch.Tensor,
    gradient_weight: float,
    pad_mode: str = "constant",
) -> torch.Tensor:
    """MAE loss with spatial gradient matching penalty."""
    mae_per_channel = decomposed_mae(pred, target)
    grad_loss = gradient_l1_loss(pred, target, pad_mode)
    return mae_per_channel + gradient_weight * grad_loss


class DynamicLoss:
    """A loss function that scales each channel to contribute equally to the loss.

    This uses a rolling estimate of the loss of each channel to scale each
    channel's loss, discouraging the model from focusing on only a few channels.

    See: https://openathena.slack.com/archives/C08CYM42DT3/p1752275713570969
    """

    N_WINDOW = 25
    """Rolling window size to average over. (~number of steps)"""

    def __init__(
        self,
        loss_fn: LossFnWithContext,
        *,
        limit: float | None,
        device: torch.device,
        num_channels: int,
    ):
        self.loss_fn = loss_fn
        self._device = device
        self._per_channel_scale: Float[torch.Tensor, " var"] = torch.ones(
            num_channels, device=self._device
        )
        self._limit = limit

    def __call__(
        self,
        pred: Float[torch.Tensor, "batch hist*var lat lon"],
        target: Float[torch.Tensor, "batch hist*var lat lon"],
        ctx: BatchGrid,
    ) -> Float[torch.Tensor, " hist*var"]:
        loss_with_history_channels: Float[torch.Tensor, " hist*var"] = self.loss_fn(
            pred, target, ctx
        )
        # Channels are time-major: (hist+1) * var.
        scaled_loss_including_history_dimension: Float[torch.Tensor, "hist var"] = (
            loss_with_history_channels.reshape(-1, self._per_channel_scale.shape[0])
            * self._per_channel_scale
        )
        return scaled_loss_including_history_dimension.reshape(-1)

    def update(
        self,
        loss_per_channel: Float[torch.Tensor, " hist*var"],
    ) -> None:
        """Given the unscaled per-channel loss, update the per-channel scale."""
        # Local import is needed to prevent a circular import error.
        from samudra.utils.distributed import all_reduce_mean, get_world_size

        loss = loss_per_channel.detach()
        loss = torch.where(loss == 0, 1e-8, loss)
        new_target_weights_with_history: Float[torch.Tensor, " hist*var"] = 1.0 / loss
        # Reshape from channels * history to channels
        # by averaging along the `hist` dimension
        new_target_weights: Float[torch.Tensor, " var"] = (
            new_target_weights_with_history.reshape(
                -1, self._per_channel_scale.shape[0]
            ).mean(dim=0)
        )

        if get_world_size() > 1:
            all_reduce_mean(new_target_weights)

        if self._limit is not None:
            min_scale = new_target_weights.min()
            max_scale = min_scale * self._limit
            new_target_weights = new_target_weights.clamp(min_scale, max_scale)

        self._per_channel_scale = (
            self._per_channel_scale * (DynamicLoss.N_WINDOW - 1) + new_target_weights
        ) / DynamicLoss.N_WINDOW

    def loss_scale_per_channel(self) -> Float[torch.Tensor, " var"]:
        return self._per_channel_scale

    # new methods for saving and loading state
    def state_dict(self) -> dict[str, torch.Tensor]:
        """Return state dictionary for checkpointing."""
        return {"per_channel_scale": self._per_channel_scale.detach().cpu()}

    def load_state_dict(self, state: dict[str, torch.Tensor]) -> None:
        """Load state from ``state_dict``."""
        if "per_channel_scale" in state:
            self._per_channel_scale = state["per_channel_scale"].to(self._device)


class GradientLoss:
    """Combine a base loss with a gradient matching penalty.

    Applies the provided per-channel loss metric then adds an L1 penalty on
    spatial gradients, scaled by ``gradient_weight``.
    """

    def __init__(
        self,
        loss_fn: LossFnWithContext,
        *,
        gradient_weight: float,
        pad_mode: str,
    ):
        self.loss_fn = loss_fn
        self._gradient_weight = gradient_weight
        self._pad_mode = pad_mode

    def __call__(
        self,
        pred: Float[torch.Tensor, "batch hist*var lat lon"],
        target: Float[torch.Tensor, "batch hist*var lat lon"],
        ctx: BatchGrid,
    ) -> Float[torch.Tensor, " hist*var"]:
        base_loss = self.loss_fn(pred, target, ctx)
        # Ensure mask is on the same device as pred for gradient computation
        wet = ctx.label_mask.to(device=pred.device)
        pred = pred * wet
        target = target * wet
        grad_loss = gradient_l1_loss(pred=pred, target=target, pad_mode=self._pad_mode)
        return base_loss + self._gradient_weight * grad_loss


GLOBAL_BLOCK = "global"
"""The block that spans the whole grid."""

BlockSize = Literal["global"] | int
"""A block's width in grid cells along each axis, or the whole grid."""


def block_mean_error(
    pred: Float[torch.Tensor, "batch hist*var lat lon"],
    target: Float[torch.Tensor, "batch hist*var lat lon"],
    ctx: BatchGrid,
    block: BlockSize,
) -> Float[torch.Tensor, " hist*var"]:
    """Per-channel mean square of block-mean errors, scaled to match the cell MSE.

    The grid is cut into ``block`` x ``block`` cell tiles (``"global"`` is one
    tile spanning the grid; tiles at the edges may be smaller). Each tile's error
    is the area-weighted mean of ``pred - target`` over its wet cells. Its
    square is multiplied by the tile's effective number of cells,
    ``(sum w)^2 / sum w^2`` for area weights ``w``, so errors that are
    independent from cell to cell score their variance at every block size,
    just as a cell MSE does. Errors shared by many cells, such as a basin-wide
    warm bias, score that many times more: this is what an integral (heat,
    salt, volume) sees and a cell MSE does not. Tiles are averaged with their
    wet area as weight, then the batch is averaged.

    Area weights are ``cos(lat)`` from the 1-D latitudes the training grid
    carries, as the rest of training uses. Dry cells and all-dry tiles add
    nothing, and non-finite values on land are ignored; non-finite values on
    wet cells propagate.
    """
    lat = ctx.output_resolution_cpu[0]
    if lat.ndim != 1 or lat.shape[0] != pred.shape[-2]:
        raise ValueError(
            "block_mean_error needs 1-D latitudes matching the grid's rows, got "
            f"latitudes of shape {tuple(lat.shape)} for a grid of shape "
            f"{tuple(pred.shape[-2:])}"
        )
    dtype = torch.promote_types(
        torch.promote_types(pred.dtype, target.dtype), torch.float32
    )
    wet = torch.broadcast_to(
        ctx.label_mask.to(device=pred.device, dtype=torch.bool), pred.shape
    )
    # A pole row has no area. cos(90°) is not exactly 0 in floating point
    # (slightly negative in float32, 6e-17 in float64), so set it explicitly.
    lat = lat.to(device=pred.device, dtype=dtype)
    area = torch.cos(torch.deg2rad(lat)).clamp_min(0).masked_fill(lat.abs() >= 90, 0)
    weight = wet * area[:, None]
    error = pred.to(dtype).masked_fill(~wet, 0) - target.to(dtype).masked_fill(~wet, 0)

    height, width = pred.shape[-2:]
    if block == GLOBAL_BLOCK:
        kernel = (height, width)
    elif isinstance(block, int) and block >= 1:
        kernel = (min(block, height), min(block, width))
    else:
        raise ValueError(f"block must be 'global' or a positive int, got {block!r}")

    def tile_sum(x: torch.Tensor) -> torch.Tensor:
        if block == GLOBAL_BLOCK:
            # One plain reduction; a grid-sized pooling window is slow on GPU.
            return x.sum(dim=(-2, -1), keepdim=True)
        return F.avg_pool2d(
            x, kernel, stride=kernel, ceil_mode=True, divisor_override=1
        )

    w_sum = tile_sum(weight)
    w_sq_sum = tile_sum(weight.square())
    we_sum = tile_sum(weight * error)
    # Tiles without wet area (all land, or only pole rows) score nothing.
    has_area = w_sum > 0
    w_sum = torch.where(has_area, w_sum, 0)
    safe_w_sum = torch.where(has_area, w_sum, 1)
    tile_error = we_sum / safe_w_sum
    effective_cells = w_sum.square() / torch.where(has_area, w_sq_sum, 1)
    score = torch.where(has_area, effective_cells * tile_error.square(), 0)
    tiny = torch.finfo(dtype).tiny
    return (score * w_sum).sum(dim=(0, 2, 3)) / w_sum.sum(dim=(0, 2, 3)).clamp_min(tiny)


class MultiscaleLoss:
    """A cell loss plus block-mean error terms at several spatial scales.

    A cell MSE barely sees a small error that many cells share: a warm bias of
    1e-4 in every cell costs 1e-8, while it adds up to a large error in an
    integral such as heat content. :func:`block_mean_error` adds, for every
    channel, the mean square of the error averaged over blocks of each size in
    ``scales``, scaled so that cell-to-cell noise scores the same at every
    scale and errors shared across a block score more. ``scales`` maps a block
    size to its weight. The terms compare prediction and label only; they use
    no physics beyond the grid's cell areas.

    The cell term is ``metric``, a mean square. ``legacy_mse`` averages over the
    whole grid with land as zero error, so it is the wet-cell MSE times the
    channel's wet fraction; the block terms are then scaled by that fraction too,
    so that cell-to-cell noise scores the cell term at every scale either way.
    """

    def __init__(
        self,
        metric: Literal["mse", "legacy_mse"],
        *,
        scales: dict[BlockSize, float],
    ):
        if not scales:
            raise ValueError("MultiscaleLoss needs at least one scale")
        if metric not in ("mse", "legacy_mse"):
            raise ValueError(
                f"MultiscaleLoss needs a mean-square metric, got {metric!r}"
            )
        self.loss_fn = loss_fn_from_metric(metric)
        self._land_counts_as_zero = metric == "legacy_mse"
        self._scales = dict(scales)

    def __call__(
        self,
        pred: Float[torch.Tensor, "batch hist*var lat lon"],
        target: Float[torch.Tensor, "batch hist*var lat lon"],
        ctx: BatchGrid,
    ) -> Float[torch.Tensor, " hist*var"]:
        loss = self.loss_fn(pred, target, ctx)
        blocks = torch.stack(
            [
                weight * block_mean_error(pred, target, ctx, block)
                for block, weight in self._scales.items()
            ]
        ).sum(dim=0)
        if self._land_counts_as_zero:
            wet = ctx.label_mask.to(device=pred.device, dtype=blocks.dtype)
            blocks = blocks * wet.mean(dim=(-2, -1))
        return loss + blocks.to(loss.dtype)
