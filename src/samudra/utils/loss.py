# SPDX-FileCopyrightText: 2026 Samudra Authors
#
# SPDX-License-Identifier: Apache-2.0

from collections.abc import Callable, Sequence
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
    # cos(90°) rounds slightly negative in float32; a pole row has no area.
    area = torch.cos(torch.deg2rad(lat.to(device=pred.device, dtype=dtype)))
    area = area.clamp_min(0)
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


class BandBiasPenalty:
    """A penalty on the rollout-mean, signed heat-content error in depth bands.

    A cell MSE barely sees a small error that the whole ocean shares, though it
    adds up to a large error in heat content: a warm bias of 1e-5 °C per 5-day
    step is several ZJ per year. Squaring each sample's mean error doesn't help
    either. For a per-sample error e, E[e^2] = (E e)^2 + Var(e), and the
    step-to-step jitter Var(e) dwarfs the persistent bias (E e)^2.

    So, as NeuralGCM's bias loss does (Kochkov et al. 2024, §7.4), this averages
    the signed error over every step of a training rollout and every sample in
    the micro-batch, and only then squares it. Zero-mean jitter cancels and the
    persistent bias remains. One term per depth band, so the model can't trade
    a warm upper ocean for a cool abyss.

    The average covers one micro-batch on one rank: data-parallel ranks and
    gradient-accumulation micro-batches each square their own mean, so with
    one sample per rank the average is over that rollout's steps. Each rank's
    squared mean still carries the variance of its own mean, which shrinks
    with the rollout's length.

    Each band's error is its heat-content error in units of the whole ocean's
    mean temperature: sum over the band's cells of (prediction - label) times
    cell area, wet mask and the level's thickness inside the band, divided by
    the whole ocean's volume. Bands therefore weigh by heat, not by
    temperature: 1 ZJ costs the same in any band. Cell areas are proportional
    to ``cos(lat)`` from the grid's 1-D latitudes, as the validation metrics
    use. The volume counts every wet cell at its level's full thickness, as
    the stores do (#973).

    The penalty is ``weight * steps * sum_b (mean_error_b / scale)^2`` for a
    rollout of ``steps`` steps. The data loss is a sum over steps, so scaling
    by ``steps`` keeps the two in the same proportion at every rollout length
    of a curriculum.
    """

    def __init__(
        self,
        *,
        channels: Sequence[int],
        std: Float[torch.Tensor, " level"],
        dz: Float[torch.Tensor, " level"],
        band_edges_m: Sequence[float],
        num_prognostic: int,
        weight: float,
        scale: float,
    ):
        """
        Args:
            channels: the variable's channel index at each level, top to bottom,
                in the prognostic channel order.
            std: the variable's normalization std at each level (physical units
                per normalized unit), so that errors are in physical units.
            dz: each level's thickness in meters.
            band_edges_m: the bands' upper edges in meters, starting at 0 and
                increasing. The last band extends to the bottom.
            num_prognostic: the number of prognostic channels in one output step.
            weight: the penalty's weight.
            scale: the error scale, in the variable's units.
        """
        n = len(channels)
        if n == 0 or std.shape != (n,) or dz.shape != (n,):
            raise ValueError(
                f"BandBiasPenalty needs one std and one thickness per level; got "
                f"{n} channels, std {tuple(std.shape)} and dz {tuple(dz.shape)}"
            )
        edges = [float(e) for e in band_edges_m]
        if not edges or edges[0] != 0 or any(b <= a for a, b in zip(edges, edges[1:])):
            raise ValueError(
                f"band_edges_m must start at 0 and increase, got {list(band_edges_m)}"
            )
        if weight <= 0 or scale <= 0:
            raise ValueError(
                f"weight and scale must be positive, got {weight}, {scale}"
            )
        dz64 = dz.to(torch.float64)
        top = torch.cumsum(dz64, 0) - dz64
        bottom = top + dz64
        uppers = torch.tensor(edges, dtype=torch.float64)
        lowers = torch.cat([uppers[1:], torch.tensor([torch.inf], dtype=torch.float64)])
        # thickness[b, k]: the part of level k inside band b, in meters.
        self.thickness = (
            torch.minimum(bottom[None], lowers[:, None])
            - torch.maximum(top[None], uppers[:, None])
        ).clamp_min(0)
        if bool((self.thickness.sum(dim=1) == 0).any()):
            raise ValueError(
                f"Every band must overlap a level; levels reach {float(bottom[-1])} m "
                f"and band_edges_m are {edges}"
            )
        self.band_names = [f"{a:g}-{b:g}m" for a, b in zip(edges, edges[1:])] + [
            f"{edges[-1]:g}m-bottom"
        ]
        self.channels = torch.as_tensor(list(channels), dtype=torch.long)
        self.std = std.to(torch.float64)
        self.dz = dz64
        self.num_prognostic = num_prognostic
        self.weight = float(weight)
        self.scale = float(scale)

    def signed_errors(
        self,
        pred: Float[torch.Tensor, "batch step*var lat lon"],
        target: Float[torch.Tensor, "batch step*var lat lon"],
        ctx: BatchGrid,
    ) -> Float[torch.Tensor, "batch band"]:
        """Each sample's signed band errors for one rollout step.

        ``pred`` and ``target`` are normalized states with output steps stacked
        time-major along the channel axis; output steps are averaged. Values on
        land are ignored, including non-finite ones.
        """
        batch, channels, height, width = pred.shape
        if channels % self.num_prognostic:
            raise ValueError(
                f"Expected a multiple of {self.num_prognostic} channels, got {channels}"
            )
        steps = channels // self.num_prognostic
        lat = ctx.output_resolution_cpu[0]
        if lat.ndim != 1 or lat.shape[0] != height:
            raise ValueError(
                "BandBiasPenalty needs 1-D latitudes matching the grid's rows, got "
                f"latitudes of shape {tuple(lat.shape)} for a grid of shape "
                f"{(height, width)}"
            )
        device = pred.device
        lat = lat.to(device=device, dtype=torch.float64)
        # A pole row has no area; cos(90°) isn't exactly 0 in floating point.
        area = (
            torch.cos(torch.deg2rad(lat)).clamp_min(0).masked_fill(lat.abs() >= 90, 0)
        )
        idx = self.channels.to(device)
        wet = ctx.label_mask.to(device=device, dtype=torch.bool).reshape(
            steps, self.num_prognostic, height, width
        )[:, idx]
        shape = (batch, steps, self.num_prognostic, height, width)
        dtype = torch.promote_types(
            torch.promote_types(pred.dtype, target.dtype), torch.float32
        )
        p = pred.reshape(shape)[:, :, idx].to(dtype).masked_fill(~wet, 0)
        t = target.reshape(shape)[:, :, idx].to(dtype).masked_fill(~wet, 0)
        weighted_area = wet * area.to(dtype)[:, None]
        # Per level: sum of area x error in physical units, and wet area. The
        # sums accumulate in float64: the bias is a small fraction of the field.
        level_error = ((p - t) * weighted_area).sum(
            dim=(-2, -1), dtype=torch.float64
        ) * self.std.to(device)
        level_area = weighted_area.sum(dim=(-2, -1), dtype=torch.float64)
        volume = (level_area * self.dz.to(device)).sum(dim=-1)  # (step,)
        band_error = level_error @ self.thickness.to(device).T  # (batch, step, band)
        safe = volume.clamp_min(torch.finfo(torch.float64).tiny)
        return (band_error / safe[None, :, None]).mean(dim=1)

    def __call__(
        self, step_errors: Sequence[Float[torch.Tensor, "batch band"]]
    ) -> tuple[Float[torch.Tensor, ""], Float[torch.Tensor, " band"]]:
        """The penalty for one rollout, and the mean band errors (detached).

        ``step_errors`` holds :meth:`signed_errors` for each rollout step.
        """
        if not step_errors:
            raise ValueError("BandBiasPenalty needs at least one rollout step")
        steps = len(step_errors)
        mean_error = torch.stack(list(step_errors)).mean(dim=(0, 1))
        penalty = self.weight * steps * ((mean_error / self.scale) ** 2).sum()
        return penalty.to(torch.float32), mean_error.detach()
