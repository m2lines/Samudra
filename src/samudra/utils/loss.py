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


class NormalizedDeltaLoss:
    """MSE on increments measured in each channel's typical one-step change.

    With ``q`` the per-channel RMS one-step change over wet cells, in
    normalized units, the network's increment ``d`` satisfies
    ``x[t+1] = x[t] + q * d`` (``model.residual.scale: increment_rms``), and
    the loss is the wet-cell MSE between ``d`` and ``(label - x[t]) / q``.
    Because ``q`` is fixed, that equals a state-space MSE with per-channel
    weights ``1 / q**2``, which is how it is applied here: to the default
    ``mse`` of the assembled state.
    Every channel then counts in units of its own typical change, so slowly
    changing fields (deep temperature) are not drowned out by fast ones
    (velocities). No cap and no rescaling of the weights.
    """

    def __init__(
        self,
        *,
        increment_rms: Float[torch.Tensor, " var"],
        device: torch.device,
    ):
        if increment_rms.ndim != 1:
            raise ValueError(
                "Expected one increment RMS per channel, got shape "
                f"{tuple(increment_rms.shape)}"
            )
        if not torch.isfinite(increment_rms).all() or (increment_rms <= 0).any():
            raise ValueError(
                "normalized_delta needs a positive, finite increment RMS for "
                f"every channel; got {increment_rms.tolist()}"
            )
        self.loss_fn = loss_fn_from_metric("mse")
        self._weights = increment_rms.double().square().reciprocal().float().to(device)

    def __call__(
        self,
        pred: Float[torch.Tensor, "batch hist*var lat lon"],
        target: Float[torch.Tensor, "batch hist*var lat lon"],
        ctx: BatchGrid,
    ) -> Float[torch.Tensor, " hist*var"]:
        loss: Float[torch.Tensor, " hist*var"] = self.loss_fn(pred, target, ctx)
        # Channels are time-major: (hist+1) * var.
        return (loss.reshape(-1, self._weights.shape[0]) * self._weights).reshape(-1)

    def loss_scale_per_channel(self) -> Float[torch.Tensor, " var"]:
        return self._weights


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
