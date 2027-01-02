# SPDX-FileCopyrightText: 2023 Matthias Karlbauer, Nathaniel Cresswell-Clay, Thorsten Kurth
# SPDX-FileCopyrightText: 2026 Samudra Authors
#
# SPDX-License-Identifier: Apache-2.0
# SPDX-License-Identifier: MIT

from collections.abc import Callable
from typing import Protocol

import torch
import torch.nn as nn
import torch.utils.checkpoint
from jaxtyping import Float

from samudra.models.modules.activations import CappedGELU
from samudra.models.modules.padding import Padding, as_padding

#: Builds a normalization layer for a number of channels, e.g.
#: ``lambda channels: nn.GroupNorm(8, channels)``.
NormFactory = Callable[[int], nn.Module]


class PointwiseLinear(torch.nn.Module):
    """A 1×1 convolution implemented as nn.Linear.

    Mathematically equivalent to Conv2d(kernel_size=1), but avoids the
    non-contiguous gradient strides that 1×1 convs produce, which cause
    DDP to copy gradients instead of using zero-copy views.

    This optimization is use in the official ConvNext implementation[0].

    [0]: https://github.com/facebookresearch/ConvNeXt/blob/main/models/convnext.py#L18
    """

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.linear = torch.nn.Linear(in_channels, out_channels)

    def forward(
        self, x: Float[torch.Tensor, "B C_in H W"]
    ) -> Float[torch.Tensor, "B C_out H W"]:
        return self.linear(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)


class Upsample(torch.nn.Module):
    """A layer that upsamples the grid: the U-Net adds a skip after each one.

    Subclass it for a new upsampler, so the U-Net recognizes it.
    """


class TransposedConvUpsample(Upsample):
    def __init__(
        self,
        in_channels: int = 3,
        out_channels: int = 1,
        upsampling: int = 2,
        activation: Callable[[], torch.nn.Module] = CappedGELU,
    ):
        super().__init__()
        upsampler: list[torch.nn.Module] = []
        # Upsample transpose conv
        upsampler.append(
            torch.nn.ConvTranspose2d(
                in_channels,
                out_channels,
                kernel_size=upsampling,
                stride=upsampling,
                padding=0,
            )
        )

        if activation is not None:
            upsampler.append(activation())
        self.upsampler = torch.nn.Sequential(*upsampler)

    def forward(self, x):
        return self.upsampler(x)


class BilinearUpsample(Upsample):
    def __init__(self, upsampling: int = 2, **kwargs):
        super().__init__()
        self.upsampler = torch.nn.Upsample(scale_factor=upsampling, mode="bilinear")

    def forward(self, x):
        return self.upsampler(x)


class ZonallyPeriodicBilinearUpsample(Upsample):
    """Bilinear upsampling that enforces periodicity along the x/longitude axis."""

    def __init__(self, upsampling: int | tuple[int, int] = 2):
        super().__init__()
        if isinstance(upsampling, int):
            upsampling = (upsampling, upsampling)
        if tuple(upsampling) != (2, 2):
            raise ValueError(
                "ZonallyPeriodicBilinearUpsample only supports 2x upsampling"
            )
        self.scale_h, self.scale_w = upsampling

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Upsample with periodic padding along longitude to avoid seams and
        # keep interpolation aligned with PyTorch's bilinear sampling grid.
        width = x.shape[-1]
        padded = torch.nn.functional.pad(x, (1, 1, 0, 0), mode="circular")
        upsampled = torch.nn.functional.interpolate(
            padded,
            scale_factor=(self.scale_h, self.scale_w),
            mode="bilinear",
            align_corners=False,
        )
        # Crop out the extra padded columns (scaled by the upsampling factor).
        start = self.scale_w
        end = start + width * self.scale_w
        return upsampled[..., start:end]


class DropPath(torch.nn.Module):
    """Drop path dropout (for skip connections).

    During training, randomly drops entire samples' skip connections
    with probability ``drop_prob``, scaling survivors by 1/(1-p) to preserve
    expected values. Implemented via ``nn.Dropout`` applied to a per-sample
    mask of ones.

    References:
        [0]: Rethinking U-net Skip Connections for Biomedical Image Segmentation (https://arxiv.org/abs/2402.08276)
        [1]: Dropout Reduces Underfitting (https://arxiv.org/abs/2303.01500)
    """

    def __init__(self, drop_prob: float = 0.0):
        super().__init__()
        self.dropout = torch.nn.Dropout(p=drop_prob)

    def forward(
        self, skip_conn: Float[torch.Tensor, "B C H W"]
    ) -> Float[torch.Tensor, "B C H W"]:
        if not self.training or self.dropout.p == 0.0:
            return skip_conn
        # Per-sample mask: (B, 1, 1, 1) broadcasts over C, H, W.
        mask = self.dropout(
            torch.ones(
                skip_conn.shape[0],
                1,
                1,
                1,
                device=skip_conn.device,
                dtype=skip_conn.dtype,
            )
        )
        return skip_conn * mask


class AvgPool(torch.nn.Module):
    def __init__(
        self,
        pooling: int = 2,
    ):
        super().__init__()
        self.avgpool = torch.nn.AvgPool2d(pooling)

    def forward(self, x):
        return self.avgpool(x)


class MaxPool(torch.nn.Module):
    def __init__(
        self,
        pooling: int = 2,
    ):
        super().__init__()
        self.maxpool = torch.nn.MaxPool2d(pooling)

    def forward(self, x):
        return self.maxpool(x)


class CoreBlock(torch.nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        dilation: int,
        pad: str | Padding,
        upscale_factor: int = 1,
        norm: "str | NormFactory" = "batch",
    ):
        super().__init__()
        assert kernel_size % 2 != 0, "Cannot use even kernel sizes!"
        self.in_channels = in_channels
        self.out_channels = out_channels

        self.N_in = in_channels
        self.N_pad = int((kernel_size + (kernel_size - 1) * (dilation - 1) - 1) / 2)
        self.padding = as_padding(pad)
        self.upscale_factor = upscale_factor
        self.norm = norm

    def forward(self, fts: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError()


class ConvBlock(CoreBlock):
    def __init__(
        self,
        in_channels: int = 300,
        out_channels: int = 1,
        kernel_size: int = 3,
        dilation: int = 1,
        n_layers: int = 1,
        activation: Callable[[], torch.nn.Module] = CappedGELU,
        pad: str | Padding = "circular",
        checkpoint_simple: bool = False,
    ):
        super().__init__(in_channels, out_channels, kernel_size, dilation, pad)

        layers: list[torch.nn.Module] = []
        layers.append(
            torch.nn.Conv2d(in_channels, out_channels, kernel_size, dilation=dilation)
        )
        layers.append(torch.nn.BatchNorm2d(out_channels))
        layers.append(activation())
        for _ in range(n_layers - 1):
            layers.append(
                torch.nn.Conv2d(
                    out_channels, out_channels, kernel_size, dilation=dilation
                )
            )
            layers.append(torch.nn.BatchNorm2d(out_channels))
            layers.append(activation())

        self.layers = nn.ModuleList(layers)
        self.checkpoint_simple = checkpoint_simple

    def forward(self, fts: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            if isinstance(layer, nn.Conv2d):
                fts = self.padding(fts, self.N_pad)
                # conv2d layers are expensive so we save their activations,
                # other (simple) layers are cheap, so we don't save their activations.
            if self.checkpoint_simple and not isinstance(layer, nn.Conv2d):
                fts = torch.utils.checkpoint.checkpoint(layer, fts, use_reentrant=False)
            else:
                fts = layer(fts)
        return fts


def _pointwise(use_linear: bool, in_ch: int, out_ch: int) -> torch.nn.Module:
    """Create a pointwise (1×1) channel-mixing layer.

    When ``use_linear`` is True, returns a :class:`PointwiseLinear` backed by
    ``nn.Linear``, which produces 2-D weight tensors and avoids the
    non-contiguous gradient strides that ``Conv2d(kernel_size=1)`` introduces
    for degenerate spatial dimensions.  This matters for DDP, which otherwise
    falls back to copying gradients instead of using zero-copy views.

    The ``nn.Linear`` approach is also used in the official ConvNeXt
    implementation, where it is noted to be "slightly faster in PyTorch" [0].

    [0]: https://github.com/facebookresearch/ConvNeXt/blob/main/models/convnext.py
    """
    if use_linear:
        return PointwiseLinear(in_ch, out_ch)
    return torch.nn.Conv2d(in_ch, out_ch, kernel_size=1, padding="same")


def _norm_layer(
    norm: "str | NormFactory", channels: int, instance_norm_affine: bool
) -> nn.Module | None:
    """The normalization ``norm`` names, or builds, for ``channels``; None for none."""
    if callable(norm):
        layer = norm(channels)
        if not isinstance(layer, nn.Module):
            raise TypeError(
                f"norm must build an nn.Module for a number of channels; "
                f"it returned {type(layer).__name__}"
            )
        return layer
    if norm == "batch":
        return torch.nn.BatchNorm2d(channels)
    if norm == "instance":
        return torch.nn.InstanceNorm2d(channels, affine=instance_norm_affine)
    if norm == "nonorm":
        return None
    raise NotImplementedError(f"No {norm!r} normalization in ConvNeXtBlock")


class ConvNeXtBlock(CoreBlock):
    """
    A convolution block as reported in https://github.com/CognitiveModeling/dlwp-hpx/blob/main/src/dlwp-hpx/dlwp/model/modules/blocks.py.

    This is a modified version of the actual ConvNextblock which is used in the HealPix
    paper. Use of dilations here.

    The block is residual: ``block(x) == skip(x) + block.branch(x)``, where
    ``skip`` is the identity when the widths match and a learned 1x1 projection
    otherwise. Code that adds the block's update to something else should add
    ``branch(x)``, not ``block(x)``, which already includes ``x``.

    ``pad`` is a ``Padding`` for the grid, or a string, ``GlobePadding``'s
    longitude mode. ``norm`` names a normalization (``"batch"``,
    ``"instance"``, ``"nonorm"``) or is a function that builds one for a number
    of channels.
    """

    def __init__(
        self,
        in_channels: int = 300,
        out_channels: int = 1,
        kernel_size: int = 3,
        dilation: int = 1,
        n_layers: int = 1,
        activation: Callable[[], torch.nn.Module] = CappedGELU,
        pad: str | Padding = "circular",
        upscale_factor: int = 4,
        norm: "str | NormFactory" = "batch",
        checkpoint_simple: bool = False,
        pointwise_linear: bool = False,
        instance_norm_affine: bool = False,
    ):
        super().__init__(in_channels, out_channels, kernel_size, dilation, pad)
        assert n_layers == 1, "Can only use a single layer here!"

        # Instantiate pointwise linear to increase/decrease channel depth if necessary
        if in_channels == out_channels:
            self.skip_module = lambda x: x  # Identity-function required in forward pass
        else:
            self.skip_module = _pointwise(pointwise_linear, in_channels, out_channels)

        # Convolution block
        convblock: list[torch.nn.Module] = []
        convblock.append(
            torch.nn.Conv2d(
                in_channels=in_channels,
                out_channels=int(in_channels * upscale_factor),
                kernel_size=kernel_size,
                dilation=dilation,
            )
        )
        norm_layer = _norm_layer(
            norm, int(in_channels * upscale_factor), instance_norm_affine
        )
        if norm_layer is not None:
            convblock.append(norm_layer)
        if activation is not None:
            convblock.append(activation())
        convblock.append(
            torch.nn.Conv2d(
                in_channels=int(in_channels * upscale_factor),
                out_channels=int(in_channels * upscale_factor),
                kernel_size=kernel_size,
                dilation=dilation,
            )
        )
        norm_layer = _norm_layer(
            norm, int(in_channels * upscale_factor), instance_norm_affine
        )
        if norm_layer is not None:
            convblock.append(norm_layer)
        if activation is not None:
            convblock.append(activation())
        # Linear postprocessing
        convblock.append(
            _pointwise(
                pointwise_linear, int(in_channels * upscale_factor), out_channels
            )
        )
        self.convblock = torch.nn.Sequential(*convblock)
        self.checkpoint_simple = checkpoint_simple

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.skip_module(x) + self.branch(x)

    def branch(self, x: torch.Tensor) -> torch.Tensor:
        """The block's residual update: its output without ``skip(x)``."""
        for layer in self.convblock:
            if isinstance(layer, nn.Conv2d) and layer.kernel_size[0] != 1:
                x = self.padding(x, self.N_pad)
            if self.checkpoint_simple and not isinstance(layer, nn.Conv2d):
                x = torch.utils.checkpoint.checkpoint(layer, x, use_reentrant=False)
            else:
                x = layer(x)
        return x

    def start_as_identity(self) -> "ConvNeXtBlock":
        """Zero the branch's last layer, so ``block(x) == x`` until it trains.

        Adding a block to a trained model changes the model's output, and its
        forecasts with it. A block started as the identity leaves them exactly
        as they were, so fine-tuning starts from the trained model's skill and
        the block learns only what improves on it. Only a block whose widths
        match adds its input back unchanged. Returns the block.
        """
        if self.in_channels != self.out_channels:
            raise ValueError(
                f"A block from {self.in_channels} to {self.out_channels} channels "
                "projects its input, so it can't start as the identity"
            )
        with torch.no_grad():
            for parameter in self.convblock[-1].parameters():
                parameter.zero_()
        return self


class CoreBlockBuilder(Protocol):
    def __call__(
        self,
        in_channels: int,
        out_channels: int,
        dilation: int,
        n_layers: int,
        pad: str | Padding,
        checkpoint_simple: bool,
    ) -> CoreBlock: ...


class UpsamplingBlockBuilder(Protocol):
    def __call__(self, in_channels: int, out_channels: int) -> Upsample: ...
