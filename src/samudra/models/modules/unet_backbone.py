# SPDX-FileCopyrightText: 2026 Samudra Authors
#
# SPDX-License-Identifier: Apache-2.0

import dataclasses
from typing import TYPE_CHECKING, Any, assert_never

import numpy as np
import torch
import torch.utils._pytree as pytree
import torch.utils.checkpoint
from torch import nn

from samudra.models.modules.blocks import (
    CoreBlock,
    CoreBlockBuilder,
    DropPath,
    Upsample,
    UpsamplingBlockBuilder,
)
from samudra.models.modules.padding import Padding, as_padding
from samudra.utils.train import pairwise

if TYPE_CHECKING:
    from samudra.config import Checkpointing  # noqa: F401


class UNetBackbone(nn.Module):
    """A configurable, convolutional or ConvNeXt[1] U-Net[2] implementation.

    Args:
        ch_width (list[int]): The widths of CNN input channels going down into the U-Net. This module first builds
          downsampling CNN blocks before reversing the `ch_widths` to build upsampling CNN blocks. Typically, these
          values should be set in monotonically non-decreasing sizes.
        dilation (list[int]): List of dilation sizes for CNN blocks. See [3] for a general background. This list must
          be one less than the length of `ch_widths`.
        n_layers (list[int]): List of the number of CNN layers to be used in each block section of the U-Net. Typically,
          this is set to all 1s. This value must match the length of `dilation`.
        pad (str | Padding): The padding all CNN blocks use at the domain's edges: a `Padding` for the grid, or a
          string, `GlobePadding`'s longitude mode (passed to `torch.nn.functional.pad`).
        create_block: A factory method that creates the CoreBlocks for all CNN layers. The backbone keeps it as
          `create_block`, so code can build more blocks of the same kind.
        downsampling_block (nn.Module): A block that downsamples during the descent of the U-Net.
        create_upsampling_block: A factory method that creates upsampling blocks during the ascent of the U-Net.
        checkpointing (Checkpointing | None): The current mode for checkpointing (typically "all" or "simple"). None
          turns checkpointing off.

    References:
        [1]: https://arxiv.org/abs/2201.03545
        [2]: https://arxiv.org/abs/1505.04597
        [3]: https://github.com/vdumoulin/conv_arithmetic/#dilated-convolution-animations.
    """

    def __init__(
        self,
        in_channels: int,
        ch_width: list[int],
        dilation: list[int],
        n_layers: list[int],
        pad: str | Padding,
        create_block: CoreBlockBuilder,
        downsampling_block: nn.Module,
        create_upsampling_block: UpsamplingBlockBuilder,
        checkpointing: "Checkpointing | None",
        drop_path_rate: float = 0.0,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels: int = ch_width[0]

        # Create local copies of config lists that will be reversed
        ch_width = [in_channels] + ch_width.copy()
        dilation = dilation.copy()
        n_layers = n_layers.copy()
        self.padding = as_padding(pad)
        self.create_block = create_block

        match checkpointing:
            case "all":
                self.checkpoint_all = True
                checkpoint_simple = False
            case "simple":
                self.checkpoint_all = False
                checkpoint_simple = True
            case None:
                self.checkpoint_all = False
                checkpoint_simple = False
            case _:
                assert_never(checkpointing)

        # going down
        layers: list[nn.Module] = []
        down_stages: list[tuple[int, int]] = []  # (output width, dilation) of each
        up_stages: list[
            tuple[int, int, int]
        ] = []  # (skip width, output width, dilation)
        for i, (a, b) in enumerate(pairwise(ch_width)):
            # Core block
            layers.append(
                create_block(
                    in_channels=a,
                    out_channels=b,
                    dilation=dilation[i],
                    n_layers=n_layers[i],
                    pad=pad,
                    checkpoint_simple=checkpoint_simple,
                )
            )
            down_stages.append((b, dilation[i]))
            # Down sampling block
            layers.append(downsampling_block)

        # Middle block
        middle_stage = (b, dilation[i])
        layers.append(
            create_block(
                in_channels=b,
                out_channels=b,
                dilation=dilation[i],
                n_layers=n_layers[i],
                pad=pad,
                checkpoint_simple=checkpoint_simple,
            )
        )

        # First upsampling
        layers.append(self._upsampler(create_upsampling_block, b))

        # Reverse for upsampling path
        ch_width.reverse()
        dilation.reverse()
        n_layers.reverse()

        # going up
        for i, (a, b) in enumerate(pairwise(ch_width[:-1])):
            up_stages.append((a, b, dilation[i]))
            layers.append(
                create_block(
                    in_channels=a,
                    out_channels=b,
                    dilation=dilation[i],
                    n_layers=n_layers[i],
                    pad=pad,
                    checkpoint_simple=checkpoint_simple,
                )
            )
            layers.append(self._upsampler(create_upsampling_block, b))

        # Final conv block
        up_stages.append((b, b, dilation[i]))
        layers.append(
            create_block(
                in_channels=b,
                out_channels=b,  # this is the same as self.out_channels
                dilation=dilation[i],
                n_layers=n_layers[i],
                pad=pad,
                checkpoint_simple=checkpoint_simple,
            )
        )

        first_block = layers[0]
        assert isinstance(first_block, CoreBlock)
        self.N_pad = first_block.N_pad
        self.layers = nn.ModuleList(layers)
        self.num_steps = int(len(ch_width) - 1)
        drop_path = DropPath(drop_path_rate)
        self.merges = nn.ModuleList(SkipMerge(drop_path) for _ in up_stages)
        self._down_stages = down_stages
        self._middle_stage = middle_stage
        self._up_stages = up_stages

    # The stages are views into `layers`, which keeps the parameter names that
    # checkpoints use. With n levels, `layers` holds, in order: each level's
    # block and downsampler (2n), the middle block, then each upward level's
    # upsampler and block (2n), coarsest first.

    @property
    def levels(self) -> tuple["DownLevel", ...]:
        """The downward levels, finest first: each a block and a downsampler."""
        return tuple(DownLevel(self, i) for i in range(self.num_steps))

    @property
    def middle(self) -> "MiddleStage":
        """The block between the encoder and the decoder."""
        return MiddleStage(self)

    @property
    def up_levels(self) -> tuple["UpLevel", ...]:
        """The upward levels, coarsest first: each an upsampler, a merge and a block."""
        return tuple(UpLevel(self, j) for j in range(self.num_steps))

    def __setattr__(self, name: str, value: Any) -> None:
        if name in ("levels", "middle", "up_levels"):
            raise AttributeError(
                f"UNetBackbone.{name} is a view of its layers; replace a stage's "
                f"module through it instead, e.g. `unet.middle.block = ...`"
            )
        super().__setattr__(name, value)

    def _run(self, layer: nn.Module, fts: torch.Tensor) -> torch.Tensor:
        if self.checkpoint_all:
            return torch.utils.checkpoint.checkpoint(layer, fts, use_reentrant=False)  # type: ignore
        return layer(fts)

    def encode(self, fts: torch.Tensor) -> "UNetFeatures":
        """The downward levels: each level's output, kept as a skip, and the
        coarsest grid's features, which the middle block reads.
        """
        skips = []
        for level in self.levels:
            fts = self._run(level.block, fts)
            skips.append(fts)
            fts = self._run(level.downsample, fts)
        return UNetFeatures(skips=tuple(skips), bottleneck=fts)

    def decode(self, features: "UNetFeatures") -> torch.Tensor:
        """The upward levels, from the middle block's output in ``features.bottleneck``.

        Each level upsamples, merges the skip at its resolution, and runs its block.
        """
        if len(features.skips) != self.num_steps:
            raise ValueError(
                f"Expected {self.num_steps} skips, got {len(features.skips)}"
            )
        fts = features.bottleneck
        for level, skip in zip(self.up_levels, reversed(features.skips)):
            fts = self._run(level.upsample, fts)
            fts = level.merge(fts, skip)
            fts = self._run(level.block, fts)
        return fts

    @staticmethod
    def _upsampler(build: UpsamplingBlockBuilder, channels: int) -> Upsample:
        # Each upward level's upsample is an Upsample, the type code that
        # changes or walks the U-Net relies on.
        upsampler = build(in_channels=channels, out_channels=channels)
        if not isinstance(upsampler, Upsample):
            raise TypeError(
                f"create_upsampling_block must build an Upsample, "
                f"got {type(upsampler).__name__}"
            )
        return upsampler

    def forward(self, fts: torch.Tensor) -> torch.Tensor:
        features = self.encode(fts)
        middle = self._run(self.middle.block, features.bottleneck)
        return self.decode(dataclasses.replace(features, bottleneck=middle))


@dataclasses.dataclass(frozen=True, eq=False)
class UNetFeatures:
    """What a U-Net's encoder makes and its decoder reads.

    ``skips`` are the downward levels' outputs, finest first; ``bottleneck`` is
    the coarsest features: the middle block's input after ``encode``, its output
    for ``decode``. It is a pytree, so a rollout can carry it as memory, detach
    it and move it between devices. Edit it with ``dataclasses.replace``.
    """

    skips: tuple[torch.Tensor, ...]
    bottleneck: torch.Tensor


pytree.register_dataclass(UNetFeatures)


class SkipMerge(nn.Module):
    """Adds a skip to upsampled features: pads them to the skip's grid, then
    adds the skip through drop-path.

    Pooling floors an odd grid, so upsampled features can be one row or column
    short of the skip's; anything else is a mismatch and raises.

    Replace a level's merge to change how skips join: to drop one, say, or to
    gate it.
    """

    def __init__(self, drop_path: DropPath) -> None:
        super().__init__()
        self.drop_path = drop_path

    def forward(self, fts: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        pads = np.array(skip.shape[2:]) - np.array(fts.shape[2:])
        if not ((pads >= 0) & (pads <= 1)).all():
            raise ValueError(
                f"Upsampled features {tuple(fts.shape[2:])} don't fit the skip's "
                f"grid {tuple(skip.shape[2:])}"
            )
        fts = nn.functional.pad(
            fts,
            [
                pads[1] // 2,
                pads[1] - pads[1] // 2,
                pads[0] // 2,
                pads[0] - pads[0] // 2,
            ],
        )
        return fts + self.drop_path(skip)


class DownLevel:
    """A view of one downward level of a ``UNetBackbone``: assigning its
    ``block`` or ``downsample`` replaces that module in the U-Net.

    ``channels`` and ``dilation`` are the level's as built, to size modules
    inserted at it. The level's output, whatever its block is, is both its skip
    and the downsampler's input.
    """

    def __init__(self, unet: UNetBackbone, index: int) -> None:
        self._unet, self._index = unet, index
        self.channels, self.dilation = unet._down_stages[index]

    @property
    def block(self) -> nn.Module:
        return self._unet.layers[2 * self._index]

    @block.setter
    def block(self, module: nn.Module) -> None:
        self._unet.layers[2 * self._index] = module

    @property
    def downsample(self) -> nn.Module:
        return self._unet.layers[2 * self._index + 1]

    @downsample.setter
    def downsample(self, module: nn.Module) -> None:
        self._unet.layers[2 * self._index + 1] = module


class MiddleStage:
    """A view of a ``UNetBackbone``'s middle block, between encoder and decoder."""

    def __init__(self, unet: UNetBackbone) -> None:
        self._unet = unet
        self.channels, self.dilation = unet._middle_stage

    @property
    def block(self) -> nn.Module:
        return self._unet.layers[2 * self._unet.num_steps]

    @block.setter
    def block(self, module: nn.Module) -> None:
        self._unet.layers[2 * self._unet.num_steps] = module


class UpLevel:
    """A view of one upward level of a ``UNetBackbone``, coarsest first: its
    ``upsample``, the ``merge`` that adds the skip, and its ``block``.

    ``skip_channels`` is the width of the skip it merges (and of the block's
    input), ``channels`` the block's output width.
    """

    def __init__(self, unet: UNetBackbone, index: int) -> None:
        self._unet, self._index = unet, index
        self.skip_channels, self.channels, self.dilation = unet._up_stages[index]

    def _at(self, offset: int) -> int:
        return 2 * self._unet.num_steps + 1 + 2 * self._index + offset

    @property
    def upsample(self) -> nn.Module:
        return self._unet.layers[self._at(0)]

    @upsample.setter
    def upsample(self, module: nn.Module) -> None:
        self._unet.layers[self._at(0)] = module

    @property
    def merge(self) -> nn.Module:
        return self._unet.merges[self._index]

    @merge.setter
    def merge(self, module: nn.Module) -> None:
        self._unet.merges[self._index] = module

    @property
    def block(self) -> nn.Module:
        return self._unet.layers[self._at(1)]

    @block.setter
    def block(self, module: nn.Module) -> None:
        self._unet.layers[self._at(1)] = module
