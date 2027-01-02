# SPDX-FileCopyrightText: 2026 Samudra Authors
#
# SPDX-License-Identifier: Apache-2.0

"""Axial attention in Samudra's U-Net, as a plugin.

A port of #611's idea to the plugin API. #611 changed the library: a new block,
new config classes and a new U-Net constructor argument per insertion point.
This file changes nothing in ``samudra``. It defines one block,
``AxialAttention``, and registers one model type, ``samudra_axial``: the stock
Samudra U-Net with that block appended to some of its stages.

A config loads it with ``plugins: [axial_attention]``, when this directory is on
the import path (``PYTHONPATH=experiments/axial-attention``).
"""

import pydantic
import torch
from torch import nn

import samudra as sam
from samudra.config import SamudraConfig
from samudra.models import NetworkSpec


class AxialAttention(nn.Module):
    """Self-attention along latitude, then along longitude.

    Each grid column attends over its latitudes, then each row over its
    longitudes, so a cell sees its whole row and column in one block and the
    whole grid in two, at a cost of O(H + W) per cell rather than O(HW) for
    full attention (Ho et al. 2019, https://arxiv.org/abs/1912.12180). As in
    #611, the channels are each cell's embedding, each pass is pre-normalized
    (GroupNorm with one group) and residual, and there is no positional
    encoding: the convolutions around the block carry position.

    Without a positional encoding, attention along a row treats it as a set,
    so the block commutes with any roll in longitude: it is periodic in
    longitude, as the globe is, with no padding.

    The block keeps its input's shape, so it fits after any stage of a U-Net.
    """

    def __init__(self, channels: int, num_heads: int = 8) -> None:
        super().__init__()
        if channels % num_heads:
            raise ValueError(
                f"num_heads ({num_heads}) must divide the channels ({channels})"
            )
        self.norm_lat = nn.GroupNorm(1, channels)
        self.attn_lat = nn.MultiheadAttention(channels, num_heads, batch_first=True)
        self.norm_lon = nn.GroupNorm(1, channels)
        self.attn_lon = nn.MultiheadAttention(channels, num_heads, batch_first=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, channels, lat, lon). _attend attends along the last axis.
        along_lat = _attend(self.attn_lat, self.norm_lat(x).transpose(2, 3))
        x = x + along_lat.transpose(2, 3)
        return x + _attend(self.attn_lon, self.norm_lon(x))

    def start_as_identity(self) -> "AxialAttention":
        """Zero both passes' output projections, so ``block(x) == x`` until it
        trains: a U-Net with the block added computes what it did without it.
        Returns the block.
        """
        # Library gap: ConvNeXtBlock.start_as_identity is a method of that block
        # alone; there is no protocol for "a residual block that can start as
        # the identity", so each new block reimplements it.
        with torch.no_grad():
            for attn in (self.attn_lat, self.attn_lon):
                attn.out_proj.weight.zero_()
                attn.out_proj.bias.zero_()
        return self


def _attend(attn: nn.MultiheadAttention, x: torch.Tensor) -> torch.Tensor:
    """Self-attention along the last axis of ``x`` (batch, channels, rows,
    sequence), each row of each sample a separate sequence.
    """
    b, c, rows, length = x.shape
    tokens = x.permute(0, 2, 3, 1).reshape(b * rows, length, c)
    out, _ = attn(tokens, tokens, tokens, need_weights=False)
    return out.reshape(b, rows, length, c).permute(0, 3, 1, 2)


@sam.register_model("samudra_axial")
class AxialSamudraConfig(SamudraConfig):
    """Samudra's U-Net with axial attention after some of its stages' blocks.

    Every field of ``type: samudra`` applies, so an arm differs from the control
    only by these. Each attention block starts as the identity, so at
    initialization an arm computes exactly what the control does with the same
    seed: the comparison isolates what the attention learns.
    """

    attention_in_middle: bool = pydantic.Field(
        default=True, description="Add attention after the middle block."
    )
    attention_levels: int = pydantic.Field(
        default=0,
        ge=0,
        description=(
            "Add attention after the blocks of this many of the coarsest "
            "downward levels, and of as many of the coarsest upward levels, "
            "which run at the same resolutions."
        ),
    )
    attention_heads: int = pydantic.Field(default=8, ge=1)

    @pydantic.model_validator(mode="after")
    def _adds_attention(self) -> "AxialSamudraConfig":
        if not self.attention_in_middle and self.attention_levels == 0:
            raise ValueError(
                "samudra_axial without attention is the control: use type: samudra"
            )
        return self

    def build_network(self, spec: NetworkSpec) -> sam.models.Samudra:
        # Samudra's network for the data's channels, with its U-Net changed
        # through the stages.
        network = super().build_network(spec)
        assert isinstance(network, sam.models.Samudra)
        unet = network.unet
        n = self.attention_levels
        if n > unet.num_steps:
            raise ValueError(
                f"attention_levels ({n}) exceeds the U-Net's {unet.num_steps} levels"
            )
        stages: list[sam.models.DownLevel | sam.models.UpLevel | sam.models.MiddleStage]
        stages = [*unet.levels[unet.num_steps - n :], *unet.up_levels[:n]]
        if self.attention_in_middle:
            stages.append(unet.middle)
        for stage in stages:
            attention = AxialAttention(stage.channels, self.attention_heads)
            # Library gap: a stage can replace its block but not append to it, so
            # the block moves into an nn.Sequential and its parameters gain a
            # `.0.` in their names: a control checkpoint no longer loads.
            stage.block = nn.Sequential(stage.block, attention.start_as_identity())
        return network
