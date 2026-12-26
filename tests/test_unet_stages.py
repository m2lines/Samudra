# SPDX-FileCopyrightText: 2026 Samudra Authors
#
# SPDX-License-Identifier: Apache-2.0

"""The U-Net's stages: what code that changes a U-Net can rely on."""

import dataclasses

import pytest
import torch
import torch.nn.functional as F
import torch.utils._pytree as pytree
from torch import nn

from samudra.config import SamudraConfig, UNetBackboneConfig
from samudra.models import UNetBackbone, UNetFeatures

CONFIG = UNetBackboneConfig(ch_width=[4, 6, 8], dilation=[1, 2, 2], n_layers=[1, 1, 1])


def unet() -> UNetBackbone:
    torch.manual_seed(0)
    return CONFIG.build(in_channels=3, pad="circular", checkpointing=None).eval()


def x() -> torch.Tensor:
    return torch.randn(2, 3, 16, 32, generator=torch.Generator().manual_seed(1))


class Scale(nn.Module):
    def __init__(self, factor: float) -> None:
        super().__init__()
        self.factor = factor

    def forward(self, fts: torch.Tensor) -> torch.Tensor:
        return self.factor * fts


class Conditioning(nn.Module):
    """Adds a static field, mapped to ``channels`` and resized to the input's grid."""

    static: torch.Tensor

    def __init__(self, static: torch.Tensor, channels: int) -> None:
        super().__init__()
        self.register_buffer("static", static, persistent=False)
        self.project = nn.Conv2d(static.shape[1], channels, 1)

    def forward(self, fts: torch.Tensor) -> torch.Tensor:
        return fts + self.project(F.interpolate(self.static, size=fts.shape[-2:]))


class SkipFree(nn.Module):
    """A merge that drops the skip."""

    def forward(self, fts: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        return fts


def test_a_skip_is_its_levels_output_whatever_its_block_is():
    model = unet()
    with torch.no_grad():
        before = model.encode(x()).skips[1]
        model.levels[1].block = nn.Sequential(model.levels[1].block, Scale(2.0))
        after = model.encode(x()).skips[1]
    assert torch.equal(after, 2.0 * before)


def test_a_unet_is_its_decoder_after_its_middle_after_its_encoder():
    model = unet()
    with torch.no_grad():
        features = model.encode(x())
        middle = model.middle.block(features.bottleneck)
        composed = model.decode(dataclasses.replace(features, bottleneck=middle))
        assert torch.equal(composed, model(x()))


def test_a_levels_merge_decides_how_its_skip_joins():
    model = unet()
    model.up_levels[0].merge = SkipFree()
    with torch.no_grad():
        features = model.encode(x())
        coarsest = len(features.skips) - 1  # the first upward level's skip
        skips = list(features.skips)
        skips[coarsest] = torch.randn_like(skips[coarsest])
        perturbed = dataclasses.replace(features, skips=tuple(skips))
        assert torch.equal(model.decode(perturbed), model.decode(features))
        skips[0] = torch.randn_like(skips[0])  # a level that still merges
        perturbed = dataclasses.replace(features, skips=tuple(skips))
        assert not torch.equal(model.decode(perturbed), model.decode(features))


def test_modules_sized_from_the_stages_fit_every_stage():
    model = unet()
    static = torch.randn(1, 2, 16, 32)
    for level in model.levels:
        level.block = nn.Sequential(level.block, Conditioning(static, level.channels))
    model.middle.block = nn.Sequential(
        model.middle.block, Conditioning(static, model.middle.channels)
    )
    for up in model.up_levels:
        up.block = nn.Sequential(Conditioning(static, up.skip_channels), up.block)
    assert model(x()).shape == (2, model.out_channels, 16, 32)


def test_a_stage_is_changed_through_its_modules_not_replaced():
    model = unet()
    with pytest.raises(AttributeError, match="middle.block"):
        model.middle = nn.Identity()  # type: ignore[misc, assignment]


def test_features_are_a_pytree():
    features = unet().encode(x())
    zeros = pytree.tree_map(torch.zeros_like, features)
    assert isinstance(zeros, UNetFeatures)
    assert len(zeros.skips) == len(features.skips)


def test_checkpoints_keep_the_unets_parameter_names():
    # Checkpoints from before the U-Net had stages name every parameter
    # under `layers`; the stages and merges must not add or move any.
    assert all(key.startswith("layers.") for key in unet().state_dict())


def test_a_network_is_its_head_after_its_unet_after_its_embedding():
    torch.manual_seed(0)
    network = SamudraConfig(unet=CONFIG).build_network(
        prog_channels=2,
        boundary_channels=1,
        out_channels=2,
        input_steps=1,
        grid_sizes=[(16, 32)],
    )
    network.eval()
    prognostic, boundary = torch.randn(2, 2, 16, 32), torch.randn(2, 1, 16, 32)
    with torch.no_grad():
        fts = network.embed(prognostic, boundary, None)  # type: ignore[arg-type]
        with network.autocast():
            fts = network.unet(fts)
        composed = network.head(fts)
        assert torch.equal(composed, network(prognostic, boundary, None))  # type: ignore[arg-type]
