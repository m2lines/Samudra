# SPDX-FileCopyrightText: 2026 Samudra Authors
#
# SPDX-License-Identifier: Apache-2.0

"""The U-Net's stages: what code that changes a U-Net can rely on."""

import dataclasses
from typing import Any, cast

import pytest
import torch
import torch.nn.functional as F
import torch.utils._pytree as pytree
from torch import nn

from samudra.config import SamudraConfig, UNetBackboneConfig
from samudra.emulator import Emulator
from samudra.models import CoreBlock, Samudra, UNetBackbone, UNetFeatures, Upsample
from samudra.models.samudra import samudra2
from samudra.utils.ctx import BatchGrid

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
        up.block = nn.Sequential(
            Conditioning(static, up.skip_channels),
            up.block,
            Conditioning(static, up.channels),
        )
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


LEVELS = [
    UNetBackboneConfig(ch_width=[4], dilation=[2], n_layers=[1]),
    UNetBackboneConfig(ch_width=[4, 6, 8], dilation=[1, 2, 4], n_layers=[1, 1, 1]),
]


@pytest.mark.parametrize("config", LEVELS, ids=["one-level", "three-levels"])
def test_stages_report_their_modules_widths_and_dilations(config: UNetBackboneConfig):
    model = config.build(in_channels=3, pad="circular", checkpointing=None)
    widths = [3, *config.ch_width]
    for level, a, b, d in zip(model.levels, widths, widths[1:], config.dilation):
        assert (level.block.in_channels, level.block.out_channels) == (a, b)
        assert (level.channels, level.dilation) == (b, d)
    assert model.middle.channels == model.middle.block.out_channels == widths[-1]
    assert model.middle.dilation == config.dilation[-1]
    for up in model.up_levels:
        assert up.block.in_channels == up.skip_channels
        assert up.block.out_channels == up.channels
    assert [up.skip_channels for up in model.up_levels] == widths[:0:-1]
    # An odd grid: pooling floors it, and the merges pad back to each skip's.
    assert model(torch.randn(1, 3, 15, 64)).shape == (1, widths[1], 15, 64)


@pytest.mark.parametrize("config", LEVELS, ids=["one-level", "three-levels"])
def test_checkpoints_keep_the_unets_parameter_names(config: UNetBackboneConfig):
    # Checkpoints from before the U-Net had stages name every parameter by
    # its index in `layers`, laid out as below; the stages and merges must not
    # add or move any.
    model = config.build(in_channels=3, pad="circular", checkpointing=None)
    n = len(config.ch_width)
    kinds = [
        "block"
        if isinstance(m, CoreBlock)
        else "up"
        if isinstance(m, Upsample)
        else "down"
        for m in model.layers
    ]
    assert kinds == ["block", "down"] * n + ["block"] + ["up", "block"] * n
    assert all(key.startswith("layers.") for key in model.state_dict())


def test_a_network_is_its_head_after_its_unet_after_its_embedding():
    torch.manual_seed(0)
    network = SamudraConfig(unet=CONFIG).build_network(
        prog_channels=2,
        boundary_channels=1,
        out_channels=2,
        input_steps=1,
        grid_sizes=[(16, 32)],
    )
    assert isinstance(network, Samudra)
    network.eval()
    prognostic, boundary = torch.randn(2, 2, 16, 32), torch.randn(2, 1, 16, 32)
    with torch.no_grad():
        fts = network.embed(prognostic, boundary, None)  # type: ignore[arg-type]
        composed = network.head(network.unet(fts))
        assert torch.equal(composed, network(prognostic, boundary, None))  # type: ignore[arg-type]


def test_a_bf16_samudra_runs_its_unet_in_bfloat16_and_its_head_in_float32():
    network = SamudraConfig(unet=CONFIG).build_network(
        prog_channels=2,
        boundary_channels=1,
        out_channels=2,
        input_steps=1,
        grid_sizes=[(16, 32)],
    )
    emulator = Emulator(
        network, out_channels=2, input_steps=1, output_steps=1, precision="bf16"
    )
    dtypes: dict[str, torch.dtype] = {}
    for name in ("unet", "decoder"):
        getattr(network, name).register_forward_hook(
            lambda module, args, out, name=name: dtypes.__setitem__(name, out.dtype)
        )
    grid = (torch.zeros(16), torch.zeros(32))
    ctx = BatchGrid(torch.ones(2, 16, 32, dtype=torch.bool), grid, grid)

    with torch.no_grad():
        emulator.step(
            emulator.start(torch.randn(1, 2, 16, 32), ctx),
            torch.randn(1, 1, 16, 32),
            ctx,
        )

    assert dtypes == {"unet": torch.bfloat16, "decoder": torch.float32}


@pytest.mark.parametrize("setting", ["precision", "use_bfloat16"])
def test_samudra2_refuses_a_precision_that_belongs_to_the_emulator(setting):
    with pytest.raises(ValueError, match="Emulator.for_data"):
        samudra2(cast(Any, None), **{setting: "bf16"})
