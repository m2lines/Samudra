# SPDX-FileCopyrightText: 2026 Samudra Authors
#
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch
import torch.nn as nn
from hypothesis import given, settings
from hypothesis import strategies as st

from samudra.config import BlockConfig, UNetBackboneConfig
from samudra.models.modules.blocks import ConvNeXtBlock, DropPath, PointwiseLinear
from samudra.models.modules.padding import GlobePadding, Padding


@given(
    in_ch=st.integers(min_value=1, max_value=64),
    out_ch=st.integers(min_value=1, max_value=64),
    batch=st.integers(min_value=1, max_value=4),
    height=st.integers(min_value=1, max_value=16),
    width=st.integers(min_value=1, max_value=16),
)
@settings(max_examples=20)
def test_pointwise_linear_equivalent_to_conv1x1(
    in_ch: int, out_ch: int, batch: int, height: int, width: int
):
    """PointwiseLinear produces the same output as Conv2d(kernel_size=1)
    for arbitrary channel counts and spatial dimensions."""
    pw = PointwiseLinear(in_ch, out_ch)
    conv = nn.Conv2d(in_ch, out_ch, kernel_size=1)

    with torch.no_grad():
        conv.weight.copy_(pw.linear.weight.unsqueeze(-1).unsqueeze(-1))
        assert conv.bias is not None and pw.linear.bias is not None
        conv.bias.copy_(pw.linear.bias)

    x = torch.randn(batch, in_ch, height, width)
    torch.testing.assert_close(pw(x), conv(x))


@pytest.mark.parametrize("pointwise_linear", [True, False])
def test_convnext_block_backward_pass(pointwise_linear: bool):
    """Both modes support backward pass without errors."""
    block = ConvNeXtBlock(
        in_channels=16,
        out_channels=32,
        kernel_size=3,
        dilation=1,
        n_layers=1,
        pointwise_linear=pointwise_linear,
    )
    x = torch.randn(2, 16, 8, 10, requires_grad=True)
    y = block(x)
    y.sum().backward()
    assert x.grad is not None
    assert x.grad.shape == x.shape


class TestDropPath:
    def test_no_op_during_eval(self):
        """During eval, skip connections always pass through regardless of drop_prob."""
        drop_path = DropPath(drop_prob=1.0)
        drop_path.eval()
        skip = torch.randn(4, 16, 8, 8)
        torch.testing.assert_close(drop_path(skip), skip)

    def test_drop_prob_one_zeros_all_skip_connections(self):
        """With drop_prob=1.0, all skip connections are zeroed out,
        forcing the model to rely entirely on the trunk (deep path)."""
        drop_path = DropPath(drop_prob=1.0)
        drop_path.train()

        trunk = torch.randn(4, 16, 8, 8)
        skip = torch.randn(4, 16, 8, 8)

        output = trunk + drop_path(skip)
        torch.testing.assert_close(output, trunk)

    def test_gradient_flows_through_trunk_when_skip_dropped(self):
        """When skip connections are dropped, gradients must still flow
        through the trunk (the deep/bottleneck path)."""
        drop_path = DropPath(drop_prob=1.0)
        drop_path.train()

        trunk = torch.randn(2, 16, 8, 8, requires_grad=True)
        skip = torch.randn(2, 16, 8, 8, requires_grad=True)

        output = trunk + drop_path(skip)
        output.sum().backward()

        assert trunk.grad is not None, "Gradient must flow through the trunk."
        assert skip.grad is not None, "Skip should still get a (zero) gradient."
        # Trunk gradient should be all ones (d/d(trunk) of sum(trunk + 0))
        torch.testing.assert_close(trunk.grad, torch.ones_like(trunk))
        # Skip gradient should be all zeros (dropped)
        torch.testing.assert_close(skip.grad, torch.zeros_like(skip))


def test_a_block_is_its_input_plus_its_branch():
    block = ConvNeXtBlock(in_channels=8, out_channels=8, dilation=2).eval()
    x = torch.randn(2, 8, 6, 10)
    assert torch.equal(block(x), x + block.branch(x))


@pytest.mark.parametrize("pointwise_linear", [True, False])
def test_a_block_started_as_identity_returns_its_input(pointwise_linear: bool):
    block = ConvNeXtBlock(
        in_channels=8, out_channels=8, pointwise_linear=pointwise_linear
    ).start_as_identity()
    x = torch.randn(2, 8, 6, 10)
    assert torch.equal(block(x), x)


def test_only_a_block_of_one_width_can_start_as_identity():
    with pytest.raises(ValueError, match="projects its input"):
        ConvNeXtBlock(in_channels=8, out_channels=16).start_as_identity()


class _RecordingPadding(Padding):
    """Pads as the default does, and records the width of each call."""

    def __init__(self) -> None:
        super().__init__()
        self.widths: list[int] = []
        self.globe = GlobePadding("circular")

    def forward(self, x: torch.Tensor, n: int) -> torch.Tensor:
        self.widths.append(n)
        return self.globe(x, n)


def test_a_block_pads_each_spatial_convolution_through_its_padding():
    by_name = ConvNeXtBlock(in_channels=8, out_channels=16, dilation=2).eval()
    recording = _RecordingPadding()
    by_object = ConvNeXtBlock(
        in_channels=8, out_channels=16, dilation=2, pad=recording
    ).eval()
    by_object.load_state_dict(by_name.state_dict())
    x = torch.randn(2, 8, 6, 10)
    assert torch.equal(by_object(x), by_name(x))
    assert recording.widths


def test_a_unet_pads_through_its_padding_and_keeps_no_state_for_it():
    config = UNetBackboneConfig(ch_width=[8, 16], dilation=[1, 2], n_layers=[1, 1])
    by_name = config.build(in_channels=3, pad="circular", checkpointing=None)
    recording = _RecordingPadding()
    by_object = config.build(in_channels=3, pad=recording, checkpointing=None)
    by_object(torch.randn(1, 3, 8, 16))
    assert recording.widths
    assert by_object.state_dict().keys() == by_name.state_dict().keys()


def test_a_padding_mode_is_checked_when_built():
    with pytest.raises(ValueError, match="mode"):
        GlobePadding("circulr")


def test_a_norm_factory_builds_each_of_a_blocks_normalizations():
    block = ConvNeXtBlock(
        in_channels=8,
        out_channels=8,
        upscale_factor=2,
        norm=lambda channels: nn.GroupNorm(4, channels),
    )
    norms = [m for m in block.modules() if isinstance(m, nn.GroupNorm)]
    assert [norm.num_channels for norm in norms] == [16, 16]


def test_a_unet_builds_more_blocks_like_its_own():
    config = UNetBackboneConfig(
        ch_width=[8, 16],
        dilation=[1, 2],
        n_layers=[1, 1],
        core_block=BlockConfig(norm="instance"),
    )
    unet = config.build(in_channels=3, pad="circular", checkpointing=None)
    block = unet.create_block(
        in_channels=16,
        out_channels=16,
        dilation=2,
        n_layers=1,
        pad=unet.padding,
        checkpoint_simple=False,
    )
    assert type(block) is type(unet.layers[0])
    assert any(isinstance(m, nn.InstanceNorm2d) for m in block.modules())
