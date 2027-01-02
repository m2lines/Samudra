# SPDX-FileCopyrightText: 2026 Samudra Authors
#
# SPDX-License-Identifier: Apache-2.0

"""The Colab quickstart's step-6 model, verbatim, as a plugin file."""

import torch
from torch import nn

import samudra as sam


class TinyConv(nn.Module):
    def __init__(self, in_channels, out_channels, width):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, width, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(width, out_channels, 3, padding=1),
        )

    def forward(self, history, forcing, ctx):
        return self.net(torch.cat([history, forcing], dim=1))


@sam.register_model("tiny_conv")
class TinyConvConfig(sam.config.BaseModelConfig):
    width: int = 64

    def build_network(self, spec):
        # spec describes the data: channel counts, grid shapes, and grid type.
        return TinyConv(
            spec.history_channels + spec.forcing_channels, spec.out_channels, self.width
        )
