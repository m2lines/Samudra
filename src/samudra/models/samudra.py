# SPDX-FileCopyrightText: 2026 Samudra Authors
#
# SPDX-License-Identifier: Apache-2.0

from typing import TYPE_CHECKING, Any

import torch
import torch.nn as nn
import torch.utils.checkpoint

from samudra.constants import Boundary, GridSize, Prognostic
from samudra.models.modules.padding import Padding, as_padding
from samudra.models.modules.unet_backbone import UNetBackbone
from samudra.utils.ctx import BatchGrid

if TYPE_CHECKING:
    from samudra.data import OceanData


class Samudra(nn.Module):
    """Samudra ocean emulator using a ConvNeXt U-Net backbone.

    Implements the Samudra (and Samudra 2) network architecture for
    single-scale ocean emulation. Wrap it in an ``Emulator`` to roll it out.
    The emulator sets its precision (``Emulator.autocast``); the output
    convolution always runs in float32.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        last_kernel_size: int,
        pad: str | Padding,
        unet: UNetBackbone,
        pos_channels: int,
        add_3d_coordinates: nn.Module | None,
        grid_size: GridSize,
    ):
        super().__init__()
        if last_kernel_size % 2 == 0:
            raise ValueError(f"last_kernel_size must be odd, got {last_kernel_size}")
        self.N_pad = (last_kernel_size - 1) // 2
        self.padding = as_padding(pad)

        if pos_channels > 0:
            self.positional_params = nn.Parameter(torch.empty(pos_channels, *grid_size))
            nn.init.normal_(self.positional_params, mean=0.0, std=1e-5)
        else:
            self.register_parameter("positional_params", None)

        self.add_3d_coordinates = add_3d_coordinates
        self.unet = unet
        self.decoder = nn.Conv2d(unet.out_channels, out_channels, last_kernel_size)

    def forward(
        self, prognostic: Prognostic, boundary: Boundary, ctx: BatchGrid
    ) -> Prognostic:
        return self.head(self.unet(self.embed(prognostic, boundary, ctx)))

    def embed(
        self, prognostic: Prognostic, boundary: Boundary, ctx: BatchGrid
    ) -> torch.Tensor:
        """The U-Net's input: the states and forcing stacked by channel, with
        any positional and coordinate channels.
        """
        # Samudra is a single-scale model; fuse prognostic + boundary into
        # the single channel-stacked input its backbone expects.
        fts = torch.cat((prognostic, boundary), dim=1)
        if self.positional_params is not None:
            pos = self.positional_params.unsqueeze(0).expand(fts.shape[0], -1, -1, -1)
            fts = torch.cat([fts, pos], dim=1)

        if self.add_3d_coordinates is not None:
            fts = self.add_3d_coordinates(fts, ctx.input_resolution_cpu)
        return fts

    def head(self, fts: torch.Tensor) -> Prognostic:
        """The output convolution, in float32, from the U-Net's output.

        It opts out of any autocast around the network, so a bfloat16 model
        still writes its output at full precision.
        """
        with torch.autocast(fts.device.type, enabled=False):
            fts = self.padding(fts, self.N_pad)
            # TODO(jder): would be nice to keep inputs in bfloat16 and
            # have the convolution use float32 internally & in output dtype.
            return self.decoder(fts.to(torch.float32))


# Samudra 2's architecture, as in the samudra_om4_v2 preset's model.yaml.
SAMUDRA2: dict[str, Any] = {
    "checkpointing": "all",
    "last_kernel_size": 3,
    "pad": "circular",
    "unet": {
        "ch_width": [280, 380, 480, 520],
        "dilation": [1, 2, 4, 8],
        "n_layers": [1, 1, 1, 1],
        "core_block": {
            "block_type": "conv_next_block",
            "kernel_size": 3,
            "activation": "capped_gelu",
            "upscale_factor": 2,
            "norm": "batch",
        },
        "down_sampling_block": "avg_pool",
        "up_sampling_block": "zonally_periodic_upsample",
    },
}


def samudra2(data: "OceanData", **overrides: Any) -> Samudra:
    """Samudra 2's network, sized for ``data``'s variables, steps and grid.

    It is the ConvNeXt U-Net of the ``samudra_om4_v2`` preset. Keyword
    arguments replace fields of its model config (``samudra.config.
    SamudraConfig``), for example ``checkpointing=None`` to keep activations
    in memory, or a whole ``unet={...}``. Wrap it with
    ``Emulator.for_data(network, data)``.
    """
    from samudra.config import SamudraConfig

    for setting in ("precision", "use_bfloat16"):
        if setting in overrides:
            raise ValueError(
                f"{setting} belongs to the emulator, not the network: pass "
                "precision='bf16' to Emulator.for_data"
            )
    config = SamudraConfig.model_validate({**SAMUDRA2, **overrides})
    if config.target.type != "states":
        raise ValueError(
            "the target belongs to the emulator: for increments, pass "
            "target=sam.targets.Increments.for_data(data) to Emulator.for_data"
        )
    layout = data.layout
    network = config.build_network(
        prog_channels=data.input_steps * len(layout.prognostic_var_names),
        boundary_channels=data.input_steps * len(layout.boundary_var_names),
        out_channels=data.out_channels,
        input_steps=data.input_steps,
        grid_sizes=[source.grid_size for source in data.train_sources],
    )
    assert isinstance(network, Samudra)
    return network
