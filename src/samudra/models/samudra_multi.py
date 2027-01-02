# SPDX-FileCopyrightText: 2026 Samudra Authors
#
# SPDX-License-Identifier: Apache-2.0

from typing import TYPE_CHECKING

import torch
from torch import nn
from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import (
    apply_activation_checkpointing,
)

from samudra.constants import Boundary, Prognostic
from samudra.models.modules import (
    Attention,
    FeedForward,
    Perceiver,
    PerceiverDecoder,
    PerceiverEncoder,
)
from samudra.models.modules.unet_backbone import UNetBackbone
from samudra.utils.ctx import StepContext

if TYPE_CHECKING:
    from samudra.config import Checkpointing

_checkpoint_types: tuple[type, ...] = (
    nn.LayerNorm,
    FeedForward,
    nn.Linear,
    Perceiver,
    PerceiverDecoder,
    PerceiverEncoder,
    UNetBackbone,
    Attention,
)


class SamudraMulti(nn.Module):
    """Multi-resolution encoder-processor-decoder model.

    Currently, this model is used only as a physical ocean emulator.
    """

    def __init__(
        self,
        add_3d_coordinates: nn.Module | None,
        encoder: PerceiverEncoder,
        processor: UNetBackbone,
        decoder: PerceiverDecoder,
        checkpointing: "Checkpointing | None",
    ):
        super().__init__()

        self.maybe_add_3d_coordinates = add_3d_coordinates
        self.encoder = encoder
        self.processor = processor
        self.decoder = decoder

        if checkpointing == "all":
            apply_activation_checkpointing(
                self,
                check_fn=lambda m: isinstance(m, _checkpoint_types),
            )

    def forward(
        self, history: Prognostic, forcing: Boundary, ctx: StepContext
    ) -> Prognostic:
        # The history and forcing are carried as separate tensors through the
        # data pipeline, but this encoder still expects a single concatenated
        # input.  The dual-perceiver encoder that fuses them at the token level
        # (enabling cross-resolution) lands in a follow-up PR.
        fts = torch.cat((history, forcing), dim=1)
        if self.maybe_add_3d_coordinates is not None:
            fts = self.maybe_add_3d_coordinates(fts, ctx.grid.input_resolution_cpu)
        fts = self.encoder(fts, ctx.grid.input_resolution_cpu)
        fts = self.processor(fts)
        fts = self.decoder(fts, ctx.grid.output_resolution_cpu)

        # The emulator's autocast (precision: bf16) leaves this in bfloat16.
        fts = fts.to(torch.float32)

        return fts
