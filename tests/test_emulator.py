# SPDX-FileCopyrightText: 2026 Samudra Authors
#
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from samudra.emulator import CHECKPOINT_FORMAT, Emulator, migrate_checkpoint
from samudra.utils.ctx import BatchGrid


class OnesNetwork(torch.nn.Module):
    def forward(self, prognostic, boundary, ctx):
        return torch.ones_like(prognostic)


def test_step_zeroes_land_in_the_network_output():
    wet = torch.tensor([[[True, False], [False, True]], [[True, True], [False, False]]])
    resolution = (torch.arange(2.0), torch.arange(2.0))
    emulator = Emulator(
        OnesNetwork(), out_channels=2, input_steps=1, gradient_detach_interval=0
    )

    out = emulator.step(
        torch.zeros(1, 2, 2, 2),
        torch.zeros(1, 1, 2, 2),
        BatchGrid(wet, resolution, resolution),
    )

    torch.testing.assert_close(out, wet.float().unsqueeze(0))


def test_migrate_checkpoint_moves_format_0_weights_under_network():
    weight, scale = torch.ones(1), torch.ones(2)
    saved = {
        "model": {
            "module.unet.layers.0.weight": weight,
            "decoder.weight": weight,
            "_extra_state": {"residual_head": True},
            "residual._extra_state": {"scale_kind": "none", "scale": scale},
        },
        "ema": {
            "num_updates": 3,
            "ema_params": {"unetlayers0weight": weight, "moduledecoderweight": weight},
        },
        "epoch": 4,
    }

    migrated = migrate_checkpoint(saved)

    assert list(migrated["model"]) == [
        "network.unet.layers.0.weight",
        "network.decoder.weight",
        "_extra_state",
        "residual._extra_state",
    ]
    assert list(migrated["ema"]["ema_params"]) == [
        "networkunetlayers0weight",
        "networkdecoderweight",
    ]
    assert migrated["ema"]["num_updates"] == 3
    assert migrated["epoch"] == 4
    assert migrated["format_version"] == CHECKPOINT_FORMAT
    assert migrate_checkpoint(migrated) is migrated


def test_migrate_checkpoint_rejects_a_newer_format():
    with pytest.raises(ValueError, match="newer samudra"):
        migrate_checkpoint({"format_version": CHECKPOINT_FORMAT + 1, "model": {}})
