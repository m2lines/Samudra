# SPDX-FileCopyrightText: 2026 Samudra Authors
#
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from samudra.emulator import CHECKPOINT_FORMAT, Emulator, migrate_checkpoint
from samudra.targets import Increments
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
        "target._extra_state",
    ]
    assert migrated["model"]["target._extra_state"] == {
        "target": "increments",
        "scale_kind": "none",
        "scale": scale,
    }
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


@pytest.mark.parametrize(
    "marker, record",
    [({"residual_head": False}, {"target": "states"}), (None, None)],
    ids=["recorded_no_head", "unrecorded"],
)
def test_migrate_checkpoint_records_a_format_0_model_without_a_head(marker, record):
    model = {"decoder.weight": torch.ones(1)}
    if marker is not None:
        model["_extra_state"] = marker

    migrated = migrate_checkpoint({"model": model})["model"]

    assert migrated.get("target._extra_state") == record
    assert "_extra_state" not in migrated


def test_increments_encode_inverts_decode():
    target = Increments(
        scale=torch.tensor([0.5, 2.0]), output_steps=2, scale_kind="increment_rms"
    )
    prognostic, output = torch.randn(3, 4, 5, 6), torch.randn(3, 4, 5, 6)

    states = target.decode(prognostic, output)

    torch.testing.assert_close(target.encode(prognostic, states), output)


class TakesNoise(torch.nn.Module):
    def forward(self, prognostic, boundary, ctx, *, noise):
        return torch.zeros_like(prognostic) + noise


def test_step_passes_keyword_inputs_to_the_network():
    emulator = Emulator(
        TakesNoise(), out_channels=1, input_steps=1, gradient_detach_interval=0
    )
    ctx = BatchGrid(
        label_mask=torch.ones(1, 2, 2, dtype=torch.bool),
        input_resolution_cpu=(torch.zeros(2), torch.zeros(2)),
        output_resolution_cpu=(torch.zeros(2), torch.zeros(2)),
    )
    prognostic, boundary = torch.zeros(1, 1, 2, 2), torch.zeros(1, 0, 2, 2)

    out = emulator.step(prognostic, boundary, ctx, noise=torch.tensor(3.0))

    assert bool((out == 3).all())
    with pytest.raises(TypeError, match="unexpected keyword argument 'seed'"):
        emulator.step(prognostic, boundary, ctx, noise=torch.tensor(3.0), seed=1)


def test_a_subclass_of_a_target_records_its_own_kind():
    class Scaled(Increments):
        pass

    one = torch.ones(1)
    assert Increments(scale=one, output_steps=1).get_extra_state()["target"] == (
        "increments"
    )
    assert Scaled(scale=one, output_steps=1).get_extra_state()["target"] == "Scaled"
