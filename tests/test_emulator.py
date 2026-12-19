# SPDX-FileCopyrightText: 2026 Samudra Authors
#
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace
from typing import Any, cast

import numpy as np
import pytest
import torch
import xarray as xr

from samudra.config import TrainConfig
from samudra.data import OceanData
from samudra.emulator import CHECKPOINT_FORMAT, Emulator, migrate_checkpoint
from samudra.utils.ctx import BatchGrid
from samudra.utils.writer import predictions_dataset
from tests.conftest import DEFAULT_CONFIG


class OnesNetwork(torch.nn.Module):
    def forward(self, prognostic, boundary, ctx):
        return torch.ones_like(prognostic)


def test_step_zeroes_land_in_the_network_output():
    wet = torch.tensor([[[True, False], [False, True]], [[True, True], [False, False]]])
    resolution = (torch.arange(2.0), torch.arange(2.0))
    emulator = Emulator(OnesNetwork(), out_channels=2, input_steps=1)

    out = emulator.step(
        torch.zeros(1, 2, 2, 2),
        torch.zeros(1, 1, 2, 2),
        BatchGrid(wet, resolution, resolution),
    )

    torch.testing.assert_close(out, wet.float().unsqueeze(0))


class Persistence(torch.nn.Module):
    """Predicts the newest input state for every output step."""

    def __init__(self, channels: int, output_steps: int) -> None:
        super().__init__()
        self.channels = channels
        self.output_steps = output_steps

    def forward(self, prognostic, boundary, ctx):
        return prognostic[:, -self.channels :].repeat(1, self.output_steps, 1, 1)


def _validation_data(cfg: TrainConfig) -> OceanData:
    bundle = cfg.data.build(
        data_root=cfg.experiment.resolved_data_root, include_inference=False
    )
    return OceanData(
        bundle,
        cfg.data.loading,
        input_steps=cfg.data.input_steps,
        output_steps=cfg.data.output_steps,
        normalize_before_mask=cfg.data.normalize_before_mask,
        masked_fill_value=cfg.data.masked_fill_value,
    )


def _persistence(data: OceanData) -> Emulator:
    channels = len(data.layout.prognostic_var_names)
    return Emulator(
        Persistence(channels, data.output_steps),
        out_channels=channels * data.output_steps,
        input_steps=data.input_steps,
    )


@pytest.mark.parametrize("config_name", [DEFAULT_CONFIG], indirect=True)
def test_forecast_is_in_physical_units_from_the_start_time(train_config):
    data = _validation_data(train_config)
    emulator = _persistence(data).train()
    time = data.validation_source.time
    start_index = data.input_steps  # leaves room for the input history

    forecast = emulator.forecast(data, steps=2, start=time.values[start_index])

    # Persistence repeats the start state, in physical units, with dry cells
    # missing and the times that follow the start.
    names = data.layout.prognostic_var_names
    state = data.validation_source.read(np.array([start_index]), names)
    wet = data.validation_source.masks.prognostic.numpy()
    state = np.where(wet, np.asarray(state).reshape(1, *wet.shape), np.nan)
    expected_time = time.isel(time=[start_index + 1, start_index + 2])
    expected = predictions_dataset(
        np.concatenate([state, state]),
        expected_time,
        coords=data.validation_source.coordinates(),
        data_layout=data.layout,
    )
    # The mock data's means are ~2e4, so normalizing and back in float32 is
    # exact only to a few units in the last place there.
    xr.testing.assert_allclose(forecast, expected, rtol=1e-5, atol=1e-2)
    assert emulator.training


@pytest.mark.parametrize("config_name", [DEFAULT_CONFIG], indirect=True)
def test_forecast_rejects_a_start_or_length_outside_the_split(train_config):
    data = _validation_data(train_config)
    emulator = _persistence(data)
    time = data.validation_source.time

    with pytest.raises(ValueError, match="not a time in the validation split"):
        emulator.forecast(data, steps=1, start="1900-01-01")
    with pytest.raises(ValueError, match="fewer than"):
        emulator.forecast(data, steps=time.size, start=None)


class ZerosNetwork(torch.nn.Module):
    def forward(self, prognostic, boundary, ctx):
        return torch.zeros_like(prognostic[:, -2:])


def test_for_data_with_residual_predicts_increments_on_the_newest_state():
    data = SimpleNamespace(
        layout=SimpleNamespace(prognostic_var_names=("a", "b")),
        input_steps=2,
        output_steps=1,
        out_channels=2,
    )
    emulator = Emulator.for_data(ZerosNetwork(), cast(Any, data), residual=True)
    wet = torch.ones(2, 2, 2, dtype=torch.bool)
    resolution = (torch.arange(2.0), torch.arange(2.0))
    history = torch.arange(16.0).reshape(1, 4, 2, 2)

    out = emulator.step(
        history, torch.zeros(1, 2, 2, 2), BatchGrid(wet, resolution, resolution)
    )

    # A zero increment leaves the newest of the two input states.
    torch.testing.assert_close(out, history[:, 2:])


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
