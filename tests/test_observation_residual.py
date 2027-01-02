# SPDX-FileCopyrightText: 2026 Samudra Authors
# SPDX-License-Identifier: Apache-2.0
"""The scaled residual head in observation training (model.residual)."""

import numpy as np
import pytest
import torch
import xarray as xr

from samudra.models.surface_initialized import SurfaceInitializedConfig
from samudra.observations.config import ObservationTrainConfig
from samudra.observations.constants import (
    CONTEXT_CHANNELS,
    OBSERVATION_FORCING_CHANNELS,
    PROFILE_NAMES,
    STATE_NAMES,
)
from samudra.observations.losses import balanced_loss
from samudra.observations.samples import Samples
from tests.test_observation_baseline_normalization import (
    load_script,
    om4_statistics,
    prepared_months,
)

TAU = np.linspace(0.5, 1.5, len(STATE_NAMES))


def write_increment_rms(path, over="wet") -> None:
    """An OM4-style store: one scalar per channel, as make_norm_datasets writes."""
    store = xr.Dataset(
        {n: xr.DataArray(np.float32(t)) for n, t in zip(STATE_NAMES, TAU)}
    )
    store.attrs["over"] = over
    store.to_zarr(path, mode="w", consolidated=True)


@pytest.fixture
def samples(tmp_path) -> Samples:
    prepared_months(tmp_path)
    om4_statistics(tmp_path / "om4")
    load_script("data/prepare_observation_normalization.py").prepare_normalization(
        tmp_path, om4=tmp_path / "om4"
    )
    write_increment_rms(tmp_path / "OM4_increment_rms.zarr")
    return Samples(
        tmp_path,
        torch.device("cpu"),
        increment_rms=tmp_path / "OM4_increment_rms.zarr",
    )


def tiny_model(residual: bool, scale: torch.Tensor | None = None):
    width = {"ch_width": [4], "dilation": [1], "n_layers": [1]}
    model = ObservationTrainConfig.from_yaml("observations/train.yaml").model
    values = model.model_dump()
    for key in ("backbone", "initializer_backbone", "evolution_backbone"):
        if values.get(key) is not None:
            values[key].update(width)
    values.update(residual="increment_rms" if residual else None)
    config = SurfaceInitializedConfig.model_validate(values)
    return config.build(STATE_NAMES, scale)


def test_samples_read_q_as_tau_over_the_runs_std(samples, tmp_path):
    torch.testing.assert_close(
        samples.increment_scale,
        torch.as_tensor(TAU / samples.grid["std"], dtype=torch.float32),
    )
    write_increment_rms(tmp_path / "full_grid.zarr", over="full")
    with pytest.raises(ValueError, match="over wet cells"):
        samples.load_increment_scale(tmp_path / "full_grid.zarr")


def test_the_head_and_its_store_go_together():
    values = ObservationTrainConfig.from_yaml("observations/train.yaml").model_dump()
    values["model"]["residual"] = "increment_rms"
    with pytest.raises(ValueError, match="go together"):
        ObservationTrainConfig.model_validate(values)


def test_a_network_that_predicts_no_change_persists_the_state():
    scale = torch.as_tensor(TAU, dtype=torch.float32)
    residual, whole = tiny_model(True, scale), tiny_model(False)
    states = torch.randn(1, 2, len(STATE_NAMES), 8, 16)
    forcing = torch.randn(1, 3, OBSERVATION_FORCING_CHANNELS, 8, 16)
    contexts = torch.randn(1, 3, CONTEXT_CHANNELS, 8, 16)
    mask = torch.ones(len(STATE_NAMES), 8, 16, dtype=torch.bool)
    mask[:, 0, :4] = False
    for model in (residual, whole):
        with torch.no_grad():
            for parameter in model.evolution.parameters():
                parameter.zero_()
        model.eval()
    predictions, _ = residual.continue_forecast(
        states, forcing, contexts, mask, domain="observation"
    )
    persisted = (states[:, -1] * mask).unsqueeze(1).expand_as(predictions)
    torch.testing.assert_close(predictions, persisted, rtol=0, atol=0)
    predictions, _ = whole.continue_forecast(
        states, forcing, contexts, mask, domain="observation"
    )
    assert not predictions.any()


def test_whole_state_and_residual_checkpoints_do_not_cross_load():
    residual = tiny_model(True, torch.as_tensor(TAU, dtype=torch.float32))
    whole = tiny_model(False)
    with pytest.raises(RuntimeError, match="residual"):
        whole.load_state_dict(residual.state_dict())
    with pytest.raises(RuntimeError, match="residual"):
        residual.load_state_dict(whole.state_dict())


def test_forecast_losses_are_compared_in_the_heads_units(samples):
    """Doubling the units quarters every forecast term; initializer terms take none."""
    torch.manual_seed(0)
    steps, (height, width) = 6, samples.mask.shape[-2:]
    prediction = torch.randn(1, steps, len(STATE_NAMES), height, width)
    sample = {
        "month_weights": torch.full((steps,), 1 / steps),
        "interior": torch.randn(1, len(PROFILE_NAMES), height, width),
        "raw_surface": torch.randn(1, steps, 2, height, width),
    }
    ones = torch.ones(len(STATE_NAMES))
    unit = samples.forecast_losses(prediction, sample, ones)
    doubled = samples.forecast_losses(prediction, sample, 2 * ones)
    for name in ("monthly_ts", "sst", "ssh"):
        torch.testing.assert_close(doubled[name], unit[name] / 4)
    # The OM4 and CM4 forecast term.
    target = torch.randn_like(prediction)
    weights = samples.mask * samples.area
    torch.testing.assert_close(
        balanced_loss(prediction, target, weights, STATE_NAMES, units=2 * ones),
        balanced_loss(prediction, target, weights, STATE_NAMES, units=ones) / 4,
    )
