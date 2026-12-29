# SPDX-FileCopyrightText: 2026 Samudra Authors
#
# SPDX-License-Identifier: Apache-2.0

"""Checks of backbone.py's network, at toy size.

uv run pytest experiments/lstm-vs-samudra2/test_backbone.py

Whether the latent carries is the emulator's contract, checked in test_common.py.
"""

import csv
from typing import Any, cast

import backbone
import common
import torch
import xarray as xr
from fixtures import train_and_save

from samudra.utils.multiton import MultitonScope

CTX = cast(Any, None)
TINY = {"widths": (8, 12, 16), "forcing_widths": (4, 4, 8), "dilations": (1, 2)}


def _network(history: torch.Tensor, forcing: torch.Tensor) -> backbone.LatentLSTM:
    """The latent arm's network, for inputs of two steps like these."""
    torch.manual_seed(0)
    config = backbone.LatentLSTMConfig.model_validate(TINY)
    network = config.build_network(
        prog_channels=history.shape[1],
        boundary_channels=forcing.shape[1],
        out_channels=history.shape[1] // 2,
        input_steps=2,
        grid_sizes=None,
    )
    return network.eval()


def test_a_latent_replaces_the_history(make_inputs):
    history, forcing = make_inputs(0)
    network = _network(history, forcing)
    other, _ = make_inputs(1)
    with torch.no_grad():
        first, latent = network(history, forcing, CTX, None)
        from_other, _ = network(other, forcing, CTX, None)
        a, _ = network(history, forcing, CTX, latent)
        b, _ = network(other, forcing, CTX, latent)
    assert not torch.equal(first, from_other)  # Starting fresh, the history counts.
    torch.testing.assert_close(a, b, rtol=0, atol=0)  # Given a latent, it doesn't.


def test_the_network_is_periodic_in_longitude(make_inputs):
    """Rolling the inputs by a multiple of the latent grid's spacing rolls the output."""
    history, forcing = make_inputs(0)
    network = _network(history, forcing)
    shift = 8  # Two latent cells.
    with torch.no_grad():
        a, _ = network(history, forcing, CTX, None)
        b, _ = network(history.roll(shift, -1), forcing.roll(shift, -1), CTX, None)
    torch.testing.assert_close(b, a.roll(shift, -1), rtol=1e-4, atol=1e-5)


def test_the_anchored_arm_trains_forecasts_and_logs_its_state(mock_overrides, tmp_path):
    # The anchored arm: a capped forget gate, and the consistency objective.
    model = {"type": "latent_lstm", "forget_max": 1 - 1 / 64, **TINY}
    objective = '--objective={"type": "consistent_rollout", "checkpoint_steps": true}'
    with MultitonScope():
        run = train_and_save(
            tmp_path,
            [*mock_overrides, "--experiment.name=lat", objective],
            "backbone",
            model,
        )
    stats = tmp_path / "fc" / "state.csv"
    common.run_forecast(
        run / "config.yaml",
        str(run / "saved_nets" / "ema_ckpt.pt"),
        tmp_path / "fc",
        None,
        mock_overrides,
        state_stats=stats,
    )

    rollout = xr.open_zarr(tmp_path / "fc" / "predictions.zarr", decode_timedelta=False)
    assert rollout.attrs["model"] == "latent_lstm"
    records = list(csv.DictReader(stats.open()))
    assert len(records) == rollout.sizes["time"]
    assert all(abs(float(r["h_rms"])) <= 1 for r in records)
    assert all(float(r["forget_mean"]) <= 1 - 1 / 64 for r in records)
