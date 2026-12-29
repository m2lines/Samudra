# SPDX-FileCopyrightText: 2026 Samudra Authors
#
# SPDX-License-Identifier: Apache-2.0

"""Checks of backbone.py's network, at toy size.

uv run pytest experiments/lstm-vs-samudra2/test_backbone.py

Whether the latent carries is the emulator's contract, checked in test_common.py.
"""

import csv
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import backbone
import torch
import xarray as xr

from samudra.emulator import Emulator
from samudra.utils.multiton import MultitonScope

CTX = cast(Any, None)
ROOT = Path(__file__).parents[2]
TINY = backbone.Sizes(widths=(8, 12, 16), forcing_widths=(4, 4, 8), dilations=(1, 2))


def _network(history: torch.Tensor, forcing: torch.Tensor) -> backbone.LatentLSTM:
    """The latent arm's network, for inputs of two steps like these."""
    torch.manual_seed(0)
    channels, forcings = history.shape[1] // 2, forcing.shape[1] // 2
    configured = Emulator(torch.nn.Identity(), out_channels=channels, input_steps=2)
    data = SimpleNamespace(
        layout=SimpleNamespace(
            prognostic_var_names=["a"] * channels, boundary_var_names=["f"] * forcings
        )
    )
    emulator = backbone.build(backbone.ARMS["latent"], configured, data, TINY)
    return cast(backbone.LatentLSTM, emulator.network).eval()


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


def test_a_trained_latent_arm_forecasts_and_logs_its_state(mock_overrides, tmp_path):
    config = ROOT / "tests" / "configs" / "train_default.yaml"
    with MultitonScope():
        backbone.train(
            "latent", None, [*mock_overrides, "--experiment.name=lat"], config, TINY
        )
    weights = tmp_path / "lat" / "saved_nets" / "ema_ckpt.pt"
    stats = tmp_path / "fc" / "state.csv"

    backbone.forecast(
        "latent",
        str(weights),
        tmp_path / "fc",
        None,
        mock_overrides,
        config=config,
        state_stats=stats,
        sizes=TINY,
    )

    rollout = xr.open_zarr(tmp_path / "fc" / "predictions.zarr", decode_timedelta=False)
    assert rollout.attrs["arm"] == "latent"
    records = list(csv.DictReader(stats.open()))
    assert len(records) == rollout.sizes["time"]
    assert all(abs(float(r["h_rms"])) <= 1 for r in records)
