# SPDX-FileCopyrightText: 2026 Samudra Authors
#
# SPDX-License-Identifier: Apache-2.0

"""Checks of memory.py's network and weights, on a tiny U-Net.

uv run pytest experiments/lstm-vs-samudra2/test_memory.py

Whether memory carries is the emulator's contract, checked in test_common.py.
The end-to-end check uses the mock OM4 data the root test suite caches; it is
skipped until a root test (e.g. tests/test_trainer.py) has built that cache.
"""

import csv
from datetime import timedelta
from typing import Any, cast

import common
import memory
import pytest
import torch
import xarray as xr
from fixtures import DATA, TINY_UNET, train_and_save

from samudra.config import JulianDate, TrainConfig
from samudra.utils.multiton import MultitonScope

CTX = cast(Any, None)  # The tiny network uses no grid context.
LEVELS, HIDDEN = 3, 128


def _with_memory(control) -> memory.UNetWithMemory:
    samudra = control.network
    cells = memory.memory_cells(samudra.unet, LEVELS, HIDDEN)
    return memory.UNetWithMemory(samudra, cells).eval()


def test_the_cells_start_as_the_identity_whatever_their_state(
    make_control, make_inputs
):
    control = make_control().eval()
    network = _with_memory(control)
    history, forcing = make_inputs(0)
    with torch.no_grad():
        expected = control.network(history, forcing, CTX)
        fresh, states = network(history, forcing, CTX, None)
        noisy = tuple(2 * torch.rand_like(h) - 1 for h in states)
        carried, _ = network(history, forcing, CTX, noisy)
    torch.testing.assert_close(fresh, expected, rtol=0, atol=0)
    torch.testing.assert_close(carried, expected, rtol=0, atol=0)


def test_the_state_stays_within_one_over_a_long_rollout(make_control, make_inputs):
    network = _with_memory(make_control())
    with torch.no_grad():
        for cell in network.cells:
            cast(memory.MinConvGRU, cell).readout.weight.normal_(std=0.5)
        states: tuple[torch.Tensor, ...] | None = None
        for step in range(200):
            history, forcing = make_inputs(step)
            _, states = network(100 * history, 100 * forcing, CTX, states)
    # Within [-1, 1]: in float32, tanh of a large input is exactly ±1.
    assert states is not None
    assert all(bool((h.abs() <= 1).all()) for h in states)


def test_the_controls_weights_start_a_memory_arm_and_others_do_not(
    make_control, tmp_path
):
    trained = make_control()
    path = tmp_path / "control.pt"
    torch.save({"format_version": 1, "model": trained.state_dict()}, path)
    config = memory.UNetMemoryConfig.model_validate(
        {"checkpointing": None, "unet": TINY_UNET, "init_from": str(path)}
    )
    mem = config.build(cast(Any, DATA))
    assert isinstance(mem, common.Recurrent) and mem.carry
    loaded = cast(memory.UNetWithMemory, mem.network).samudra.state_dict()
    for name, value in trained.network.state_dict().items():
        torch.testing.assert_close(loaded[name], value)

    stray = {**trained.state_dict(), "extra.weight": torch.zeros(1)}
    torch.save({"format_version": 1, "model": stray}, path)
    with pytest.raises(RuntimeError, match="state_dict"):
        config.build(cast(Any, DATA))


def test_a_trained_memory_arm_forecasts_through_the_inference_window(
    mock_overrides, tmp_path
):
    model = {
        "type": "unet_memory",
        "unet": {"ch_width": [4, 4, 4, 4], "dilation": [1] * 4, "n_layers": [1] * 4},
    }
    with MultitonScope():
        run = train_and_save(
            tmp_path, [*mock_overrides, "--experiment.name=mem"], "memory", model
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
    source = TrainConfig.from_yaml_and_cli([str(run / "config.yaml")]).data.sources[0]
    window = source.inference_time
    assert window is not None
    assert isinstance(window.start, JulianDate) and isinstance(window.end, JulianDate)
    start, end = window.start.datetime, window.end.datetime
    times = rollout.indexes["time"]
    # The whole window, to within one five-day step of its end.
    assert start <= times[0] and end - timedelta(days=5) <= times[-1] <= end
    assert rollout.attrs["model"] == "unet_memory"
    assert rollout["thetao"].dims == ("time", "lev", "y", "x")
    # One state record per cell per call: a call per forecast step.
    records = list(csv.DictReader(stats.open()))
    assert len(records) == LEVELS * rollout.sizes["time"]
    assert all(0 <= float(r["h_saturated"]) <= 1 for r in records)
