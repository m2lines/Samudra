# SPDX-FileCopyrightText: 2026 Samudra Authors
#
# SPDX-License-Identifier: Apache-2.0

"""Checks of memory.py's contract, on a tiny network.

uv run pytest experiments/lstm-vs-samudra2/test_memory.py

The end-to-end check uses the mock OM4 data the root test suite caches; it is
skipped until a root test (e.g. tests/test_trainer.py) has built that cache.
"""

import csv
import importlib.util
import os
from datetime import timedelta
from pathlib import Path
from typing import Any, cast

import pytest
import torch
import xarray as xr

from samudra.config import JulianDate, SamudraConfig, TrainConfig
from samudra.emulator import Emulator, RolloutState
from samudra.utils.multiton import MultitonScope

_spec = importlib.util.spec_from_file_location(
    "memory", Path(__file__).with_name("memory.py")
)
assert _spec is not None and _spec.loader is not None
memory = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(memory)

CHANNELS, FORCING, GRID = 3, 2, (24, 48)
CTX = cast(Any, None)  # The tiny network uses no grid context.


def _control() -> Emulator:
    torch.manual_seed(0)
    config = SamudraConfig.model_validate(
        {
            "checkpointing": None,
            "unet": {
                "ch_width": [8, 12, 16, 16],
                "dilation": [1, 1, 1, 1],  # The tiny grid is too narrow for 8.
                "core_block": {"block_type": "conv_next_block", "norm": "batch"},
            },
        }
    )
    network = config.build_network(
        prog_channels=2 * CHANNELS,
        boundary_channels=2 * FORCING,
        out_channels=CHANNELS,
        input_steps=2,
        grid_sizes=[GRID],
    )
    return Emulator(network, out_channels=CHANNELS, input_steps=2)


def _inputs(seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    generator = torch.Generator().manual_seed(seed)
    history = torch.randn(2, 2 * CHANNELS, *GRID, generator=generator)
    forcing = torch.randn(2, 2 * FORCING, *GRID, generator=generator)
    return history, forcing


def _arm(name: str, control: Emulator) -> Emulator:
    return memory.emulator_for(memory.ARMS[name], None)(control, cast(Any, None))


@pytest.mark.parametrize("arm", ["mem", "reset"])
def test_a_memory_arm_starts_as_the_control(arm):
    control = _control().eval()
    recurrent = _arm(arm, control).eval()
    history, forcing = _inputs(0)
    state = recurrent.start(history, CTX)
    with torch.no_grad():
        for _ in range(3):
            expected, _ = control.predict(RolloutState(state.history), forcing, CTX)
            got, memory_out = recurrent.predict(state, forcing, CTX)
            torch.testing.assert_close(got, expected, rtol=0, atol=0)
            state = RolloutState(state.history, memory_out)


def _with_live_readouts(emulator: Emulator) -> Emulator:
    with torch.no_grad():
        for cell in cast(Any, emulator).cells:
            cell.readout.weight.normal_(std=0.5)
    return emulator.eval()


def test_mem_carries_its_state_and_reset_does_not():
    history, forcing = _inputs(0)
    other, _ = _inputs(1)
    for arm, carries in (("mem", True), ("reset", False)):
        recurrent = _with_live_readouts(_arm(arm, _control()))
        with torch.no_grad():
            # Two rollouts that differ only in their first call's input.
            a = recurrent.predict(recurrent.start(history, CTX), forcing, CTX)[1]
            b = recurrent.predict(recurrent.start(other, CTX), forcing, CTX)[1]
            second_a, _ = recurrent.predict(RolloutState(history, a), forcing, CTX)
            second_b, _ = recurrent.predict(RolloutState(history, b), forcing, CTX)
        assert (not torch.equal(second_a, second_b)) == carries, arm


def test_memory_stays_within_one_over_a_long_rollout():
    recurrent = _with_live_readouts(_arm("mem", _control()))
    history, forcing = _inputs(0)
    state = recurrent.start(100 * history, CTX)
    with torch.no_grad():
        for step in range(200):
            _, mem = recurrent.predict(state, 100 * forcing, CTX)
            state = RolloutState(100 * _inputs(step + 2)[0], mem)
    # Within [-1, 1]: in float32, tanh of a large input is exactly ±1.
    assert all(bool((h.abs() <= 1).all()) for h in state.memory)


def test_the_controls_weights_load_into_a_memory_arm_and_others_do_not(tmp_path):
    control = _control()
    path = tmp_path / "control.pt"
    torch.save({"format_version": 1, "model": control.state_dict()}, path)
    recurrent = _arm("mem", _control())
    memory.load_weights(recurrent, path)
    loaded = recurrent.state_dict()
    for name, value in control.state_dict().items():
        if isinstance(value, torch.Tensor):
            torch.testing.assert_close(loaded[name], value)

    stray = {**control.state_dict(), "extra.weight": torch.zeros(1)}
    torch.save({"format_version": 1, "model": stray}, path)
    with pytest.raises(ValueError, match="doesn't fit"):
        memory.load_weights(recurrent, path)


def test_ema_weights_come_from_a_training_checkpoints_average(tmp_path):
    raw, averaged = _control(), _arm("mem", _control())
    with torch.no_grad():
        for p in averaged.parameters():
            p.normal_()
    ema = {k.replace(".", ""): p.detach() for k, p in averaged.named_parameters()}
    path = tmp_path / "ckpt_6.pt"
    torch.save(
        {
            "format_version": 1,
            "model": _arm("mem", raw).state_dict(),
            "ema": {"ema_params": ema},
        },
        path,
    )

    loaded = _arm("mem", _control())
    memory.load_weights(loaded, path, ema=True)

    for name, p in loaded.named_parameters():
        torch.testing.assert_close(p, dict(averaged.named_parameters())[name])
    with pytest.raises(ValueError, match="no EMA"):
        torch.save({"format_version": 1, "model": raw.state_dict()}, path)
        memory.load_weights(loaded, path, ema=True)


ROOT = Path(__file__).parents[2]
MOCK_OM4 = (
    Path(os.environ["SAMUDRA_TEST_DATA_CACHE"]).expanduser() / "v1"
    if "SAMUDRA_TEST_DATA_CACHE" in os.environ
    else ROOT / ".data_cache"
) / "mock-om4"


@pytest.mark.skipif(not MOCK_OM4.exists(), reason="mock OM4 data not cached")
def test_a_trained_memory_arm_forecasts_through_the_inference_window(tmp_path):
    config = ROOT / "tests" / "configs" / "train_default.yaml"
    overrides = [
        f"--experiment.data_root={MOCK_OM4}",
        f"--experiment.base_output_dir={tmp_path}",
        "--backend=cpu",
        "--model.unet.ch_width=[4,4,4,4]",
        "--model.unet.dilation=[1,1,1,1]",
        "--model.unet.n_layers=[1,1,1,1]",
        "--data.loading.num_workers=0",
        "--data.inference_loading.num_workers=0",
        "--data.inference_loading.persistent_workers=false",
    ]
    with MultitonScope():
        memory.train("mem", None, [*overrides, "--experiment.name=mem"], config=config)
    weights = tmp_path / "mem" / "saved_nets" / "ema_ckpt.pt"

    stats = tmp_path / "fc" / "state.csv"
    memory.forecast(
        "mem",
        str(weights),
        tmp_path / "fc",
        None,
        overrides,
        config=config,
        state_stats=stats,
    )

    rollout = xr.open_zarr(tmp_path / "fc" / "predictions.zarr", decode_timedelta=False)
    source = TrainConfig.from_yaml_and_cli([str(config)]).data.sources[0]
    window = source.inference_time
    assert window is not None
    assert isinstance(window.start, JulianDate) and isinstance(window.end, JulianDate)
    start, end = window.start.datetime, window.end.datetime
    times = rollout.indexes["time"]
    # The whole window, to within one five-day step of its end.
    assert start <= times[0] and end - timedelta(days=5) <= times[-1] <= end
    assert rollout.attrs["arm"] == "mem"
    assert rollout["thetao"].dims == ("time", "lev", "y", "x")
    # One state record per cell per call: a call per forecast step.
    records = list(csv.DictReader(stats.open()))
    assert len(records) == memory.LEVELS * rollout.sizes["time"]
    assert all(0 <= float(r["h_saturated"]) <= 1 for r in records)
