# SPDX-FileCopyrightText: 2026 Samudra Authors
#
# SPDX-License-Identifier: Apache-2.0

"""Checks of backbone.py's contract, on a tiny network.

uv run pytest experiments/lstm-vs-samudra2/test_backbone.py
"""

import csv
import importlib.util
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest
import torch
import xarray as xr

from samudra.emulator import Emulator, RolloutState
from samudra.utils.multiton import MultitonScope

_spec = importlib.util.spec_from_file_location(
    "backbone", Path(__file__).with_name("backbone.py")
)
assert _spec is not None and _spec.loader is not None
backbone = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(backbone)

CHANNELS, FORCING, GRID = 3, 2, (16, 32)


@pytest.fixture(autouse=True)
def tiny(monkeypatch):
    monkeypatch.setattr(backbone, "WIDTHS", (8, 12, 16))
    monkeypatch.setattr(backbone, "FORCING_WIDTHS", (4, 4, 8))
    monkeypatch.setattr(backbone, "DILATIONS", (1, 2))


def _arm(name: str) -> Any:
    torch.manual_seed(0)
    configured = Emulator(torch.nn.Identity(), out_channels=CHANNELS, input_steps=2)
    data = SimpleNamespace(
        layout=SimpleNamespace(
            prognostic_var_names=["a"] * CHANNELS, boundary_var_names=["f"] * FORCING
        )
    )
    return backbone.emulator_for(name, None)(configured, cast(Any, data)).eval()


def _inputs(seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    return (
        torch.randn(2, 2 * CHANNELS, *GRID, generator=g),
        torch.randn(2, 2 * FORCING, *GRID, generator=g),
    )


def test_the_latent_arm_sees_the_history_only_at_its_start():
    latent = _arm("latent")
    history, forcing = _inputs(0)
    other, _ = _inputs(1)
    with torch.no_grad():
        state = latent.start(history, None)
        a, _ = latent.predict(state, forcing, None)
        b, _ = latent.predict(RolloutState(other, state.memory), forcing, None)
        c, _ = latent.predict(latent.start(other, None), forcing, None)
    torch.testing.assert_close(a, b, rtol=0, atol=0)  # later history: ignored
    assert not torch.equal(a, c)  # starting history: used


def test_the_markov_arm_reencodes_every_call_and_carries_nothing():
    markov = _arm("markov")
    history, forcing = _inputs(0)
    other, _ = _inputs(1)
    with torch.no_grad():
        a, memory = markov.predict(RolloutState(history), forcing, None)
        b, _ = markov.predict(RolloutState(other), forcing, None)
    assert memory is None and not torch.equal(a, b)


def test_the_arms_share_weights():
    latent, markov = _arm("latent"), _arm("markov")
    markov.load_state_dict(latent.state_dict())  # strict: the same modules
    history, forcing = _inputs(0)
    with torch.no_grad():
        a, _ = latent.predict(latent.start(history, None), forcing, None)
        b, _ = markov.predict(RolloutState(history), forcing, None)
    torch.testing.assert_close(a, b)  # one call from the same history: equal


def test_the_latent_is_periodic_in_longitude():
    """Rolling the inputs by a multiple of the latent grid's spacing rolls the output."""
    latent = _arm("latent")
    history, forcing = _inputs(0)
    shift = 8  # Four latent cells.
    with torch.no_grad():
        a, _ = latent.predict(latent.start(history, None), forcing, None)
        rolled = latent.start(history.roll(shift, -1), None)
        b, _ = latent.predict(rolled, forcing.roll(shift, -1), None)
    torch.testing.assert_close(b, a.roll(shift, -1), rtol=1e-4, atol=1e-5)


ROOT = Path(__file__).parents[2]


def _mock_om4() -> Path:
    import os

    root = (
        Path(os.environ["SAMUDRA_TEST_DATA_CACHE"]).expanduser() / "v1"
        if "SAMUDRA_TEST_DATA_CACHE" in os.environ
        else ROOT / ".data_cache"
    )
    return root / "mock-om4"


@pytest.mark.skipif(not _mock_om4().exists(), reason="mock OM4 data not cached")
def test_a_trained_latent_arm_forecasts_and_logs_its_state(tmp_path):
    config = ROOT / "tests" / "configs" / "train_default.yaml"
    overrides = [
        f"--experiment.data_root={_mock_om4()}",
        f"--experiment.base_output_dir={tmp_path}",
        "--backend=cpu",
        "--data.loading.num_workers=0",
        "--data.inference_loading.num_workers=0",
        "--data.inference_loading.persistent_workers=false",
    ]
    with MultitonScope():
        backbone.train("latent", None, [*overrides, "--experiment.name=lat"], config)
    weights = tmp_path / "lat" / "saved_nets" / "ema_ckpt.pt"
    stats = tmp_path / "fc" / "state.csv"

    backbone.forecast(
        "latent",
        str(weights),
        tmp_path / "fc",
        None,
        overrides,
        config=config,
        state_stats=stats,
    )

    rollout = xr.open_zarr(tmp_path / "fc" / "predictions.zarr", decode_timedelta=False)
    assert rollout.attrs["arm"] == "latent"
    records = list(csv.DictReader(stats.open()))
    assert len(records) == rollout.sizes["time"]
    assert all(abs(float(r["h_rms"])) <= 1 for r in records)
