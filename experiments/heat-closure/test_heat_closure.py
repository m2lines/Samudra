# SPDX-FileCopyrightText: 2026 Samudra Authors
#
# SPDX-License-Identifier: Apache-2.0

"""Contract tests for the heat budget closure plugin.

Run from the repository root:

    OMP_NUM_THREADS=2 uv run pytest experiments/heat-closure/test_heat_closure.py
"""

import datetime
import math

import heat_closure as hc
import numpy as np
import pytest
import torch
import xarray as xr
import yaml

from samudra.config import TrainConfig
from samudra.constants import build_om4_layout
from samudra.datasets import encode_times
from samudra.train import build_trainer
from samudra.utils.multiton import MultitonScope

LEVELS, NY, NX = 3, 4, 8
DAY = 86400


def times(n: int, six_day_at: int) -> np.ndarray:
    """n step times in seconds, 5 days apart except one 6-day step."""
    gaps = np.full(n - 1, 5 * DAY)
    gaps[six_day_at] = 6 * DAY
    return np.concatenate([[0], np.cumsum(gaps)]).astype(np.int64)


def closure(spread="uniform", **kwargs) -> hc.HeatBudgetClosure:
    """A closure over 3 temperature levels among 7 prognostic channels, with
    2 input steps of 2 boundary channels (hfds second)."""
    rng = np.random.default_rng(0)
    wet = rng.random((LEVELS, NY, NX)) > 0.3
    wet[1:] &= wet[:-1]  # masks nest with depth
    wet[:, 0, 0] = True
    shares = {"level_shares": [0.5, 0.3, 0.2]} if spread == "level_shares" else {}
    return hc.HeatBudgetClosure(
        theta_channels=[2, 3, 4],
        theta_std=np.array([4.0, 2.0, 0.5]),
        num_prognostic=7,
        flux_index=3,  # newest input step's hfds
        flux_mean=20.0,
        flux_std=80.0,
        volume=np.where(wet, rng.uniform(1e12, 5e13, wet.shape), 0.0),
        surface_area=np.where(wet[0], rng.uniform(1e9, 1e10, (NY, NX)), 0.0),
        times=times(6, six_day_at=2),
        spread=spread,
        **{"offset_zj_per_year": 1.088, **shares, **kwargs},
    )


def physical_heat_change(c, history, states):
    """ρ₀ c_p Σ V Δθ in joules, from the module's own fields, in numpy."""
    theta = list(c.theta_channels)
    std = c.theta_std.numpy()[:, None, None]
    delta = (
        states[:, theta] - history[:, -7:][:, theta]
    ).detach().double().numpy() * std
    vol = c.volume.numpy()
    return 1035.0 * 3992.0 * np.nansum(np.where(vol > 0, delta * vol, 0.0), (1, 2, 3))


def physical_budget(c, forcing, end_time):
    """Σ hfds A Δt plus the offset, with Δt read off the same time axis."""
    axis = times(6, six_day_at=2)
    dt = np.array([axis[i] - axis[i - 1] for i in np.searchsorted(axis, end_time)])
    hfds = 20.0 + 80.0 * forcing[:, 3].double().numpy()
    watts = (
        np.where(c.surface_area.numpy() > 0, hfds, 0) * c.surface_area.numpy()
    ).sum((1, 2))
    return (watts + 1.088e21 / (365.25 * DAY)) * dt


def inputs(batch=3, dtype=torch.float64, seed=1):
    g = torch.Generator().manual_seed(seed)
    history = torch.randn(batch, 14, NY, NX, generator=g, dtype=dtype)
    forcing = torch.randn(batch, 4, NY, NX, generator=g, dtype=dtype)
    states = history[:, 7:] + torch.randn(batch, 7, NY, NX, generator=g, dtype=dtype)
    # Steps ending after the 6-day one, one 5-day, and the first.
    end = torch.tensor([[times(6, 2)[3]], [times(6, 2)[5]], [times(6, 2)[1]]])
    return history, forcing, states, end[:batch]


@pytest.mark.parametrize("spread", ["uniform", "level_shares", "learned_level_shares"])
def test_a_closed_step_changes_heat_by_exactly_the_budget(spread):
    c = closure(spread)
    if spread == "learned_level_shares":
        with torch.no_grad():  # shares away from their start
            c.level_logits.copy_(torch.tensor([2.0, -1.0, 0.5]))
    history, forcing, states, end = inputs()

    closed = c(history, forcing, states, end)

    expected = physical_budget(c, forcing, end.numpy()[:, 0])
    np.testing.assert_allclose(
        physical_heat_change(c, history, closed), expected, rtol=1e-10
    )
    # And the free prediction didn't close by accident.
    assert not np.allclose(
        physical_heat_change(c, history, states), expected, rtol=1e-3
    )


def test_a_step_that_already_closes_is_left_unchanged():
    c = closure("learned_level_shares")
    history, forcing, states, end = inputs()
    # Shift every wet temperature to carry the budget, by a different rule
    # than any spread: equal in normalized units.
    gap = physical_budget(c, forcing, end.numpy()[:, 0]) - physical_heat_change(
        c, history, states
    )
    weight = (c.volume.numpy() * c.theta_std.numpy()[:, None, None]).sum()
    states[:, 2:5] += torch.from_numpy(gap / (1035.0 * 3992.0 * weight))[
        :, None, None, None
    ] * (c.volume > 0)

    closed = c(history, forcing, states, end)

    torch.testing.assert_close(closed, states, rtol=0, atol=1e-12)


def test_land_and_other_variables_are_untouched():
    c = closure()
    history, forcing, states, end = inputs()
    land = ~(c.volume > 0)
    states[:, 2:5][:, land] = torch.nan  # land may hold anything
    history[:, 9:12][:, land] = torch.nan

    closed = c(history, forcing, states, end)

    other = [0, 1, 5, 6]
    assert torch.equal(closed[:, other], states[:, other])
    assert closed[:, 2:5][:, land].isnan().all()
    assert closed[:, 2:5][:, ~land].isfinite().all()


def test_checkpoints_load_only_into_the_same_closure():
    def model(**kwargs):
        return torch.nn.ModuleDict(
            {"closure": closure("learned_level_shares", **kwargs)}
        )

    trained = model().state_dict()
    model().load_state_dict(trained)
    with pytest.raises(ValueError, match="differs"):
        torch.nn.ModuleDict(
            {"closure": closure("learned_level_shares", offset_zj_per_year=0.0)}
        ).load_state_dict(trained)
    # A base model trained without a closure: only a fine-tune may add one.
    with pytest.raises(ValueError, match="from_unclosed_checkpoint"):
        model().load_state_dict({})
    fresh = model(from_unclosed_checkpoint=True)
    fresh.load_state_dict({})
    torch.testing.assert_close(
        fresh["closure"].level_shares(),
        fresh["closure"].level_volume / fresh["closure"].level_volume.sum(),
    )


# A small OM4-like store for the training test: 5 levels of the 1° Δ-norm
# variables (thermo_dynamic_5), tau_hfds forcing, and the store's geometry.
LAT, LON = 16, 32


def write_store(root):
    rng = np.random.default_rng(3)
    t = xr.date_range(
        "1975-08-05", periods=30, freq="5D", calendar="julian", use_cftime=True
    ).to_numpy()
    t[18:] = t[18:] + datetime.timedelta(days=1)  # one 6-day step
    lat = np.linspace(-80, 80, LAT)
    lon = np.linspace(0, 360, LON, endpoint=False) + 5.625
    layout = build_om4_layout("thermo_dynamic_5", "tau_hfds")
    depths, dz = np.array(layout.depth_levels), np.array(layout.depth_thickness)
    surface = rng.random((LAT, LON))
    wet = np.stack([surface > 0.25 + 0.05 * k for k in range(depths.size)])
    fraction = np.where(wet, rng.uniform(0.4, 1.0, wet.shape), 0.0)
    fraction = np.minimum.accumulate(fraction, axis=0)
    wet = fraction > 0
    area = 1.2e10 * np.cos(np.deg2rad(lat))[:, None] * np.ones((LAT, LON))

    dims3 = ("time", "lat", "lon")
    data: dict[str, tuple[tuple[str, ...], np.ndarray]] = {}
    for k in range(5):
        data[f"thetao_{k}"] = (dims3, 15 - 3 * k + rng.normal(0, 2, (t.size, LAT, LON)))
        data[f"so_{k}"] = (dims3, 35 + rng.normal(0, 0.3, (t.size, LAT, LON)))
        data[f"uo_{k}"] = (dims3, rng.normal(0, 0.1, (t.size, LAT, LON)))
        data[f"vo_{k}"] = (dims3, rng.normal(0, 0.1, (t.size, LAT, LON)))
    data["zos"] = (dims3, rng.normal(0, 0.5, (t.size, LAT, LON)))
    data["hfds"] = (dims3, rng.normal(60, 80, (t.size, LAT, LON)))
    data["tauuo"] = (dims3, rng.normal(0, 0.1, (t.size, LAT, LON)))
    data["tauvo"] = (dims3, rng.normal(0, 0.1, (t.size, LAT, LON)))
    for k in range(depths.size):
        data[f"mask_{k}"] = (("lat", "lon"), wet[k])
    ds = xr.Dataset(
        {
            k: (d, v.astype(np.float32) if v.dtype == np.float64 else v)
            for k, (d, v) in data.items()
        },
        coords={
            "time": t,
            "lat": lat,
            "lon": lon,
            "lev": depths,
            "areacello": (("lat", "lon"), area),
            "ocean_fraction": (("lev", "lat", "lon"), fraction),
            "dz": ("lev", dz),
        },
        attrs={"grid_type": "gaussian"},
    )
    variables = [str(v) for v in ds.data_vars if not str(v).startswith("mask")]
    ds.to_zarr(root / "data.zarr")
    ds[variables].mean().to_netcdf(root / "means.nc")
    ds[variables].std().to_netcdf(root / "stds.nc")
    return ds


def train_yaml(root, tmp_path) -> str:
    config = {
        "plugins": ["heat_closure"],
        "epochs": 1,
        "batch_size": 2,
        "learning_rate": 1e-2,
        "loss": "mse",
        "steps": 2,
        "preemptible": False,
        "experiment": {
            "name": "heat_closure_test",
            "base_output_dir": str(tmp_path / "out"),
            "data_root": str(root),
            "wandb": {"mode": "disabled"},
        },
        "data": {
            "sources": [
                {
                    "type": "om4",
                    "prognostic_vars_key": "thermo_dynamic_5",
                    "boundary_vars_key": "tau_hfds",
                    "train_time": {"start": "1975-08-05", "end": "1975-10-20"},
                    "val_time": {"start": "1975-10-25", "end": "1976-01-10"},
                    "data_location": "data.zarr",
                    "data_means_location": "means.nc",
                    "data_stds_location": "stds.nc",
                }
            ],
            "loading": {"type": "cpu", "num_workers": 0},
            "input_steps": 1,
            "output_steps": 1,
        },
        "model": {
            "type": "heat_closed",
            "offset_zj_per_year": 1.088,
            "spread": "learned_level_shares",
            "unet": {
                "ch_width": [4, 4],
                "dilation": [1, 2],
                "n_layers": [1, 1],
                "core_block": {"block_type": "conv_next_block", "norm": "batch"},
            },
        },
    }
    path = tmp_path / "train.yaml"
    path.write_text(yaml.safe_dump(config))
    return str(path)


def test_the_plugin_trains_and_its_steps_close_the_budget(tmp_path):
    root = tmp_path / "store"
    root.mkdir()
    store = write_store(root)
    cfg = TrainConfig.from_yaml(train_yaml(root, tmp_path))

    with MultitonScope():
        trainer = build_trainer(cfg)
        emulator = trainer.model
        assert isinstance(emulator, hc.HeatClosedEmulator)
        start = emulator.closure.level_logits.detach().clone()
        trainer.fit(1)

    assert not torch.equal(emulator.closure.level_logits.detach(), start)

    # One forecast step from the validation split, in float32, checked against
    # heat and flux computed from the store itself.
    dataset = trainer.data.validation_rollout()
    history, forcing, _ = dataset[0]
    (target_time,) = dataset.get_target_time(0, 1).values
    emulator.eval()
    with torch.no_grad():
        pred, _ = emulator.step(
            emulator.start(history, dataset.ctx),
            forcing,
            dataset.ctx,
            time=encode_times(np.array([target_time])).unsqueeze(0),
        )

    stats = trainer.data.primary_source.statistics([f"thetao_{k}" for k in range(5)])
    names = trainer.data.layout.prognostic_var_names
    theta = [names.index(f"thetao_{k}") for k in range(5)]

    def celsius(x):
        return (
            x[0, theta].double().numpy() * stats.std[:, None, None]
            + stats.mean[:, None, None]
        )

    volume = (store.areacello * store.ocean_fraction * store.dz).isel(lev=slice(0, 5))
    volume = volume.transpose("lev", "lat", "lon").to_numpy()
    heat = 1035.0 * 3992.0 * (volume * (celsius(pred) - celsius(history))).sum()

    index = int(np.flatnonzero(store.time.to_numpy() == target_time)[0])
    start_time, end_time = store.time.to_numpy()[[index - 1, index]]
    dt = (end_time - start_time).total_seconds()
    area = (store.areacello * store.ocean_fraction.isel(lev=0)).to_numpy()
    flux = store.hfds.isel(time=index - 1).to_numpy().astype(np.float64)
    budget = ((flux * area).sum() + 1.088e21 / (365.25 * DAY)) * dt

    assert math.isclose(heat, budget, rel_tol=1e-6)
