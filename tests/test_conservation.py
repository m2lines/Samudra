# SPDX-FileCopyrightText: 2026 Samudra Authors
#
# SPDX-License-Identifier: Apache-2.0

"""Checks for the heat budget closure layer and its geometry."""

import numpy as np
import pytest
import torch
import xarray as xr

from samudra.conservation import RHO0_CP, HeatBudgetClosure, build_geometry
from samudra.models.base import BaseModel

N_LEVEL, NY, NX = 3, 4, 5
N_PROG = 2 * N_LEVEL + 1  # thetao_0..2, so_0..2, zos
N_BOUND = 2  # tauuo, hfds
INPUT_STEPS = 2


def make_closure(
    spread="uniform", level_shares=None, offset=0.0, dtype=torch.float64, swap=False
):
    rng = np.random.default_rng(0)
    volume = rng.uniform(1.0, 3.0, (N_LEVEL, NY, NX)) * 1e12
    volume[:, 0, 0] = 0.0  # a land column
    volume[2, 1, :] = 0.0  # a ridge at depth
    if swap:  # different cells, same totals and wet mask
        volume[0, 2, 2], volume[0, 3, 3] = volume[0, 3, 3], volume[0, 2, 2]
    area = np.where(volume[0] > 0, rng.uniform(1.0, 2.0, (NY, NX)) * 1e10, 0.0)
    closure = HeatBudgetClosure(
        theta_channels=[0, 1, 2],
        theta_std=torch.tensor([3.0, 2.0, 1.0], dtype=torch.float64),
        num_prognostic=N_PROG,
        flux_channel=1,
        flux_mean=5.0,
        flux_std=80.0,
        num_boundary=N_BOUND,
        input_steps=INPUT_STEPS,
        volume=volume,
        surface_area=area,
        step_seconds=5 * 86400.0,
        offset_joules=offset,
        spread=spread,
        level_shares=level_shares,
    )
    gen = torch.Generator().manual_seed(1)
    prognostic = torch.randn(
        2, INPUT_STEPS * N_PROG, NY, NX, generator=gen, dtype=dtype
    )
    boundary = torch.randn(2, INPUT_STEPS * N_BOUND, NY, NX, generator=gen, dtype=dtype)
    prediction = torch.randn(2, N_PROG, NY, NX, generator=gen, dtype=dtype)
    return closure, prognostic, boundary, prediction


@pytest.mark.parametrize(
    "spread,shares",
    [
        ("uniform", None),
        ("level_shares", [0.7, 0.3, 0.0]),
        ("learned_level_shares", None),
    ],
)
def test_corrected_step_carries_exactly_the_budget(spread, shares):
    closure, prog, bound, pred = make_closure(spread, shares, offset=3e19)
    corrected = closure(prog, bound, pred)
    torch.testing.assert_close(
        closure.heat_change(prog, corrected),
        closure.budget(bound),
        rtol=1e-10,
        atol=0.0,
    )


def test_budget_uses_the_newest_input_steps_flux_in_physical_units():
    closure, prog, bound, _ = make_closure(offset=7.0)
    flux = 5.0 + 80.0 * bound[:, (INPUT_STEPS - 1) * N_BOUND + 1]
    expected = (flux * closure.surface_area).sum(dim=(-2, -1)) * 5 * 86400.0 + 7.0
    torch.testing.assert_close(closure.budget(bound), expected, rtol=1e-12, atol=0.0)


def test_a_step_that_already_closes_is_unchanged():
    closure, prog, bound, pred = make_closure(offset=1e20)
    closed = closure(prog, bound, pred)
    torch.testing.assert_close(
        closure(prog, bound, closed), closed, rtol=0.0, atol=1e-12
    )


def test_only_wet_temperatures_change_and_by_the_levels_shares():
    shares = [0.5, 0.5, 0.0]
    closure, prog, bound, pred = make_closure("level_shares", shares)
    diff = closure(prog, bound, pred) - pred
    assert torch.equal(diff[:, 3:], torch.zeros_like(diff[:, 3:]))  # salinity, zos
    wet = closure.volume > 0
    assert torch.equal(diff[:, :3][:, ~wet], torch.zeros_like(diff[:, :3][:, ~wet]))
    assert torch.equal(diff[:, 2], torch.zeros_like(diff[:, 2]))  # level with no share
    # Heat added per level matches its share of the shortfall.
    added = RHO0_CP * (
        diff[:, :3] * closure.theta_std[:, None, None] * closure.volume
    ).sum(dim=(-2, -1))
    torch.testing.assert_close(
        added / added.sum(dim=1, keepdim=True),
        torch.tensor([shares, shares], dtype=torch.float64),
    )


def test_gradients_reach_the_prediction_and_the_learned_shares():
    closure, prog, bound, pred = make_closure(
        "learned_level_shares", dtype=torch.float32
    )
    pred = pred.requires_grad_()
    closure(prog, bound, pred).square().sum().backward()
    assert pred.grad is not None and bool(pred.grad.abs().sum() > 0)
    assert closure.level_logits.grad is not None
    assert bool(closure.level_logits.grad.abs().sum() > 0)


def test_learned_shares_start_as_uniform():
    learned = make_closure("learned_level_shares")
    uniform = make_closure("uniform")
    torch.testing.assert_close(
        learned[0](*learned[1:]), uniform[0](*uniform[1:]), rtol=1e-6, atol=1e-9
    )


def test_rejects_more_than_one_output_step():
    closure, prog, bound, pred = make_closure()
    with pytest.raises(ValueError, match="one output step"):
        closure(prog, bound, torch.cat([pred, pred], dim=1))


class _TinyModel(BaseModel):
    def __init__(self):
        super().__init__(1, 1, 1, 1, "circular", gradient_detach_interval=0)
        self.layer = torch.nn.Linear(1, 1)


def test_checkpoints_record_whether_and_how_the_budget_was_closed():
    with_closure = _TinyModel()
    with_closure.set_heat_budget_closure(make_closure()[0])
    state = with_closure.state_dict()
    with pytest.raises(ValueError, match="trained with a heat budget closure"):
        _TinyModel().load_state_dict(state)
    with pytest.raises(ValueError, match="trained without a heat budget closure"):
        with_closure.load_state_dict(_TinyModel().state_dict())


@pytest.mark.parametrize(
    "spread,shares,other",
    [
        ("uniform", None, dict(offset=1e20)),
        ("level_shares", [0.7, 0.3, 0.0], dict(level_shares=[0.5, 0.5, 0.0])),
        ("uniform", None, dict(swap=True)),
    ],
    ids=["offset", "fixed shares", "cell volumes"],
)
def test_checkpoints_refuse_a_differently_configured_closure(spread, shares, other):
    trained = _TinyModel()
    trained.set_heat_budget_closure(make_closure(spread, shares)[0])
    other.setdefault("spread", spread)
    if "level_shares" not in other:
        other["level_shares"] = shares
    loading = _TinyModel()
    loading.set_heat_budget_closure(make_closure(**other)[0])
    with pytest.raises(ValueError, match="differs"):
        loading.load_state_dict(trained.state_dict())


def _store_and_static():
    """A 2 x 2 store on 1-degree cells with three 100 m levels, and a native grid
    of four cells per store cell with known depths."""
    dz = np.array([100.0, 100.0, 100.0])
    lat_b = np.array([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0], [2.0, 2.0, 2.0]])
    lon_b = np.array([[0.0, 1.0, 2.0]] * 3)
    mask = [
        np.ones((2, 2), bool),
        np.ones((2, 2), bool),
        np.array([[True, False], [True, True]]),
    ]
    store = xr.Dataset(
        attrs={"grid_type": "gaussian"},
        data_vars={f"mask_{k}": (("y", "x"), mask[k]) for k in range(3)}
        | {
            "dz": ("lev", dz),
            "areacello": (("y", "x"), np.full((2, 2), 4.0)),
            "ocean_fraction": (("lev", "y", "x"), np.stack(mask).astype(float)),
            "lat": (("y", "x"), np.array([[0.5, 0.5], [1.5, 1.5]])),
            "lat_b": (("y_b", "x_b"), lat_b),
            "lon_b": (("y_b", "x_b"), lon_b),
        },
    )
    centres = np.array([0.25, 0.75, 1.25, 1.75])
    glat, glon = np.meshgrid(centres, centres, indexing="ij")
    deptho = np.full((4, 4), 250.0)
    deptho[0:2, 2:4] = 150.0  # the store cell whose bottom level is dry
    static = xr.Dataset(
        {
            "areacello": (("yh", "xh"), np.ones((4, 4))),
            "wet": (("yh", "xh"), np.ones((4, 4))),
            "deptho": (("yh", "xh"), deptho),
            "geolat": (("yh", "xh"), glat),
            "geolon": (("yh", "xh"), glon),
        }
    )
    return store, static


def test_geometry_from_the_store_counts_full_bottom_cells():
    store, _ = _store_and_static()
    geometry, summary = build_geometry(store, None)
    assert summary["store_volume_m3"] == pytest.approx(4.0 * 100.0 * 11)
    np.testing.assert_allclose(geometry.surface_area, np.full((2, 2), 4.0))
    np.testing.assert_allclose(geometry.lat, [0.5, 1.5])


def test_geometry_from_native_bathymetry_keeps_the_native_volume():
    store, static = _store_and_static()
    geometry, summary = build_geometry(store, static)
    native = 4 * 150.0 + 12 * 250.0
    assert summary["true_volume_m3"] == pytest.approx(native)
    assert summary["native_volume_m3"] == pytest.approx(native)
    # Clipped at the bathymetry: 50 m of the bottom level where the sea floor is 250 m.
    np.testing.assert_allclose(geometry.volume[2], [[200.0, 0.0], [200.0, 200.0]])


@pytest.mark.parametrize(
    "data_source,config_name",
    [("mock-om4", "train_default_2step.yaml")],
    indirect=True,
)
def test_a_fine_tune_adds_the_closure_and_learns_its_shares(train_config, tmp_path):
    from samudra.config import HeatBudgetClosureConfig
    from samudra.train import Trainer
    from samudra.utils.multiton import MultitonScope

    bundle = train_config.data.build(
        data_root=train_config.experiment.resolved_data_root, include_inference=False
    )
    source = bundle.train_sources[0]
    names = list(bundle.data_layout.prognostic_var_names)
    theta = [i for i, n in enumerate(names) if n.startswith("thetao_")]
    wet = source.masks.prognostic[theta].numpy()
    np.savez(
        tmp_path / "geometry.npz",
        volume=np.where(wet, 1e12, 0.0),
        surface_area=np.where(wet[0], 1e10, 0.0),
        lat=source.resolution[0].numpy(),
    )
    train_config.epochs = 1
    with MultitonScope():
        base = Trainer(train_config)
        base.run()
    # Fine-tune the full training checkpoint (with EMA parameters) with a closure.
    train_config.finetune = True
    train_config.resume_ckpt_path = str(base.nets_dir / "ckpt.pt")
    train_config.experiment.name += "-closure"
    train_config.model.heat_budget_closure = HeatBudgetClosureConfig(
        geometry=str(tmp_path / "geometry.npz"),
        offset_zj_per_year=0.0,
        spread="learned_level_shares",
    )
    with MultitonScope():
        trainer = Trainer(train_config)
        closure = trainer.model.closure
        assert isinstance(closure, HeatBudgetClosure)
        before = closure.level_logits.detach().clone()
        trainer.run()
    assert not torch.equal(closure.level_logits.detach().cpu(), before.cpu())
