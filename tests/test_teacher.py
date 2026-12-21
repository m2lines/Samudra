# SPDX-FileCopyrightText: 2026 Samudra Authors
#
# SPDX-License-Identifier: Apache-2.0

"""Contract tests for `samudra.teacher` that need no GPU or solver install."""

import dataclasses
import os

import numpy as np
import pytest
import xarray as xr

from samudra.teacher.om4 import OM4Trajectory
from samudra.teacher.probe import Probe, ProbeConfig, weighted_rms
from samudra.teacher.regrid import fill_nearest, interpolate_columns
from samudra.teacher.residual import residual_teacher_target
from samudra.teacher.state import EmulatorGrid, OceanState, SurfaceForcing, ValidMask
from samudra.teacher.woof_grid import WoofGridMapping

NLEV, NY, NX = 4, 12, 8
LEV = np.array([5.0, 50.0, 500.0, 1500.0])
DZ = np.array([10.0, 80.0, 920.0, 1000.0])
WOOF_LAT = -82.5 + 15.0 * np.arange(NY)
LON = 22.5 + 45.0 * np.arange(NX)


def emulator_grid(
    wet: np.ndarray | None = None, lat_rows=WOOF_LAT * 0.98
) -> EmulatorGrid:
    lat2, lon2 = np.meshgrid(lat_rows, LON, indexing="ij")
    return EmulatorGrid(
        lat=lat2,
        lon=lon2,
        lev=LEV,
        dz=DZ,
        area=np.cos(np.deg2rad(lat2)),
        wet=np.ones((NLEV, NY, NX), bool) if wet is None else wet,
        grid_type="gaussian",
    )


def woof_grid(H: np.ndarray | None = None) -> dict:
    """A woof-ocean-like grid with land in its two polar rows."""
    mask_t = np.ones((NY, NX))
    mask_t[[0, -1]] = 0.0
    mask_v = np.zeros_like(mask_t)
    mask_v[:-1] = mask_t[:-1] * mask_t[1:]
    H = np.full((NY, NX), 3000.0) if H is None else H
    return {
        "lat_t": WOOF_LAT,
        "lon_t": LON,
        "H": H * mask_t,
        "dz_frac": np.full(5, 0.2),
        "area_t": np.cos(np.deg2rad(WOOF_LAT))[:, None] * np.ones(NX),
        "mask_t": mask_t,
        "mask_u": mask_t * np.roll(mask_t, -1, axis=1),
        "mask_v": mask_v,
    }


def state_from(fn, shape=(NLEV, NY, NX)) -> OceanState:
    return OceanState(
        thetao=fn("thetao", shape),
        so=fn("so", shape),
        uo=fn("uo", shape),
        vo=fn("vo", shape),
        zos=fn("zos", shape[1:]),
    )


def random_state(rng, shape=(NLEV, NY, NX)) -> OceanState:
    return state_from(lambda _, s: rng.normal(size=s), shape)


def all_valid(shape=(NLEV, NY, NX)) -> ValidMask:
    return ValidMask(np.ones(shape, bool), np.ones(shape[1:], bool))


# -- residual target ------------------------------------------------------------


def affine(state: OceanState, bias: OceanState) -> OceanState:
    """A stand-in solver: 0.9 u + bias."""
    return state.scale(0.9) + bias


def test_residual_target_is_exact_when_teacher_differs_by_state_independent_bias():
    rng = np.random.default_rng(0)
    u_k, u_hat, bias = random_state(rng), random_state(rng), random_state(rng)
    zero = u_k.scale(0.0)
    target = residual_teacher_target(
        reference_next=affine(u_k, zero),
        teacher_from_student=affine(u_hat, bias),
        teacher_from_reference=affine(u_k, bias),
        valid=all_valid(),
    )
    truth = affine(u_hat, zero)
    for name, array in target.fields().items():
        np.testing.assert_allclose(array, getattr(truth, name), atol=1e-12)


def test_residual_target_is_the_data_outside_valid_cells():
    rng = np.random.default_rng(1)
    reference_next = random_state(rng)
    nan = reference_next.map(lambda _, a: np.full_like(a, np.nan))
    valid = ValidMask(np.zeros((NLEV, NY, NX), bool), np.zeros((NY, NX), bool))
    target = residual_teacher_target(reference_next, nan, nan, valid)
    for name, array in target.fields().items():
        np.testing.assert_array_equal(array, getattr(reference_next, name))


# -- regridding -----------------------------------------------------------------


def test_interpolate_columns_is_linear_inside_nearest_beyond_and_nan_when_dry():
    src = np.array([10.0, 20.0, 40.0])
    values = np.broadcast_to((2.0 * src + 1.0)[:, None, None], (3, 1, 3)).copy()
    valid = np.ones((3, 1, 3), bool)
    valid[2, 0, 1] = False  # a shallower column
    valid[:, 0, 2] = False  # a dry column
    dst = np.array([5.0, 15.0, 30.0, 50.0])
    out = interpolate_columns(values, src, valid, dst)
    np.testing.assert_allclose(out[:, 0, 0], [21.0, 31.0, 61.0, 81.0])
    np.testing.assert_allclose(out[:, 0, 1], [21.0, 31.0, 41.0, 41.0])
    assert np.isnan(out[:, 0, 2]).all()


def test_fill_nearest_reaches_across_the_longitude_seam():
    values = np.zeros((1, 10))
    values[0, 0] = 7.0
    values[0, 4] = 3.0
    valid = np.zeros((1, 10), bool)
    valid[0, [0, 4]] = True
    out = fill_nearest(values, valid, np.ones((1, 10), bool))
    assert out[0, 9] == 7.0  # one column from column 0 across the seam, five from 4


# -- woof-ocean grid mapping ----------------------------------------------------


def latitude_state(lat: np.ndarray) -> OceanState:
    """Linear in latitude, uniform in depth and longitude, uniform currents."""
    lat3 = np.broadcast_to(lat[None], (NLEV, NY, NX))
    return OceanState(
        thetao=10.0 + 0.1 * lat3,
        so=35.0 + 0.01 * lat3,
        uo=np.full((NLEV, NY, NX), 0.3),
        vo=np.full((NLEV, NY, NX), -0.2),
        zos=0.5 + 0.01 * lat,
    )


def test_woof_mapping_round_trip_is_exact_for_fields_linear_in_latitude():
    grid = emulator_grid()
    mapping = WoofGridMapping(woof_grid(), grid)
    state = latitude_state(grid.lat)
    back = mapping.from_woof(*mapping.to_woof(state))
    assert mapping.valid.volume.any()
    for name, array in back.fields().items():
        mask = mapping.valid.for_field(name)
        np.testing.assert_allclose(array[mask], getattr(state, name)[mask], atol=1e-10)
        assert np.isnan(array[~mask]).all()


def test_woof_barotropic_transport_is_the_depth_integrated_flow():
    grid = emulator_grid()
    H = np.broadcast_to(2000.0 + 250.0 * np.arange(NX), (NY, NX)).copy()
    woof = woof_grid(H)
    fields, _ = WoofGridMapping(woof, grid).to_woof(latitude_state(grid.lat))
    # A face's depth is the mean of the two columns it joins.
    east_depth = 0.5 * (woof["H"] + np.roll(woof["H"], -1, axis=1))
    north_depth = 0.5 * (woof["H"] + np.concatenate([woof["H"][1:], woof["H"][-1:]]))
    np.testing.assert_allclose(fields.ubt, east_depth * 0.3 * woof["mask_u"], atol=1e-9)
    np.testing.assert_allclose(
        fields.vbt, north_depth * -0.2 * woof["mask_v"], atol=1e-9
    )


def test_woof_to_emulator_is_linear_in_depth_between_solver_levels():
    grid = emulator_grid(lat_rows=WOOF_LAT)
    mapping = WoofGridMapping(woof_grid(), grid)
    fields, offset = mapping.to_woof(latitude_state(grid.lat))
    # Level centres of a 3000 m column with five equal levels: 300 ... 2700 m.
    fields = dataclasses.replace(fields, T=1.0 + 0.01 * mapping.depth)
    thetao = mapping.from_woof(fields, offset).thetao
    expected = 1.0 + 0.01 * np.array([300.0, 300.0, 500.0, 1500.0])
    valid = mapping.valid.volume
    np.testing.assert_allclose(
        thetao[valid], np.broadcast_to(expected[:, None, None], thetao.shape)[valid]
    )


def test_woof_to_emulator_does_not_hide_non_finite_solver_values():
    grid = emulator_grid()
    mapping = WoofGridMapping(woof_grid(), grid)
    fields, offset = mapping.to_woof(latitude_state(grid.lat))
    T = fields.T.copy()
    T[:, 6, 2] = np.nan
    thetao = mapping.from_woof(dataclasses.replace(fields, T=T), offset).thetao
    assert np.isnan(thetao[:, 6, 2]).all()


def test_woof_velocities_sit_on_east_and_north_faces():
    grid = emulator_grid(lat_rows=WOOF_LAT)  # no latitude interpolation
    state = latitude_state(grid.lat)
    uo, vo = np.zeros((NLEV, NY, NX)), np.zeros((NLEV, NY, NX))
    uo[:, :, 3] = 1.0  # one column of eastward flow
    vo[:, 5, :] = 1.0  # one row of northward flow
    state = OceanState(thetao=state.thetao, so=state.so, uo=uo, vo=vo, zos=state.zos)
    fields, _ = WoofGridMapping(woof_grid(), grid).to_woof(state)
    # A centre's flow is shared by the face to its west (its neighbour's east
    # face) and its own east face; likewise south and north.
    np.testing.assert_allclose(fields.u[0, 6, :], [0, 0, 0.5, 0.5, 0, 0, 0, 0])
    np.testing.assert_allclose(
        fields.v[0, :, 1], [0, 0, 0, 0, 0.5, 0.5, 0, 0, 0, 0, 0, 0]
    )


def test_woof_valid_mask_excludes_cells_the_solver_has_no_water_for():
    wet = np.ones((NLEV, NY, NX), bool)
    wet[:, :, 6] = False  # an emulator land column
    H = np.full((NY, NX), 3000.0)
    H[:, 3] = 1000.0  # a solver column shallower than the deepest emulator level
    valid = WoofGridMapping(woof_grid(H), emulator_grid(wet)).valid.volume

    interior = slice(2, NY - 2)
    assert valid[:, interior, 0].all()
    assert valid[:3, interior, 3].all() and not valid[3, :, 3].any()
    assert not valid[:, :, 6].any()
    # The emulator's polar rows sit beyond the solver's last wet row.
    assert not valid[:, [0, -1], :].any()


# -- probe ----------------------------------------------------------------------


class AffineWorld:
    """A trajectory u_{k+1} = a u_k + g_{k+1} and a teacher with a constant bias.

    With `drift` set, g is the same state at every step.
    """

    def __init__(self, n_steps: int, decay: float = 0.9, drift: bool = False, seed=2):
        rng = np.random.default_rng(seed)
        self.decay = decay
        wet = np.ones((NLEV, NY, NX), bool)
        wet[:, 5, 2] = False
        self.grid = emulator_grid(wet)
        self.valid = self.grid.valid_everywhere_wet()
        g = random_state(rng)
        self._g = [g if drift else random_state(rng) for _ in range(n_steps)]
        self._forcing = [
            SurfaceForcing(
                tauuo=np.full((NY, NX), float(k)),
                tauvo=np.zeros((NY, NX)),
                hfds=np.zeros((NY, NX)),
                day_of_year=1.0 + k % 365,
            )
            for k in range(n_steps)
        ]
        self.bias = random_state(rng)
        states = [random_state(rng)]
        for k in range(1, n_steps):
            states.append(states[-1].scale(decay) + self._g[k])
        self._states = states

    # Trajectory
    def __len__(self) -> int:
        return len(self._states)

    def state(self, index: int) -> OceanState:
        return self._states[index]

    def forcing(self, index: int) -> SurfaceForcing:
        return self._forcing[index]

    # TeacherSolver
    def advance(
        self, state: OceanState, forcing: SurfaceForcing, next_forcing: SurfaceForcing
    ) -> OceanState:
        assert next_forcing.tauuo[0, 0] == forcing.tauuo[0, 0] + 1
        g = self._g[int(next_forcing.tauuo[0, 0])]
        return state.scale(self.decay) + g + self.bias


PROBE_CONFIG = ProbeConfig(
    start_indices=(0, 3), pair_lags=(1, 4), linearity_lag=2, max_abs_lat=90.0
)


def pair_scores(records, method):
    pair = records[records["experiment"] == "pair"]
    return pair[pair["method"] == method]["value"]


@pytest.fixture(scope="module")
def affine_probe_records():
    world = AffineWorld(n_steps=12)
    return Probe(world, world, PROBE_CONFIG).run()


def test_probe_pair_test_finds_residual_target_exact_for_biased_affine_teacher(
    affine_probe_records,
):
    assert pair_scores(affine_probe_records, "residual_teacher").max() < 1e-10
    assert pair_scores(affine_probe_records, "error_persistence").min() > 0.1


def test_probe_error_persistence_is_exact_for_a_constant_drift():
    world = AffineWorld(n_steps=12, decay=1.0, drift=True)
    records = Probe(world, world, PROBE_CONFIG).run()
    assert pair_scores(records, "error_persistence").max() < 1e-10
    assert pair_scores(records, "reference").min() > 0.1


def test_probe_forcing_corrected_persistence_is_exact_when_errors_persist():
    # u_{k+1} = u_k + g_{k+1} with g varying: the state difference persists but
    # the forcing changes, so only the forcing-corrected baseline is exact.
    world = AffineWorld(n_steps=12, decay=1.0)
    records = Probe(world, world, PROBE_CONFIG).run()
    assert pair_scores(records, "forcing_corrected_persistence").max() < 1e-10
    assert pair_scores(records, "error_persistence").min() > 0.1


def test_increment_units_weight_every_level_by_its_own_scale():
    grid = emulator_grid()
    q = {
        name: np.array([1.0, 0.1, 0.01, 0.001]) for name in ("thetao", "so", "uo", "vo")
    }
    q["zos"] = np.array([0.05])
    diff = state_from(
        lambda name, shape: np.broadcast_to(
            q[name].reshape(-1, *([1] * (len(shape) - 1)))
            if len(shape) == 3
            else q[name][0],
            shape,
        ).copy()
    )
    scores = {
        (v, d): x
        for v, d, x in weighted_rms(diff, grid, all_valid(), q)
        if d.startswith("level_") or d == "increment_units"
    }
    assert len(scores) == 4 * NLEV + 5 + 1
    np.testing.assert_allclose(list(scores.values()), 1.0)


def test_heat_flux_feedback_cools_a_warm_anomaly_and_needs_a_reference():
    ref = np.full((NY, NX), 20.0)
    ref[3, 3] = np.nan  # land
    forcing = SurfaceForcing(
        tauuo=np.zeros((NY, NX)),
        tauvo=np.zeros((NY, NX)),
        hfds=np.full((NY, NX), 100.0),
        day_of_year=1.0,
        reference_sst=ref,
    )
    state = state_from(lambda _, shape: np.full(shape, 22.0))
    adjusted = forcing.with_heat_flux_feedback(forcing.sst_anomaly(state), 30.0)
    expected = np.full((NY, NX), 100.0 - 30.0 * 2.0)
    expected[3, 3] = 100.0
    np.testing.assert_allclose(adjusted.hfds, expected)
    with pytest.raises(ValueError, match="reference_sst"):
        dataclasses.replace(forcing, reference_sst=None).sst_anomaly(state)


def test_probe_finds_affine_teacher_linear(affine_probe_records):
    nonlinearity = affine_probe_records[
        affine_probe_records["experiment"] == "nonlinearity"
    ]["value"]
    assert len(nonlinearity) > 0 and nonlinearity.max() < 1e-10


# -- OM4 reader -----------------------------------------------------------------


def test_om4_trajectory_stacks_levels_in_order_and_masks_land():
    wet = np.ones((NLEV, NY, NX), bool)
    wet[1:, 4, 4] = False
    grid = emulator_grid(wet)
    data: dict[str, tuple] = {
        "zos": (("time", "y", "x"), np.zeros((2, NY, NX), np.float32))
    }
    for v in ("thetao", "so", "uo", "vo"):
        for k in range(NLEV):
            # Land holds a fill value that must not leak through.
            values = np.where(wet[k], float(k), -999.0)
            data[f"{v}_{k}"] = (("time", "y", "x"), np.stack([values, values]))
    for k in range(NLEV):
        data[f"mask_{k}"] = (("y", "x"), wet[k])
    ds = xr.Dataset(
        data,
        coords={
            "lat": (("y", "x"), grid.lat),
            "lon": (("y", "x"), grid.lon),
            "lev": ("lev", LEV),
            "dz": ("lev", DZ),
            "areacello": (("y", "x"), grid.area),
            "time": ("time", np.array(["2014-01-03T12", "2014-01-08T12"], "M8[ns]")),
        },
        attrs={"grid_type": "gaussian"},
    )
    state = OM4Trajectory(ds, use_wfo=False).state(1)
    expected = np.where(wet, np.arange(NLEV)[:, None, None], np.nan)
    np.testing.assert_array_equal(state.thetao, expected)


# -- woof-ocean on a GPU ----------------------------------------------------------


@pytest.mark.manual
@pytest.mark.cuda
def test_woof_teacher_advances_an_om4_state():
    """Needs woof-ocean, a GPU, and WOOF_OCEAN_CASE pointing at an ocean-only 1° case."""
    pytest.importorskip("gpuwm_ocean")
    from samudra.teacher.probe import DEFAULT_DATA
    from samudra.teacher.woof import WoofOceanTeacher

    case = os.environ.get("WOOF_OCEAN_CASE")
    if not case:
        pytest.skip("Set WOOF_OCEAN_CASE to an ocean-only woof-ocean case")
    trajectory = OM4Trajectory.open(os.environ.get("OM4_DATA", DEFAULT_DATA))
    teacher = WoofOceanTeacher(case, trajectory.grid)
    k = (2014 - 1958) * 73
    out = teacher.advance(
        trajectory.state(k), trajectory.forcing(k), trajectory.forcing(k + 1)
    )
    for name, array in out.fields().items():
        mask = teacher.valid.for_field(name)
        assert np.isfinite(array[mask]).all()
        assert np.isnan(array[~mask]).all()
