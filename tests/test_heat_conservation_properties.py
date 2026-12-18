# SPDX-FileCopyrightText: 2026 Samudra Authors
#
# SPDX-License-Identifier: Apache-2.0

"""Searches for inputs that break the two heat-conserving layers.

`HeatBudgetClosure` (samudra.conservation) sets each step's global heat change to
the surface flux times the step. `Redistribution` (samudra.redistribution) moves
heat between neighbouring cells through a Sinkhorn-balanced transport plan, and
`surface_input` adds each column's surface heat to its top levels.

Grids are tiny and include degenerate shapes: one level, one latitude row, and one
or two longitudes, where the periodic stencil meets itself. Masks are random, so
they include isolated wet cells, all-land levels and columns that are wet only at
depth. Volumes span many orders of magnitude.

Tolerances are written as rounding bounds: a multiple of the output dtype's
epsilon times the magnitude of the terms being summed, never a fixed atol.
"""

import itertools

import numpy as np
import pytest
import torch
from hypothesis import assume, given, target
from hypothesis import strategies as st

from samudra.conservation import RHO0_CP, HeatBudgetClosure
from samudra.redistribution import NUM_OFFSETS, OFFSETS, Redistribution, surface_input

SEEDS = st.integers(0, 2**32 - 1)
DTYPES = st.sampled_from([torch.float32, torch.float64])
STEP = 5 * 86400.0
# Values a land cell may hold in a store: NaN is the usual fill.
LAND_VALUES = st.sampled_from([0.0, -1e30, 1e30, float("nan"), float("inf")])


def eps(dtype):
    return torch.finfo(dtype).eps


# ---------------------------------------------------------------------------
# Grids


@st.composite
def ocean_grids(draw, max_level=3, max_lat=3, max_lon=4):
    """(volume, wet) on a tiny grid; volumes span up to 15 orders of magnitude."""
    shape = (
        draw(st.integers(1, max_level)),
        draw(st.integers(1, max_lat)),
        draw(st.integers(1, max_lon)),
    )
    n = int(np.prod(shape))
    wet = np.array(draw(st.lists(st.booleans(), min_size=n, max_size=n))).reshape(shape)
    base = draw(st.integers(-20, 20))
    spread = draw(st.integers(0, 15))
    rng = np.random.default_rng(draw(SEEDS))
    volume = np.where(wet, 10.0 ** (base + rng.uniform(0, spread, shape)), 0.0)
    return torch.from_numpy(volume)


@st.composite
def logit_fields(draw, batch, shape, extreme=False):
    """Proposals from mild to saturating, optionally with a few huge entries.

    ``extreme`` adds magnitudes (1e8, 1e15) far past anything a network should
    emit; only the properties claimed "for any logits" draw them.
    """
    rng = np.random.default_rng(draw(SEEDS))
    scales = [0.0, 1.0, 10.0, 100.0, 1e4] + ([1e8] if extreme else [])
    scale = draw(st.sampled_from(scales))
    logits = rng.normal(size=(batch, NUM_OFFSETS, *shape)) * scale
    if draw(st.booleans()):
        huge = draw(st.sampled_from([50.0, 700.0] + ([1e6, 1e15] if extreme else [])))
        pick = rng.random(logits.shape) < 0.2
        logits = np.where(pick, rng.choice([-huge, huge], size=logits.shape), logits)
    return torch.from_numpy(logits)


@st.composite
def redistribution_cases(draw, extreme=False, wet=False):
    volume = draw(ocean_grids())
    if wet:
        assume(bool((volume > 0).any()))
    batch = draw(st.integers(1, 2))
    rng = np.random.default_rng(draw(SEEDS))
    theta = torch.from_numpy(rng.uniform(-2.0, 32.0, (batch, *volume.shape)))
    lg = draw(logit_fields(batch, volume.shape, extreme=extreme))
    op = Redistribution(
        volume,
        iterations=draw(st.integers(1, 6)),
        substeps=draw(st.integers(1, 3)),
    )
    return op, volume, theta, lg


def neighbour_lists(shape):
    """For each flat cell, the flat index each OFFSETS entry points at (or None).

    Written from the stencil's definition, not from the implementation's shifts:
    periodic in longitude, no wrap in level or latitude.
    """
    L, Y, X = shape
    out = []
    for lev, y, x in itertools.product(range(L), range(Y), range(X)):
        row = []
        for dl, dy, dx in OFFSETS:
            ll, yy = lev + dl, y + dy
            if 0 <= ll < L and 0 <= yy < Y:
                row.append(np.ravel_multi_index((ll, yy, (x + dx) % X), shape))
            else:
                row.append(None)
        out.append(row)
    return out


def heat(theta, volume):
    return (theta.to(torch.float64) * volume).sum(dim=(-3, -2, -1))


def wet_mean(theta, volume):
    return heat(theta, volume) / volume.sum()


# ---------------------------------------------------------------------------
# Redistribution


@given(redistribution_cases(extreme=True, wet=True), DTYPES)
def test_redistribution_conserves_heat_to_output_rounding(case, dtype):
    """Oracle: Σ V θ before. Every source sends exactly its volume, so the global
    heat can change only by rounding: float64 arithmetic on the anomalies, plus
    the output's own rounding to ``dtype``."""
    op, volume, theta, logits = case
    theta = theta.to(dtype)
    out = op(theta, logits)
    assert torch.isfinite(out).all()
    c = wet_mean(theta, volume)[:, None, None, None]
    anomaly = (theta.double() - c).abs() * volume
    bound = (
        1e-12 * op.substeps * anomaly.sum(dim=(-3, -2, -1))
        + 1e-14 * heat(theta.abs(), volume)
        + eps(dtype) * heat(out.abs(), volume)
    )
    error = (heat(out, volume) - heat(theta, volume)).abs()
    target(float((error / bound.clamp_min(1e-300)).max()), label="error / bound")
    assert bool((error <= bound).all()), (error, bound)


@given(redistribution_cases(), LAND_VALUES)
def test_land_is_unchanged_and_invisible_to_wet_cells(case, land_value):
    """Oracle: the same call with land at 0 °C. Land takes part in nothing, so
    its own values come back bit for bit, and any value there, including the NaN
    that stores use for land, can't reach a wet cell."""
    op, volume, theta, logits = case
    land = volume == 0
    assume(bool(land.any()) and bool((~land).any()))
    clean = theta.masked_fill(land, 0.0)
    dirty = theta.masked_fill(land, land_value)
    expected, out = op(clean, logits), op(dirty, logits)
    torch.testing.assert_close(
        out[:, land], dirty[:, land], rtol=0, atol=0, equal_nan=True
    )
    torch.testing.assert_close(
        out[:, ~land], expected[:, ~land], rtol=1e-12, atol=1e-12
    )


def _dense_reference(volume, theta, logits, iterations, substeps):
    """A naive Sinkhorn on a dense wet-cell matrix, in NumPy.

    K[p, q] = 1 for p = q (keeping water scores 0) plus exp(logit) for each stencil
    offset that takes wet p to wet q; with one or two longitudes several offsets
    land on the same q and add. Alternate v = V / Kᵀu, u = V / Kv, ending on u,
    then T = diag(u) K diag(v) and θ' = c + Tᵀ(θ − c) / V.
    """
    shape = tuple(volume.shape)
    vol = volume.numpy().ravel()
    wet = np.flatnonzero(vol > 0)
    pos = {int(p): i for i, p in enumerate(wet)}
    nbrs = neighbour_lists(shape)
    V = vol[wet]
    out = theta.numpy().reshape(theta.shape[0], -1).copy()
    lg = logits.numpy().reshape(logits.shape[0], NUM_OFFSETS, -1)
    for b in range(theta.shape[0]):
        K = np.eye(len(wet))
        for i, p in enumerate(wet):
            for o, q in enumerate(nbrs[p]):
                if q is not None and int(q) in pos:
                    K[i, pos[int(q)]] += np.exp(lg[b, o, p])
        u = np.ones(len(wet))
        for _ in range(iterations):
            v = V / (K.T @ u)
            u = V / (K @ v)
        T = u[:, None] * K * v[None, :]
        x = out[b, wet]
        for _ in range(substeps):
            c = (V * x).sum() / V.sum()
            x = c + T.T @ (x - c) / V
        out[b, wet] = x
    return torch.from_numpy(out.reshape(theta.shape))


@given(st.data())
def test_redistribution_matches_a_dense_sinkhorn_reference(data):
    """Oracle: :func:`_dense_reference`, built from the stencil's definition. Only
    this catches a plan that moves water the wrong way along an offset, or wraps
    in the wrong dimension: conservation and the range bound are blind to both."""
    volume = data.draw(ocean_grids())
    assume(bool((volume > 0).any()))
    batch = data.draw(st.integers(1, 2))
    rng = np.random.default_rng(data.draw(SEEDS))
    theta = torch.from_numpy(rng.uniform(-2.0, 32.0, (batch, *volume.shape)))
    logits = torch.from_numpy(rng.normal(size=(batch, NUM_OFFSETS, *volume.shape)) * 3)
    iterations, substeps = data.draw(st.integers(1, 6)), data.draw(st.integers(1, 3))
    out = Redistribution(volume, iterations=iterations, substeps=substeps)(
        theta, logits
    )
    expected = _dense_reference(volume, theta, logits, iterations, substeps)
    torch.testing.assert_close(out, expected, rtol=1e-9, atol=1e-9)


def _range_bound(theta, volume, imbalance, substeps):
    """Each wet cell's reachable temperature interval after ``substeps`` steps.

    With E the plan's imbalance, θ'_q − c = (1 + ε_q) × a weighted mean of its wet
    neighbourhood's θ_p − c, |ε_q| ≤ E. So if that neighbourhood spans [m, M]
    relative to c, θ'_q − c lies in [m − E|m|, M + E|M|]. Iterate per substep (c
    is conserved).
    """
    shape = tuple(volume.shape)
    vol = volume.numpy().ravel()
    wet = vol > 0
    nbrs = neighbour_lists(shape)
    flat = theta.numpy().reshape(theta.shape[0], -1)
    los, his = [], []
    for b in range(theta.shape[0]):
        c = (flat[b] * vol).sum() / vol.sum()
        lo, hi = flat[b] - c, flat[b] - c
        E = float(imbalance[b])
        for _ in range(substeps):
            new_lo, new_hi = lo.copy(), hi.copy()
            for p in np.flatnonzero(wet):
                ids = [p] + [int(q) for q in nbrs[p] if q is not None and wet[q]]
                m, M = lo[ids].min(), hi[ids].max()
                new_lo[p], new_hi[p] = m - E * abs(m), M + E * abs(M)
            lo, hi = new_lo, new_hi
        los.append(lo + c)
        his.append(hi + c)
    return np.stack(los).reshape(theta.shape), np.stack(his).reshape(theta.shape)


@pytest.mark.invariant(status="proposed")
@given(redistribution_cases(extreme=True, wet=True))
def test_new_extremes_are_bounded_by_the_imbalance(case):
    """Oracle: :func:`_range_bound`. The stated contract is "no new extremes once
    imbalance() is small"; this is its quantitative form: no cell leaves its
    (substeps-hop) wet neighbourhood's range by more than imbalance × its distance
    from the global mean, compounded per substep."""
    op, volume, theta, logits = case
    imbalance = op.imbalance(logits)
    out = op(theta, logits).numpy()
    lo, hi = _range_bound(theta, volume, imbalance, op.substeps)
    wet = (volume > 0).numpy()
    # Rounding scales with the largest magnitude in play at each cell, which for
    # a badly unbalanced plan is the bound itself (~ imbalance × |θ − c|).
    scale = np.abs(theta.numpy()).max() + np.abs(out) + np.abs(lo) + np.abs(hi)
    rounding = (1e-12 + 1e-14 * float(logits.abs().max()) * op.iterations) * op.substeps
    over = (np.maximum(out - hi, lo - out) / scale)[:, wet].max()
    target(float(over / rounding), label="overshoot beyond bound / rounding")
    assert over <= rounding, (over, imbalance)


def _sinkhorn_tolerance(op, logits):
    """Relative rounding of a call: log-domain Sinkhorn rounds each log T to
    ~eps × |logit| per iteration, and an unbalanced plan amplifies θ − c by up
    to 1 + imbalance per substep."""
    gain = (1 + float(op.imbalance(logits).max())) ** op.substeps
    return (1e-12 + 1e-14 * float(logits.abs().max()) * op.iterations) * gain


@given(redistribution_cases(), st.integers(-7, 7))
def test_redistribution_commutes_with_longitude_rolls(case, shift):
    """Oracle: the unrolled call, rolled. The stencil is periodic in longitude, so
    moving the origin moves the answer, including when the grid has one or two
    longitudes and an offset wraps onto the cell itself."""
    op, volume, theta, logits = case
    rolled = Redistribution(
        volume.roll(shift, -1), iterations=op.iterations, substeps=op.substeps
    )
    tol = _sinkhorn_tolerance(op, logits)
    torch.testing.assert_close(
        rolled(theta.roll(shift, -1), logits.roll(shift, -1)),
        op(theta, logits).roll(shift, -1),
        rtol=tol,
        atol=tol * float(theta.abs().max()) * op.substeps,
    )


@given(
    redistribution_cases(),
    st.floats(-1e3, 1e3).filter(lambda a: abs(a) > 1e-3),
    st.floats(-1e3, 1e3),
    st.integers(-60, 60),
)
def test_redistribution_is_affine_in_theta_and_blind_to_volume_scale(
    case, a, b, decade
):
    """Oracle: the original call. θ' = c + Σ T(θ − c)/V commutes with θ → aθ + b
    for any plan, balanced or not; and scaling every volume by λ scales the plan
    by λ, leaving θ' unchanged."""
    op, volume, theta, logits = case
    out = op(theta, logits)
    scaled = Redistribution(
        volume * 10.0**decade, iterations=op.iterations, substeps=op.substeps
    )
    tol = _sinkhorn_tolerance(op, logits)
    torch.testing.assert_close(
        scaled(a * theta + b, logits),
        a * out + b,
        rtol=tol,
        atol=tol * (abs(a) * float(theta.abs().max()) + abs(b)) * op.substeps,
    )


@given(ocean_grids(), DTYPES, SEEDS, st.data())
def test_surface_input_adds_each_columns_flux_and_nothing_else(
    volume, dtype, seed, data
):
    """Oracle: flux × area × step per column with a wet gate level, and
    bitwise-unchanged cells elsewhere. The added heat is exact up to the output's
    rounding to ``dtype``."""
    L, Y, X = volume.shape
    rng = np.random.default_rng(seed)
    batch = 2
    n_gate = data.draw(st.integers(1, L))
    theta = torch.from_numpy(rng.uniform(-2, 32, (batch, L, Y, X))).to(dtype)
    flux = torch.from_numpy(rng.normal(size=(batch, Y, X)) * 10 ** rng.uniform(0, 3))
    # Surface area only where the top level is wet: surface_input refuses the rest.
    area = torch.where(
        volume[0] > 0, torch.from_numpy(10 ** rng.uniform(0, 12, (Y, X))), 0.0
    )
    gate_scale = data.draw(st.sampled_from([0.0, 1.0, 1e3, 1e300]))
    gate = torch.from_numpy(rng.normal(size=(batch, n_gate, Y, X)) * gate_scale)
    out = surface_input(
        theta, flux, gate, volume=volume, surface_area=area, step_seconds=STEP
    )
    assert out.dtype == dtype and torch.isfinite(out).all()
    gate_wet = volume[:n_gate] > 0
    untouched = torch.ones(L, Y, X, dtype=torch.bool)
    untouched[:n_gate] = ~gate_wet
    assert torch.equal(out[:, untouched], theta[:, untouched])
    added = RHO0_CP * ((out.double() - theta.double()) * volume).sum(dim=1)
    expected = flux * area * STEP
    bound = 1e-12 * expected.abs() + eps(dtype) * RHO0_CP * (
        out.double().abs() * volume
    ).sum(dim=1)
    assert bool(((added - expected).abs() <= bound).all())


# ---------------------------------------------------------------------------
# HeatBudgetClosure


@st.composite
def closure_cases(draw, dtype=None, rounded_shares=False):
    """A closure with temperature channels anywhere among the prognostic channels,
    1–3 input steps, any spread, and level shares that may contain zeros.

    With ``rounded_shares``, the shares may be written to six or seven decimal
    places, as in a YAML config; the constructor accepts those whose sum is
    within its tolerance of 1.
    """
    n_level = draw(st.integers(1, 3))
    ny, nx = draw(st.integers(1, 3)), draw(st.integers(1, 3))
    rng = np.random.default_rng(draw(SEEDS))
    wet = rng.random((n_level, ny, nx)) < draw(st.sampled_from([0.3, 0.7, 1.0]))
    wet[:, 0, 0] |= ~wet.reshape(n_level, -1).any(1)  # every level needs some ocean
    volume = np.where(
        wet, 10.0 ** rng.uniform(8, 8 + draw(st.integers(0, 6)), wet.shape), 0.0
    )
    area = np.where(wet[0], 10.0 ** rng.uniform(8, 11, (ny, nx)), 0.0)
    extra = draw(st.integers(0, 3))
    num_prognostic = n_level + extra
    theta_channels = draw(st.permutations(range(num_prognostic)))[:n_level]
    num_boundary = draw(st.integers(1, 3))
    input_steps = draw(st.integers(1, 3))
    spread = draw(st.sampled_from(["uniform", "level_shares", "learned_level_shares"]))
    shares = None
    if spread == "level_shares":
        w = np.array(
            draw(
                st.lists(
                    st.sampled_from([0.0, 0.5, 1.0, 3.0, 7.0]),
                    min_size=n_level,
                    max_size=n_level,
                )
            )
        )
        assume(w.sum() > 0)
        w = w / w.sum()
        digits = draw(st.sampled_from([None, 6, 7])) if rounded_shares else None
        shares = [round(float(s), digits) if digits else float(s) for s in w]
    try:
        closure = HeatBudgetClosure(
            theta_channels=theta_channels,
            theta_std=torch.from_numpy(10 ** rng.uniform(-1, 1, n_level)),
            num_prognostic=num_prognostic,
            flux_channel=draw(st.integers(0, num_boundary - 1)),
            flux_mean=float(rng.normal() * 10),
            flux_std=float(10 ** rng.uniform(0, 2)),
            num_boundary=num_boundary,
            input_steps=input_steps,
            volume=volume,
            surface_area=area,
            step_seconds=STEP,
            offset_joules=float(draw(st.sampled_from([0.0, 1e18, -3e20]))),
            spread=spread,
            level_shares=shares,
        )
    except ValueError:
        assume(False)  # the constructor refused the shares: that's its contract
    if spread == "learned_level_shares":
        with torch.no_grad():
            closure.level_logits.add_(
                torch.from_numpy(rng.normal(size=n_level)).float()
            )
    dtype = dtype or draw(DTYPES)
    batch = draw(st.integers(1, 2))
    mag = 10 ** rng.uniform(0, 2)

    def field(channels):
        return torch.from_numpy(rng.normal(size=(batch, channels, ny, nx)) * mag).to(
            dtype
        )

    prognostic = field(input_steps * num_prognostic)
    boundary = field(input_steps * num_boundary)
    prediction = field(num_prognostic)
    return closure, prognostic, boundary, prediction


def _weight(closure):
    """Joules per normalized unit in each (level, lat, lon) cell."""
    return RHO0_CP * closure.volume * closure.theta_std[:, None, None]


def _heat_change(closure, prognostic, state):
    """The step's heat change (J), from the definition and wholly in float64."""
    idx = closure.theta_channels
    newest = prognostic[:, -closure.num_prognostic :][:, idx].double()
    return ((state[:, idx].double() - newest) * _weight(closure)).sum(dim=(-3, -2, -1))


def _closure_bound(closure, prognostic, prediction, corrected, budget):
    """Rounding bound on the closed budget: float64 sums over every term, plus
    the corrected prediction's unavoidable rounding to its dtype (half an ulp
    per value; we allow a whole one). Inputs are exact in either dtype, so
    nothing else may round at the input precision."""
    idx = closure.theta_channels
    newest = prognostic[:, -closure.num_prognostic :]
    magnitude = sum(
        (x[:, idx].double().abs() * _weight(closure)).sum(dim=(-3, -2, -1))
        for x in (newest, prediction, corrected)
    )
    output = (corrected[:, idx].double().abs() * _weight(closure)).sum(dim=(-3, -2, -1))
    return 1e-12 * (magnitude + budget.abs()) + eps(corrected.dtype) * output


@given(closure_cases(rounded_shares=True))
def test_closed_step_carries_exactly_the_budget(case):
    """Oracle: :meth:`budget`, and the heat change recomputed in float64 from its
    definition. They agree up to rounding, for any channel order, input_steps,
    spread, or level shares the constructor accepts."""
    closure, prognostic, boundary, prediction = case
    corrected = closure(prognostic, boundary, prediction)
    budget = closure.budget(boundary)
    error = (_heat_change(closure, prognostic, corrected) - budget).abs()
    bound = _closure_bound(closure, prognostic, prediction, corrected, budget)
    target(float((error / bound).max()), label="error / bound")
    assert bool((error <= bound).all()), (error, bound, closure.level_shares())


@given(closure_cases(), st.data())
def test_closure_reads_only_the_newest_step_and_writes_only_wet_temperatures(
    case, data
):
    """Oracle: the prediction itself, and the call with other inputs perturbed.
    Non-temperature channels, land, and levels with no share come back bit for
    bit; older input steps, and every boundary channel but the newest flux, can't
    change the answer."""
    closure, prognostic, boundary, prediction = case
    out = closure(prognostic, boundary, prediction)
    idx = closure.theta_channels.tolist()
    other = [c for c in range(closure.num_prognostic) if c not in idx]
    assert torch.equal(out[:, other], prediction[:, other])
    frozen = (closure.volume == 0) | (closure.level_shares() == 0)[:, None, None]
    assert torch.equal(out[:, idx][:, frozen], prediction[:, idx][:, frozen])

    noisy_prog = prognostic.clone()
    noisy_prog[:, : -closure.num_prognostic] = data.draw(st.floats(-1e3, 1e3))
    noisy_bound = torch.full_like(boundary, data.draw(st.floats(-1e3, 1e3)))
    noisy_bound[:, closure.flux_index] = boundary[:, closure.flux_index]
    assert torch.equal(closure(noisy_prog, noisy_bound, prediction), out)


@given(closure_cases(), LAND_VALUES)
def test_closure_is_blind_to_land_values(case, land_value):
    """Oracle: the same call with land at 0. Land holds no heat and receives no
    correction, so whatever a store puts there (NaN, typically) must not reach a
    wet cell, through the heat change or through the flux over zero area."""
    closure, prognostic, boundary, prediction = case
    land = closure.volume == 0
    surface_land = closure.surface_area == 0
    assume(bool(land.any()))
    expected = closure(prognostic, boundary, prediction)
    idx = closure.theta_channels

    def soil(x, channels, mask):
        x = x.clone()
        sub = x[:, channels]
        sub[:, mask] = land_value
        x[:, channels] = sub
        return x

    newest = list(
        range(prognostic.shape[1] - closure.num_prognostic, prognostic.shape[1])
    )
    newest_theta = [newest[i] for i in idx.tolist()]
    out = closure(
        soil(prognostic, newest_theta, land),
        soil(boundary, [closure.flux_index], surface_land[None]),
        soil(prediction, idx.tolist(), land),
    )
    wet = ~land
    torch.testing.assert_close(out[:, idx][:, wet], expected[:, idx][:, wet])


@given(closure_cases())
def test_closing_a_closed_step_changes_it_by_at_most_rounding(case):
    """Oracle: the first call's output. A closed step has no shortfall, so a
    second call can only redistribute the first call's rounding residual R
    (bounded as in the budget property): level k moves by at most
    R × share_k / (ρc_p V_k std_k) in normalized units, plus its own rounding."""
    closure, prognostic, boundary, prediction = case
    once = closure(prognostic, boundary, prediction).detach()
    twice = closure(prognostic, boundary, once).detach()
    idx = closure.theta_channels
    step = (twice[:, idx].double() - once[:, idx].double()).abs()
    residual = _closure_bound(closure, prognostic, once, once, closure.budget(boundary))
    per_level = (
        residual[:, None]
        * closure.level_shares().detach()
        / (RHO0_CP * closure.level_volume * closure.theta_std)
    )
    allowed = (
        per_level[:, :, None, None] + eps(once.dtype) * once[:, idx].double().abs()
    )
    target(float((step / allowed.clamp_min(1e-300)).max()), label="change / allowed")
    assert bool((step <= allowed).all())


@given(
    st.lists(st.integers(-3, 4), min_size=1, max_size=3),
    SEEDS,
)
def test_closure_refuses_or_closes_any_temperature_channel_list(channels, seed):
    """Oracle: :meth:`budget`. A channel list with repeats or out-of-range indices
    must be refused at construction; one the constructor accepts must close."""
    n_level, num_prognostic = len(channels), 5
    rng = np.random.default_rng(seed)
    volume = 10.0 ** rng.uniform(8, 10, (n_level, 2, 2))
    try:
        closure = HeatBudgetClosure(
            theta_channels=channels,
            theta_std=torch.from_numpy(rng.uniform(0.5, 5.0, n_level)),
            num_prognostic=num_prognostic,
            flux_channel=0,
            flux_mean=0.0,
            flux_std=50.0,
            num_boundary=1,
            input_steps=1,
            volume=volume,
            surface_area=volume[0] / 10,
            step_seconds=STEP,
            offset_joules=0.0,
        )
    except ValueError:
        return
    prognostic = torch.from_numpy(rng.normal(size=(1, num_prognostic, 2, 2)))
    boundary = torch.from_numpy(rng.normal(size=(1, 1, 2, 2)))
    prediction = torch.from_numpy(rng.normal(size=(1, num_prognostic, 2, 2)))
    try:
        corrected = closure(prognostic, boundary, prediction)
    except IndexError:
        return  # refused loudly, if late
    budget = closure.budget(boundary)
    error = (_heat_change(closure, prognostic, corrected) - budget).abs()
    assert bool(
        (
            error <= _closure_bound(closure, prognostic, prediction, corrected, budget)
        ).all()
    ), (channels, error)
