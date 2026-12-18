# SPDX-FileCopyrightText: 2026 Samudra Authors
#
# SPDX-License-Identifier: Apache-2.0

"""Checks for the conserving redistribution operator and the surface input gate."""

import pytest
import torch

from samudra.conservation import RHO0_CP
from samudra.redistribution import (
    NUM_OFFSETS,
    OFFSETS,
    Redistribution,
    _shift,
    surface_input,
)

L, Y, X = 4, 5, 6


def grid(seed=0):
    gen = torch.Generator().manual_seed(seed)
    volume = (torch.rand(L, Y, X, generator=gen, dtype=torch.float64) + 0.5) * 1e12
    volume[:, 2, 3] = 0.0  # an island
    volume[3, :, :2] = 0.0  # a ridge at depth
    theta = torch.rand(2, L, Y, X, generator=gen, dtype=torch.float64) * 30 - 2
    logits = (
        torch.randn(2, NUM_OFFSETS, L, Y, X, generator=gen, dtype=torch.float64) * 2
    )
    return volume, theta, logits


def heat(theta, volume):
    return (theta.to(torch.float64) * volume).sum(dim=(-3, -2, -1))


@pytest.mark.parametrize("iterations,substeps", [(1, 1), (3, 4)])
def test_heat_is_conserved_exactly_however_far_from_balanced(iterations, substeps):
    volume, theta, logits = grid()
    op = Redistribution(volume, iterations=iterations, substeps=substeps)
    out = op(theta, logits)
    torch.testing.assert_close(
        heat(out, volume), heat(theta, volume), rtol=1e-12, atol=0
    )


def _neighbourhood_range(theta, volume):
    wet = volume > 0
    big = torch.finfo(theta.dtype).max
    hi = torch.where(wet, theta, -big)
    lo = torch.where(wet, theta, big)
    his, los = [hi], [lo]
    for o in OFFSETS:
        his.append(_shift(hi, o, -big))
        los.append(_shift(lo, o, big))
    return torch.stack(los).amin(0), torch.stack(his).amax(0)


def test_balanced_plans_create_no_new_extremes():
    volume, theta, logits = grid()
    op = Redistribution(volume, iterations=200)
    assert float(op.imbalance(logits).max()) < 1e-8
    lo, hi = _neighbourhood_range(theta, volume)
    out = op(theta, logits)
    wet = volume > 0
    assert bool((out[:, wet] >= lo[:, wet] - 1e-6).all())
    assert bool((out[:, wet] <= hi[:, wet] + 1e-6).all())


def test_a_plan_that_keeps_all_water_changes_nothing():
    volume, theta, _ = grid()
    logits = torch.full((2, NUM_OFFSETS, L, Y, X), -200.0, dtype=torch.float64)
    torch.testing.assert_close(Redistribution(volume)(theta, logits), theta)


def test_land_is_untouched_and_exchanges_nothing():
    volume, theta, logits = grid()
    out = Redistribution(volume, iterations=50)(theta, logits)
    land = volume == 0
    assert torch.equal(out[:, land], theta[:, land])
    # Make land absurdly hot: a balanced plan's wet cells can't feel it.
    hot = theta.clone()
    hot[:, land] = 1e6
    torch.testing.assert_close(
        Redistribution(volume, iterations=50)(hot, logits)[:, ~land], out[:, ~land]
    )


def test_longitude_wraps():
    volume, theta, logits = grid()
    op = Redistribution(volume, iterations=20)
    rolled = Redistribution(volume.roll(2, dims=-1), iterations=20)
    torch.testing.assert_close(
        rolled(theta.roll(2, dims=-1), logits.roll(2, dims=-1)),
        op(theta, logits).roll(2, dims=-1),
    )


def test_gradients_reach_the_logits_in_float32():
    volume, theta, logits = grid()
    logits = logits.float().requires_grad_()
    out = Redistribution(volume)(theta.float(), logits)
    assert out.dtype == torch.float32
    out.square().sum().backward()
    assert logits.grad is not None and bool(logits.grad.abs().sum() > 0)


def test_surface_input_adds_each_columns_flux_to_its_top_levels():
    volume, theta, _ = grid()
    area = torch.where(volume[0] > 0, 2e10, 0.0).to(torch.float64)
    flux = torch.randn(2, Y, X, dtype=torch.float64) * 100
    gate = torch.randn(2, 2, Y, X, dtype=torch.float64)
    out = surface_input(
        theta, flux, gate, volume=volume, surface_area=area, step_seconds=432000.0
    )
    added = RHO0_CP * ((out - theta) * volume).sum(dim=1)
    expected = flux * area * 432000.0
    torch.testing.assert_close(added, expected, rtol=1e-9, atol=1e3)
    assert torch.equal(out[:, 2:], theta[:, 2:])


def test_neutral_gate_warms_a_columns_gate_levels_equally():
    volume, theta, _ = grid()
    volume[1] *= 1e-6  # a thin partial cell under the surface one
    area = torch.where(volume[0] > 0, 2e10, 0.0).to(torch.float64)
    flux = torch.full((2, Y, X), 100.0, dtype=torch.float64)
    gate = torch.zeros(2, 2, Y, X, dtype=torch.float64)
    out = surface_input(
        theta, flux, gate, volume=volume, surface_area=area, step_seconds=432000.0
    )
    rise = out[:, :2] - theta[:, :2]
    wet = volume[:2] > 0
    both = wet.all(0)
    torch.testing.assert_close(rise[:, 0][:, both], rise[:, 1][:, both])
