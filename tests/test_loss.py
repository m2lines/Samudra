# SPDX-FileCopyrightText: 2026 Samudra Authors
# SPDX-License-Identifier: Apache-2.0

import pydantic
import pytest
import torch
from pydantic import TypeAdapter

from samudra.config import DynamicLossConfig, Loss, MultiscaleLossConfig, build_loss_fn
from samudra.utils.ctx import BatchGrid
from samudra.utils.loss import DynamicLoss, block_mean_error, loss_fn_from_metric


def grid(mask):
    coords = (torch.arange(mask.shape[-2]), torch.arange(mask.shape[-1]))
    return BatchGrid(mask, coords, coords)


def test_mse_equal_errors_have_equal_weight_despite_wet_fraction():
    mask = torch.tensor([[[True, True], [True, True]], [[True, False], [False, False]]])
    pred = torch.full((2, 2, 2, 2), 2.0, requires_grad=True)
    target = torch.zeros_like(pred)
    actual = loss_fn_from_metric("mse")(pred, target, grid(mask))
    torch.testing.assert_close(actual, torch.tensor([4.0, 4.0]))
    actual.sum().backward()
    assert pred.grad is not None
    assert torch.equal(pred.grad[:, 1, 0, 0], torch.tensor([2.0, 2.0]))
    assert torch.count_nonzero(pred.grad[:, 1, 1]) == 0


def test_legacy_mse_exactly_preserves_full_grid_values_and_gradients():
    mask = torch.tensor([[[True, True], [True, True]], [[True, False], [False, False]]])
    pred = torch.arange(16, dtype=torch.float64).reshape(2, 2, 2, 2).requires_grad_()
    target = torch.ones_like(pred)
    actual = loss_fn_from_metric("legacy_mse")(pred, target, grid(mask))
    expected = torch.nn.functional.mse_loss(
        pred * mask, target * mask, reduction="none"
    ).mean((0, 2, 3))
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    (grad_actual,) = torch.autograd.grad(actual.sum(), pred, retain_graph=True)
    (grad_expected,) = torch.autograd.grad(expected.sum(), pred)
    torch.testing.assert_close(grad_actual, grad_expected, rtol=0, atol=0)


def test_mse_ignores_nonfinite_land_and_all_dry_channels():
    mask = torch.tensor([[[True, False]], [[False, False]]])
    pred = torch.tensor(
        [[[[3.0, float("nan")]], [[float("inf"), float("nan")]]]], requires_grad=True
    )
    target = torch.tensor([[[[1.0, float("inf")]], [[float("nan"), 5.0]]]])
    loss = loss_fn_from_metric("mse")(pred, target, grid(mask))
    torch.testing.assert_close(loss, torch.tensor([4.0, 0.0]))
    loss.sum().backward()
    torch.testing.assert_close(pred.grad, torch.tensor([[[[4.0, 0.0]], [[0.0, 0.0]]]]))


def test_nonfinite_wet_data_is_not_hidden():
    pred = torch.tensor([[[[float("nan")]]]])
    ctx = grid(torch.ones((1, 1, 1), dtype=torch.bool))
    assert torch.isnan(
        loss_fn_from_metric("mse")(pred, torch.zeros_like(pred), ctx)
    ).all()


@pytest.mark.parametrize(
    "dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64]
)
def test_large_grid_and_history_channels(dtype):
    mask = torch.zeros((4, 256, 512), dtype=torch.bool)
    mask[0, :128] = True
    mask[1, :64] = True
    mask[2:] = mask[:2]  # Two time-major output states.
    pred = torch.full((2, 4, 256, 512), 2.0, dtype=dtype, requires_grad=True)
    result = loss_fn_from_metric("mse")(pred, torch.zeros_like(pred), grid(mask))
    torch.testing.assert_close(
        result,
        torch.full(
            (4,), 4.0, dtype=torch.float64 if dtype == torch.float64 else torch.float32
        ),
    )
    result.sum().backward()
    assert pred.grad is not None
    assert pred.grad.isfinite().all()
    assert torch.count_nonzero(pred.grad.masked_select(~mask[None])) == 0


@pytest.mark.parametrize("metric", ["mse", "legacy_mse"])
@pytest.mark.parametrize("dynamic", [False, True])
def test_config_builds_plain_and_dynamic_variants(metric, dynamic):
    value = dict(type="dynamic", metric=metric, limit=20) if dynamic else metric
    config: Loss = TypeAdapter(Loss).validate_python(value)
    fn = build_loss_fn(config, torch.device("cpu"), 2, "constant")
    mask = torch.tensor([[[True, True]], [[True, False]]])
    pred = torch.full((1, 2, 1, 2), 2.0)
    actual = fn(pred, torch.zeros_like(pred), grid(mask))
    expected = torch.tensor([4.0, 4.0 if metric == "mse" else 2.0])
    torch.testing.assert_close(actual, expected)
    assert DynamicLossConfig().metric == "mse"


def equal_area_grid(mask):
    """A grid whose cells all have the same area (every latitude is 0)."""
    lat, lon = torch.zeros(mask.shape[-2]), torch.arange(mask.shape[-1])
    return BatchGrid(mask, (lat, lon), (lat, lon))


@pytest.mark.parametrize("shape", [(4, 4), (5, 5)])
@pytest.mark.parametrize("block", [1, 2, 3, "global"])
def test_block_error_of_a_one_cell_error_equals_its_cell_mse(shape, block):
    # Independent cell errors score their variance at every block size, ragged
    # edge tiles included: a lone error is the extreme case, exactly.
    mask = torch.ones((1, *shape), dtype=torch.bool)
    mask[0, 0, 1] = False
    pred = torch.zeros((1, 1, *shape), dtype=torch.float64)
    pred[0, 0, -1, -1] = 3.0
    ctx = equal_area_grid(mask)
    expected = loss_fn_from_metric("mse")(pred, torch.zeros_like(pred), ctx)
    actual = block_mean_error(pred, torch.zeros_like(pred), ctx, block)
    torch.testing.assert_close(actual, expected)


@pytest.mark.parametrize("block", [2, "global"])
def test_block_error_scores_a_shared_bias_once_per_cell_and_cancelling_errors_zero(
    block,
):
    mask = torch.ones((2, 4, 4), dtype=torch.bool)
    ctx = equal_area_grid(mask)
    checkerboard = (torch.arange(4)[:, None] + torch.arange(4)[None, :]) % 2 * 2 - 1
    pred = torch.stack([torch.full((4, 4), 0.5), 0.5 * checkerboard])[None]
    pred = pred.to(torch.float64)
    cell_mse = loss_fn_from_metric("mse")(pred, torch.zeros_like(pred), ctx)
    torch.testing.assert_close(cell_mse, torch.tensor([0.25, 0.25]).double())
    cells_per_block = 16 if block == "global" else 4
    actual = block_mean_error(pred, torch.zeros_like(pred), ctx, block)
    torch.testing.assert_close(
        actual, torch.tensor([0.25 * cells_per_block, 0.0]).double()
    )


def test_global_block_error_weights_cells_by_area():
    # cos(60°) = 1/2: +1 there and -1/2 at the equator integrate to zero.
    mask = torch.ones((1, 2, 1), dtype=torch.bool)
    lat, lon = torch.tensor([60.0, 0.0]), torch.tensor([0.0])
    ctx = BatchGrid(mask, (lat, lon), (lat, lon))
    pred = torch.tensor([[[[1.0], [-0.5]]]], dtype=torch.float64)
    actual = block_mean_error(pred, torch.zeros_like(pred), ctx, "global")
    torch.testing.assert_close(actual, torch.zeros(1, dtype=torch.float64))


def test_block_error_ignores_land_and_dry_channels_but_not_wet_nonfinite():
    mask = torch.tensor(
        [[[True, False], [True, True]], [[False, False], [False, False]]]
    )
    ctx = equal_area_grid(mask)
    pred = torch.tensor(
        [[[[1.0, float("nan")], [1.0, 1.0]], [[float("inf"), 2.0], [3.0, 4.0]]]],
        requires_grad=True,
    )
    target = torch.tensor([[[[0.0, float("inf")], [0.0, 0.0]], [[0.0] * 2] * 2]])
    loss = block_mean_error(pred, target, ctx, "global")
    torch.testing.assert_close(loss, torch.tensor([3.0, 0.0]))
    loss.sum().backward()
    assert pred.grad is not None
    assert torch.count_nonzero(pred.grad.masked_select(~mask[None])) == 0
    pred = pred.detach().clone()
    pred[0, 0, 0, 0] = float("nan")
    assert block_mean_error(pred, target, ctx, "global")[0].isnan()


@pytest.mark.parametrize("block", [1, 2, "global"])
def test_block_error_is_finite_on_a_grid_with_pole_rows(block):
    # cos(90°) rounds below zero in float32; with 5 rows, block 2 leaves a
    # ragged tile holding only the pole row.
    mask = torch.ones((1, 5, 3), dtype=torch.bool)
    lat, lon = torch.linspace(-90, 90, 5), torch.arange(3.0)
    ctx = BatchGrid(mask, (lat, lon), (lat, lon))
    pred = torch.ones((1, 1, 5, 3), requires_grad=True)
    loss = block_mean_error(pred, torch.zeros_like(pred), ctx, block)
    assert loss.isfinite().all()
    loss.sum().backward()
    assert pred.grad is not None and pred.grad.isfinite().all()


def test_block_error_gives_pole_rows_no_area_in_float64():
    # cos(90°) is 6e-17, not 0, in float64: a pole row alone must still score 0.
    mask = torch.tensor([[[True], [False], [True]]])
    lat, lon = torch.tensor([-90.0, 0.0, 90.0], dtype=torch.float64), torch.zeros(1)
    ctx = BatchGrid(mask, (lat, lon), (lat, lon))
    pred = torch.ones((1, 1, 3, 1), dtype=torch.float64)
    for block in (1, "global"):
        loss = block_mean_error(pred, torch.zeros_like(pred), ctx, block)
        torch.testing.assert_close(loss, torch.zeros(1, dtype=torch.float64))


def test_block_error_rejects_a_curvilinear_grid():
    mask = torch.ones((1, 2, 2), dtype=torch.bool)
    lat2d = torch.zeros((2, 2))
    ctx = BatchGrid(mask, (lat2d, lat2d), (lat2d, lat2d))
    pred = torch.zeros((1, 1, 2, 2))
    with pytest.raises(ValueError, match="1-D latitudes"):
        block_mean_error(pred, pred, ctx, "global")


@pytest.mark.parametrize("dynamic", [False, True])
def test_multiscale_config_adds_weighted_block_errors_to_the_cell_loss(dynamic):
    config: Loss = TypeAdapter(Loss).validate_python(
        dict(
            type="multiscale",
            metric="mse",
            scales=[dict(block="global", weight=2.0), dict(block=1)],
            dynamic=dynamic,
        )
    )
    assert isinstance(config, MultiscaleLossConfig)
    fn = build_loss_fn(config, torch.device("cpu"), 2, "constant")
    assert isinstance(fn, DynamicLoss) == dynamic
    mask = torch.ones((2, 2, 2), dtype=torch.bool)
    ctx = equal_area_grid(mask)
    pred = torch.full((1, 2, 2, 2), 0.5)
    pred[0, 1, 0, 0] = -0.5
    target = torch.zeros_like(pred)
    cell = loss_fn_from_metric("mse")(pred, target, ctx)
    expected = (
        cell + 2.0 * block_mean_error(pred, target, ctx, "global") + cell
    )  # a 1-cell block scores the cell MSE
    torch.testing.assert_close(fn(pred, target, ctx), expected)


@pytest.mark.parametrize("metric", ["mse", "legacy_mse"])
def test_multiscale_one_cell_blocks_score_the_cell_metric(metric):
    # Calibration: with one-cell blocks every error is independent, so each
    # block term equals the cell term, also when land counts as zero error.
    mask = torch.tensor(
        [[[True, True], [True, False]], [[True, False], [False, False]]]
    )
    ctx = equal_area_grid(mask)
    pred = torch.tensor([[[[1.0, -2.0], [3.0, 9.0]], [[2.0, 9.0], [9.0, 9.0]]]])
    target = torch.zeros_like(pred)
    fn = build_loss_fn(
        MultiscaleLossConfig.model_validate(
            dict(metric=metric, scales=[dict(block=1)])
        ),
        torch.device("cpu"),
        2,
        "constant",
    )
    cell = loss_fn_from_metric(metric)(pred, target, ctx)
    torch.testing.assert_close(fn(pred, target, ctx), 2 * cell)


@pytest.mark.parametrize(
    "value, match",
    [
        (dict(scales=[]), "at least 1"),
        (dict(scales=[dict(block=2), dict(block=2)]), "unique"),
        (dict(scales=[dict(block=0)]), "greater than or equal to 1"),
        (dict(scales=[dict(block="global")], limit=10), "only with dynamic"),
        (dict(scales=[dict(block="global")], metric="mae"), "'mse' or 'legacy_mse'"),
    ],
)
def test_multiscale_config_rejects_invalid_scales(value, match):
    with pytest.raises(pydantic.ValidationError, match=match):
        MultiscaleLossConfig.model_validate(value)
