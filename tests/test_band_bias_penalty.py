# SPDX-FileCopyrightText: 2026 Samudra Authors
#
# SPDX-License-Identifier: Apache-2.0

import logging

import numpy as np
import pytest
import torch

from samudra.config import BandBiasPenaltyConfig
from samudra.utils.ctx import BatchGrid
from samudra.utils.loss import BandBiasPenalty
from samudra.utils.multiton import MultitonScope
from samudra.utils.output import RolloutLoss
from tests.conftest import TEST_FULL_DATA_LAYOUT
from tests.test_gradient_detaching import create_samudra_model  # noqa: F401 (fixture)

H, W = 6, 8
LAT = torch.linspace(-75.0, 75.0, H)
LON = torch.linspace(0.0, 315.0, W)
# Four channels per output step: a surface field and the variable's levels 0-2
# (0-10 m, 10-50 m, 50-150 m), stored out of depth order. Edges at 0 and 30 m
# split level 1. Each level has its own std.
CHANNELS = [3, 1, 2]  # channel of level 0, 1, 2
DZ = torch.tensor([10.0, 40.0, 100.0])
STD = torch.tensor([1.5, 2.0, 3.0])
EDGES = [0.0, 30.0]
# Thickness of each level inside each band, worked out by hand.
THICKNESS = np.array([[10.0, 20.0, 0.0], [0.0, 20.0, 100.0]])
OUTPUT_STEPS = 2


def make_penalty(weight=1.0, scale=1.0) -> BandBiasPenalty:
    return BandBiasPenalty(
        channels=CHANNELS,
        std=STD,
        dz=DZ,
        band_edges_m=EDGES,
        num_prognostic=4,
        weight=weight,
        scale=scale,
    )


def make_ctx() -> BatchGrid:
    mask = torch.ones(4, H, W, dtype=torch.bool)
    mask[2, :, :3] = False  # level 2 (channel 2) has land
    mask[1, 0, 0] = False  # level 1 (channel 1) has a little
    # Output steps are stacked time-major, with the same mask at each step.
    mask = mask.repeat(OUTPUT_STEPS, 1, 1)
    return BatchGrid(mask, (LAT, LON), (LAT, LON))


def oracle_band_errors(error: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Heat-content error per band over the whole ocean's volume, by loops in numpy.

    ``error`` is normalized, (batch, output_steps * 4, lat, lon).
    """
    area = np.cos(np.deg2rad(LAT.numpy().astype(np.float64)))[:, None]
    batch = error.shape[0]
    out = np.zeros((batch, len(THICKNESS)))
    for step in range(OUTPUT_STEPS):
        volume = 0.0
        heat = np.zeros((batch, len(THICKNESS)))
        for level, channel in enumerate(CHANNELS):
            c = step * 4 + channel
            wet = mask[c] * area
            volume += wet.sum() * float(DZ[level])
            physical = error[:, c] * float(STD[level])
            for band in range(len(THICKNESS)):
                heat[:, band] += (physical * wet).sum(axis=(-2, -1)) * THICKNESS[
                    band, level
                ]
        out += heat / volume / OUTPUT_STEPS
    return out


def test_signed_errors_match_an_independent_heat_content_oracle():
    """Random errors; levels out of order, each with its own std and land; a level
    split across bands; two output steps stacked time-major."""
    gen = torch.Generator().manual_seed(0)
    ctx = make_ctx()
    shape = (3, 4 * OUTPUT_STEPS, H, W)
    target = torch.randn(shape, generator=gen, dtype=torch.float64)
    pred = target + 0.1 * torch.randn(shape, generator=gen, dtype=torch.float64)

    got = make_penalty().signed_errors(pred, target, ctx)

    np.testing.assert_allclose(
        got.numpy(),
        oracle_band_errors((pred - target).numpy(), ctx.label_mask.numpy()),
        rtol=1e-10,
    )


def test_land_values_are_ignored():
    ctx = make_ctx()
    target = torch.zeros(1, 4 * OUTPUT_STEPS, H, W)
    pred = torch.full((1, 4 * OUTPUT_STEPS, H, W), 0.5, requires_grad=True)
    land = ~ctx.label_mask
    with torch.no_grad():
        target_nan = target.masked_fill(land, torch.nan)
    pred_nan = pred.masked_fill(land, torch.inf)
    penalty = make_penalty()

    clean = penalty.signed_errors(pred, target, ctx)
    dirty = penalty.signed_errors(pred_nan, target_nan, ctx)
    dirty.sum().backward()

    torch.testing.assert_close(dirty, clean)
    assert pred.grad is not None and torch.isfinite(pred.grad).all()


def test_penalty_averages_signed_errors_before_squaring():
    """Errors that cancel over the rollout cost nothing; a persistent one costs its
    square, once per rollout step, as the step-summed data loss counts."""
    penalty = make_penalty(weight=3.0, scale=0.5)
    a = torch.tensor([[0.2, -0.1]], dtype=torch.float64)

    cancelling, _ = penalty([a, -a])
    persistent, mean_error = penalty([a, a])

    assert float(cancelling) == 0.0
    torch.testing.assert_close(mean_error, a[0])
    assert float(persistent) == pytest.approx(
        3.0 * 2 * ((0.2 / 0.5) ** 2 + (0.1 / 0.5) ** 2)
    )


@pytest.mark.parametrize(
    "kwargs",
    [
        {"band_edges_m": [10.0, 30.0]},
        {"band_edges_m": [0.0, 30.0, 30.0]},
        {"band_edges_m": [0.0, 500.0]},
    ],
)
def test_penalty_rejects_bad_bands(kwargs):
    """Bands must start at the surface, increase, and each overlap a level."""
    args = dict(
        channels=CHANNELS, std=STD, dz=DZ, num_prognostic=4, weight=1.0, scale=1.0
    )
    with pytest.raises(ValueError):
        BandBiasPenalty(**(args | kwargs))


def test_config_builds_from_a_layout_in_depth_order():
    names = list(TEST_FULL_DATA_LAYOUT.prognostic_var_names)
    std = [float(i + 1) for i in range(len(names))]

    penalty = BandBiasPenaltyConfig(weight=1.0).build(TEST_FULL_DATA_LAYOUT, std)

    levels = [names[c] for c in penalty.channels.tolist()]
    assert levels == [f"thetao_{k}" for k in range(len(levels))]
    assert penalty.std.tolist() == [std[c] for c in penalty.channels.tolist()]
    assert penalty.band_names == ["0-700m", "700-2000m", "2000m-bottom"]
    with pytest.raises(ValueError, match="no depth levels"):
        BandBiasPenaltyConfig(variable="zos", weight=1.0).build(
            TEST_FULL_DATA_LAYOUT, std
        )


def test_model_rollout_returns_the_penalty_of_its_own_predictions(
    create_samudra_model,
):
    """The penalty is computed from the rollout's predictions and trains the model."""
    model, batch = create_samudra_model(0)
    penalty = BandBiasPenalty(
        channels=[0],
        std=torch.tensor([1.0]),
        dz=torch.tensor([5.0]),
        band_edges_m=[0.0],
        num_prognostic=1,
        weight=1.0,
        scale=0.1,
    )
    out = model(batch, loss_fn=torch.nn.MSELoss(), rollout_penalty=penalty)
    assert isinstance(out, RolloutLoss)

    with torch.no_grad():
        preds = model(batch)
        expected, _ = penalty(
            [
                penalty.signed_errors(p, batch.get_label(i), batch.ctx)
                for i, p in enumerate(preds)
            ]
        )
    torch.testing.assert_close(out.penalty, expected)

    out.penalty.backward()
    assert any(
        p.grad is not None and p.grad.abs().sum() > 0 for p in model.parameters()
    )


@pytest.mark.parametrize(
    "data_source,config_name",
    [("mock-om4", "train_default_2step.yaml")],
    indirect=True,
)
def test_trainer_runs_with_the_penalty_and_probes_gradients(train_config, caplog):
    from samudra.train import Trainer

    caplog.set_level(logging.INFO)
    train_config.epochs = 1
    train_config.band_bias_penalty = BandBiasPenaltyConfig(
        band_edges_m=[0.0, 20.0], weight=1.0, grad_norm_probe_batches=1
    )
    with MultitonScope():
        trainer = Trainer(train_config)
        trainer.run()

    assert trainer.rollout_penalty is not None
    assert "Gradient-norm probe, batch 0" in caplog.text
