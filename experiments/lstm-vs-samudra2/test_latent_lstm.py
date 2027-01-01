# SPDX-FileCopyrightText: 2026 Samudra Authors
#
# SPDX-License-Identifier: Apache-2.0

"""Checks of latent_lstm.py, at toy size.

uv run pytest experiments/lstm-vs-samudra2/test_latent_lstm.py
"""

from typing import cast

import latent_lstm
import pytest
import torch
from fixtures import CHANNELS, CTX, DATA, FORCING, GRID, carried, inputs

import samudra as sam
from samudra import ModelBatch
from samudra.objective import Rollout

TINY = {"widths": (8, 12, 16), "forcing_widths": (4, 4, 8), "dilations": (1, 2)}


def _emulator(**fields) -> latent_lstm.LatentEmulator:
    torch.manual_seed(0)
    config = latent_lstm.LatentLSTMConfig.model_validate({**TINY, **fields})
    return cast(latent_lstm.LatentEmulator, config.build(DATA).eval())


def test_a_latent_replaces_the_history():
    network = _emulator().network
    history, forcing = inputs(0)
    other, _ = inputs(1)
    with torch.no_grad():
        first, latent = network(history, forcing, CTX, None)
        from_other, _ = network(other, forcing, CTX, None)
        a, _ = network(history, forcing, CTX, latent)
        b, _ = network(other, forcing, CTX, latent)
    assert not torch.equal(first, from_other)  # Starting fresh, the history counts.
    torch.testing.assert_close(a, b, rtol=0, atol=0)  # Given a latent, it doesn't.


@pytest.mark.parametrize("carry", [True, False])
def test_the_latent_carries_only_with_carry(carry):
    seen = carried(_emulator(carry=carry))
    assert all((memory is None) == (not carry) for memory in seen)


def _rollout_batch(steps: int = 3) -> ModelBatch:
    """A rollout batch on the fixtures' grid: every cell wet, unit weights."""
    height, width = GRID
    axes = (torch.linspace(-80, 80, height), torch.arange(width) * (360.0 / width))
    names = [f"x_{k}" for k in range(CHANNELS)]  # Each channel on its own level.
    ctx = sam.StepContext(
        geometry=sam.Geometry.from_grid(
            lat=axes[0],
            lon=axes[1],
            wet=torch.ones((CHANNELS, height, width), dtype=torch.bool),
            thickness=[1.0] * CHANNELS,
            grid_type="gaussian",
        ),
        variables=sam.Variables.of(
            prognostic=names,
            forcing=[f"f_{k}" for k in range(FORCING)],
            input_steps=2,
            output_steps=1,
        ),
        grid=sam.BatchGrid(axes, axes),
    )
    batch = ModelBatch(ctx)
    generator = torch.Generator().manual_seed(2)
    history, _ = inputs(0)
    for _ in range(steps):
        batch.append(
            history,
            torch.randn(2, 2 * FORCING, *GRID, generator=generator),
            torch.randn(2, CHANNELS, *GRID, generator=generator),
        )
    return batch


def test_consistency_adds_its_weighted_term_to_the_rollouts_loss():
    def squared_error(pred, label, ctx):
        return (pred - label).square().mean(dim=(0, 2, 3))

    emulator, batch = _emulator().train(), _rollout_batch()
    plain = Rollout(squared_error)
    weighted = latent_lstm.ConsistentRollout(plain, weight=0.5)
    torch.manual_seed(1)
    reference = plain.loss(emulator, batch)
    torch.manual_seed(1)
    output = weighted.loss(emulator, batch)

    consistency = output.metrics["consistency"]
    assert consistency > 0
    torch.testing.assert_close(output.loss, reference.loss + 0.5 * consistency)
    torch.testing.assert_close(output.loss_per_channel, reference.loss_per_channel)
