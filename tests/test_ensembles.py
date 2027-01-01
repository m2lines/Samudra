# SPDX-FileCopyrightText: 2026 Samudra Authors
#
# SPDX-License-Identifier: Apache-2.0

"""Ensembles and noise: members are copies on the batch axis, and the library's
own rollouts seed the random state a stochastic network draws from."""

import dataclasses

import pytest
import torch

import samudra as sam
from samudra.utils.distributed import seeded_rng
from tests.conftest import make_step_context


def _unmeasured(ctx):
    """``ctx`` on a grid whose coordinates and areas aren't known, as a curved
    grid without its store's areas is."""
    geometry = dataclasses.replace(ctx.geometry, lat=None, lon=None, area=None)
    return dataclasses.replace(ctx, geometry=geometry)


@pytest.mark.parametrize("measured", [True, False], ids=["measured", "unmeasured"])
def test_a_repeated_batch_holds_each_window_s_members_together(measured):
    ctx = make_step_context(torch.ones(1, 3, 4, dtype=torch.bool))
    batch = sam.ModelBatch(ctx if measured else _unmeasured(ctx))
    for step in range(2):
        # Window w's tensors hold w, offset by field and step.
        windows = torch.arange(2.0).view(2, 1, 1, 1).expand(2, 1, 3, 4)
        batch.append(
            windows + 10 * step,
            windows + 10 * step + 1,
            windows + 10 * step + 2,
            {"date": windows + 10 * step + 3},
        )
    batch.start_inputs = {"sst": torch.arange(2.0).view(2, 1, 1, 1) + 100}

    repeated = batch.repeat_interleave(3)

    assert repeated.ctx is batch.ctx
    assert len(repeated) == len(batch)
    for original, copy in zip(batch, repeated, strict=True):
        for x, members in zip(original.tensors(), copy.tensors(), strict=True):
            assert members.shape[0] == 3 * x.shape[0]
            # Folding the members back gives each window's tensor, M times.
            folded = members.unflatten(0, (-1, 3))
            assert torch.equal(folded, x.unsqueeze(1).expand_as(folded))
    folded = repeated.start_inputs["sst"].unflatten(0, (-1, 3))
    assert torch.equal(folded, batch.start_inputs["sst"].unsqueeze(1).expand_as(folded))
    with pytest.raises(ValueError, match="positive int"):
        batch.repeat_interleave(0)


def test_a_seeded_rollout_repeats_its_draws_and_leaves_the_outer_stream_alone():
    cpu = torch.device("cpu")
    torch.manual_seed(0)
    expected_after = torch.rand(3)

    torch.manual_seed(0)
    with seeded_rng(7, cpu):
        first = torch.rand(3)
    with seeded_rng(7, cpu):
        second = torch.rand(3)

    assert torch.equal(first, second)
    assert torch.equal(torch.rand(3), expected_after)
