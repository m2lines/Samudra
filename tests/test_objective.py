# SPDX-FileCopyrightText: 2026 Samudra Authors
#
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch
from torch import nn

from samudra.datasets import ModelBatch
from samudra.emulator import Emulator, RolloutState
from samudra.objective import Rollout
from samudra.targets import Increments
from samudra.utils.ctx import BatchGrid


def squared_error(prediction, label, ctx):
    return ((prediction - label) ** 2).mean(dim=(0, 2, 3))


def one_cell_grid() -> BatchGrid:
    coordinate = torch.zeros(1)
    return BatchGrid(
        torch.ones((1, 1, 1), dtype=torch.bool),
        (coordinate, coordinate),
        (coordinate, coordinate),
    )


class PlusOne(torch.nn.Module):
    """With a residual head, predicts the newest state plus one."""

    def forward(self, prognostic, boundary, ctx):
        return torch.ones_like(prognostic[:, :1])


class Scale(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor(0.5))

    def forward(self, prognostic, boundary, ctx):
        return prognostic * self.weight


def test_two_input_one_output_rollout_feeds_predictions_into_the_history():
    # From [0, 2], each step predicts the newest state plus one, and the
    # history shifts: [0, 2] -> [2, 3] -> [3, 4]. Labels 3 and 4 match only if
    # the second step sees the first step's prediction as its newest state.
    batch = ModelBatch(one_cell_grid())
    for label in (3.0, 4.0):
        batch.append(
            torch.tensor([[[[0.0]], [[2.0]]]]),
            torch.zeros((1, 2, 1, 1)),
            torch.tensor([[[[label]]]]),
        )
    emulator = Emulator(
        PlusOne(),
        out_channels=1,
        input_steps=2,
        target=Increments(scale=torch.ones(1), output_steps=1),
    )

    output = Rollout(squared_error).loss(emulator, batch)

    assert output.loss_per_channel.tolist() == [0.0]


def test_detach_every_step_leaves_only_the_first_step_on_the_initial_state():
    def initial_state_gradient(steps: int, detach_every: int) -> torch.Tensor:
        initial = torch.ones((1, 1, 1, 1), requires_grad=True)
        batch = ModelBatch(one_cell_grid())
        for _ in range(steps):
            batch.append(initial, torch.zeros((1, 1, 1, 1)), torch.zeros(1, 1, 1, 1))
        emulator = Emulator(Scale(), out_channels=1, input_steps=1)
        Rollout(squared_error, detach_every=detach_every).loss(
            emulator, batch
        ).loss.backward()
        assert initial.grad is not None
        return initial.grad

    first_step_only = initial_state_gradient(steps=1, detach_every=0)

    torch.testing.assert_close(
        initial_state_gradient(steps=3, detach_every=1), first_step_only
    )
    assert not torch.allclose(
        initial_state_gradient(steps=3, detach_every=0), first_step_only
    )


def test_rollout_passes_the_context_positionally_as_validation_does():
    # A loss may name its third argument anything, like `grid`.
    seen = []

    def loss(pred, target, grid):
        seen.append(grid)
        return (pred - target).square().mean(dim=(0, 2, 3))

    ctx = BatchGrid(
        torch.ones((1, 1, 1), dtype=torch.bool),
        (torch.zeros(1), torch.zeros(1)),
        (torch.zeros(1), torch.zeros(1)),
    )
    batch = ModelBatch(ctx)
    batch.append(
        torch.zeros(1, 1, 1, 1), torch.zeros(1, 0, 1, 1), torch.ones(1, 1, 1, 1)
    )
    emulator = Emulator(PlusOne(), out_channels=1, input_steps=1)

    Rollout(loss).loss(emulator, batch)

    assert seen == [ctx]


def _batch(steps: int, inputs=None) -> ModelBatch:
    ctx = BatchGrid(
        torch.ones((1, 1, 1), dtype=torch.bool),
        (torch.zeros(1), torch.zeros(1)),
        (torch.zeros(1), torch.zeros(1)),
    )
    batch = ModelBatch(ctx)
    for step in range(steps):
        batch.append(
            torch.zeros(1, 1, 1, 1),
            torch.zeros(1, 0, 1, 1),
            torch.zeros(1, 1, 1, 1),
            None if inputs is None else inputs(step),
        )
    return batch


class Counter(Emulator):
    """Carries a count in memory and predicts it, so each step shows the last."""

    def __init__(self):
        super().__init__(torch.nn.Identity(), out_channels=1, input_steps=1)

    def start(self, history, ctx):
        return RolloutState(history, memory={"count": torch.zeros(())})

    def predict(self, state, forcing, ctx, **inputs):
        count = state.memory["count"] + 1
        return torch.full_like(state.history, float(count)), {"count": count}


def _predictions_seen(emulator, batch) -> list[float]:
    seen = []

    def loss(pred, target, ctx):
        seen.append(float(pred.mean()))
        return pred.mean(dim=(0, 2, 3))

    Rollout(loss).loss(emulator, batch)
    return seen


def test_rollout_carries_the_emulator_memory_from_step_to_step():
    assert _predictions_seen(Counter(), _batch(3)) == [1.0, 2.0, 3.0]


def test_rollout_passes_each_step_its_own_inputs():
    class ShowsTime(Emulator):
        inputs = ("time",)

        def predict(self, state, forcing, ctx, **inputs):
            return torch.full_like(state.history, float(inputs["time"])), state.memory

    emulator = ShowsTime(torch.nn.Identity(), out_channels=1, input_steps=1)
    batch = _batch(3, inputs=lambda step: {"time": torch.tensor(10.0 + step)})

    assert _predictions_seen(emulator, batch) == [10.0, 11.0, 12.0]


class Normalized(nn.Module):
    """A scale after a BatchNorm, whose running statistics a step updates."""

    def __init__(self) -> None:
        super().__init__()
        self.norm = nn.BatchNorm2d(1)
        self.weight = nn.Parameter(torch.tensor(0.5))

    def forward(self, prognostic, boundary, ctx):
        return self.norm(prognostic) * self.weight


def _trained_once(checkpoint_steps: bool) -> tuple[torch.Tensor, Emulator]:
    torch.manual_seed(0)
    initial = torch.randn(4, 1, 3, 3, requires_grad=True)
    batch = ModelBatch(one_cell_grid())
    for _ in range(3):
        batch.append(initial, torch.zeros(4, 0, 3, 3), torch.randn(4, 1, 3, 3))
    emulator = Emulator(Normalized(), out_channels=1, input_steps=1).train()
    Rollout(squared_error, checkpoint_steps=checkpoint_steps).loss(
        emulator, batch
    ).loss.backward()
    assert initial.grad is not None
    return initial.grad, emulator


def test_checkpointing_steps_keeps_the_gradients():
    kept, kept_emulator = _trained_once(checkpoint_steps=False)
    recomputed, recomputed_emulator = _trained_once(checkpoint_steps=True)
    torch.testing.assert_close(recomputed, kept, rtol=0, atol=0)
    weight = [e.network.weight.grad for e in (kept_emulator, recomputed_emulator)]
    torch.testing.assert_close(weight[1], weight[0], rtol=0, atol=0)


def test_checkpointing_steps_counts_each_step_once_in_running_statistics():
    _, kept = _trained_once(checkpoint_steps=False)
    _, recomputed = _trained_once(checkpoint_steps=True)
    torch.testing.assert_close(
        recomputed.network.state_dict(), kept.network.state_dict(), rtol=0, atol=0
    )


def test_checkpointing_steps_leaves_buffers_the_step_does_not_change():
    class Weighted(Emulator):
        """Weights its loss by a buffer, read outside the step."""

        def __init__(self, *args, **kwargs) -> None:
            super().__init__(*args, **kwargs)
            self.register_buffer("weight", torch.full((1, 1, 1, 1), 2.0))

        def loss_coordinates(self, prognostic, prediction, label):
            return prediction * self.weight, label * self.weight

    initial = torch.randn(2, 1, 3, 3, requires_grad=True)
    batch = ModelBatch(one_cell_grid())
    for _ in range(3):
        batch.append(initial, torch.zeros(2, 0, 3, 3), torch.randn(2, 1, 3, 3))
    emulator = Weighted(Normalized(), out_channels=1, input_steps=1).train()

    # Writing to `weight` would fail this backward pass, which saved it.
    Rollout(squared_error, checkpoint_steps=True).loss(emulator, batch).loss.backward()


@pytest.mark.cuda
def test_checkpointing_steps_repeats_random_draws_on_the_gpu():
    class Dropped(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.weight = nn.Parameter(torch.tensor(0.5))

        def forward(self, prognostic, boundary, ctx):
            return nn.functional.dropout(prognostic, p=0.5, training=True) * self.weight

    def gradient(checkpoint_steps: bool) -> torch.Tensor:
        torch.manual_seed(0)
        initial = torch.randn(4, 1, 8, 8, device="cuda", requires_grad=True)
        batch = ModelBatch(one_cell_grid())
        for _ in range(3):
            batch.append(
                initial,
                torch.zeros(4, 0, 8, 8, device="cuda"),
                torch.randn(4, 1, 8, 8, device="cuda"),
            )
        emulator = Emulator(Dropped(), out_channels=1, input_steps=1).cuda()
        Rollout(squared_error, checkpoint_steps=checkpoint_steps).loss(
            emulator, batch
        ).loss.backward()
        assert initial.grad is not None
        return initial.grad

    torch.testing.assert_close(gradient(True), gradient(False))
