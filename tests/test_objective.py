# SPDX-FileCopyrightText: 2026 Samudra Authors
#
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from samudra.datasets import ModelBatch
from samudra.emulator import Emulator, RolloutState
from samudra.objective import Rollout
from samudra.targets import Increments
from samudra.utils.ctx import StepContext
from samudra.utils.metrics import DeclaredMetrics, declare
from tests.conftest import make_step_context


def squared_error(prediction, label, ctx):
    return ((prediction - label) ** 2).mean(dim=(0, 2, 3))


def one_cell_grid() -> StepContext:
    coordinate = torch.zeros(1)
    return make_step_context(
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
        output_steps=1,
        target=Increments(scale=torch.ones(1), output_steps=1),
    )

    output = Rollout(squared_error).loss(emulator, batch)

    assert output.loss_per_channel is not None
    assert output.loss_per_channel.tolist() == [0.0]


def test_detach_every_step_leaves_only_the_first_step_on_the_initial_state():
    def initial_state_gradient(steps: int, detach_every: int) -> torch.Tensor:
        initial = torch.ones((1, 1, 1, 1), requires_grad=True)
        batch = ModelBatch(one_cell_grid())
        for _ in range(steps):
            batch.append(initial, torch.zeros((1, 1, 1, 1)), torch.zeros(1, 1, 1, 1))
        emulator = Emulator(Scale(), out_channels=1, input_steps=1, output_steps=1)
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

    ctx = make_step_context(
        torch.ones((1, 1, 1), dtype=torch.bool),
        (torch.zeros(1), torch.zeros(1)),
        (torch.zeros(1), torch.zeros(1)),
    )
    batch = ModelBatch(ctx)
    batch.append(
        torch.zeros(1, 1, 1, 1), torch.zeros(1, 0, 1, 1), torch.ones(1, 1, 1, 1)
    )
    emulator = Emulator(PlusOne(), out_channels=1, input_steps=1, output_steps=1)

    Rollout(loss).loss(emulator, batch)

    assert seen == [ctx]


def _batch(steps: int, inputs=None) -> ModelBatch:
    ctx = make_step_context(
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
        super().__init__(
            torch.nn.Identity(), out_channels=1, input_steps=1, output_steps=1
        )

    def start(self, history, ctx, **inputs):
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

    emulator = ShowsTime(
        torch.nn.Identity(), out_channels=1, input_steps=1, output_steps=1
    )
    batch = _batch(3, inputs=lambda step: {"time": torch.tensor(10.0 + step)})

    assert _predictions_seen(emulator, batch) == [10.0, 11.0, 12.0]


class StartsFromSST(Emulator):
    """Starts from an observed field, not the history, and persists it."""

    start_inputs = ("sst",)

    def start(self, history, ctx, **inputs):
        return RolloutState(inputs["sst"])

    def predict(self, state, forcing, ctx, **inputs):
        return state.history, state.memory


def test_rollout_starts_from_the_batch_s_start_inputs():
    emulator = StartsFromSST(
        torch.nn.Identity(), out_channels=1, input_steps=1, output_steps=1
    )
    batch = _batch(2)
    batch.start_inputs = {"sst": torch.full((1, 1, 1, 1), 7.0)}

    assert _predictions_seen(emulator, batch) == [7.0, 7.0]


def test_the_default_start_refuses_a_missing_history():
    emulator = Emulator(
        torch.nn.Identity(), out_channels=1, input_steps=1, output_steps=1
    )
    with pytest.raises(ValueError, match="got None"):
        emulator.start(None, one_cell_grid())


def test_declaring_start_inputs_needs_a_start_that_reads_them():
    with pytest.raises(TypeError, match="doesn't override start"):

        class Forgets(Emulator):
            start_inputs = ("sst",)


@pytest.mark.parametrize(
    "metrics,problem",
    [
        ({"a": torch.tensor(1.0)}, "missing \\['b'\\]"),
        (
            {"a": torch.tensor(1.0), "b": torch.tensor(1.0), "c": torch.tensor(1.0)},
            "undeclared \\['c'\\]",
        ),
        ({"a": torch.tensor(1.0), "b": torch.ones(2)}, "0-d"),
    ],
)
def test_an_objective_reports_exactly_its_declared_scalars(metrics, problem):
    with pytest.raises(ValueError, match=problem):
        DeclaredMetrics(("a", "b")).stack(metrics, "cpu")


def test_an_optional_metric_averages_over_the_batches_that_report_it():
    declared = DeclaredMetrics(("skill", "reconstruction"), ("reconstruction",))
    batches = [
        {"skill": torch.tensor(1.0), "reconstruction": torch.tensor(4.0)},
        {"skill": torch.tensor(3.0)},
    ]
    logs: dict = {}

    totals = declared.stack(batches[0], "cpu") + declared.stack(batches[1], "cpu")
    declared.log(logs, "train", totals)
    declared.log(logs, "one", declared.stack(batches[1], "cpu"))

    assert logs == {"train/skill": 2.0, "train/reconstruction": 4.0, "one/skill": 3.0}


def test_optional_metrics_are_declared_metrics():
    with pytest.raises(ValueError, match="optional_metric_names"):
        DeclaredMetrics(("skill",), ("reconstruction",))


def test_metrics_move_to_the_trainer_s_device():
    # An objective may report a CPU constant while training runs elsewhere;
    # "meta" stands in for the trainer's GPU.
    metrics = {"a": torch.tensor(1.0), "b": torch.tensor(2, dtype=torch.int64)}
    stacked = DeclaredMetrics(("a", "b")).stack(metrics, "meta")
    assert stacked.device.type == "meta" and stacked.dtype == torch.float32


@pytest.mark.parametrize("names", [("a", "a"), ("a/b",), ("",), ["a"]])
def test_declared_metrics_hold_only_valid_names(names):
    with pytest.raises(ValueError):
        DeclaredMetrics(names)


def test_an_objective_without_metrics_declares_none():
    # None is what keeps the default objective's loop free of a collective.
    assert declare(Rollout(lambda *_: torch.zeros(1))) is None
