# SPDX-FileCopyrightText: 2026 Samudra Authors
#
# SPDX-License-Identifier: Apache-2.0

import torch

from samudra.datasets import ModelBatch
from samudra.emulator import Emulator
from samudra.models.residual import ResidualHead
from samudra.objective import Rollout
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
        residual=ResidualHead(scale=torch.ones(1), output_steps=1),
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
