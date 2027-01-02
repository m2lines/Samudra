# SPDX-FileCopyrightText: 2026 Samudra Authors
#
# SPDX-License-Identifier: Apache-2.0

"""The rollout recipe page's code, run as written.

docs/concepts/rollout-recipe.md teaches users to copy ``Rollout.loss`` into a
subclass of their own and edit it, using public ``samudra`` names only. Its
copy must match ``Rollout.loss`` exactly, and its scheduled-sampling variant
must do what the page says.
"""

import re
from pathlib import Path
from typing import Any

import torch

import samudra as sam
from tests.conftest import make_step_context

PAGE = Path(__file__).parents[1] / "docs/concepts/rollout-recipe.md"
INPUT_STEPS, VARIABLES, FORCING, STEPS = 2, 2, 1, 3


def page_class(section: str, name: str) -> Any:
    """The class ``name`` from the first Python example in ``section``."""
    text = PAGE.read_text().split(f"## {section}\n")[1]
    code = re.search(r"```python\n(.*?)```", text, re.DOTALL)
    assert code is not None, f"no Python example under {section!r}"
    namespace: dict = {}
    exec(compile(code.group(1), str(PAGE), "exec"), namespace)
    return namespace[name]


def squared_error(prediction, label, ctx):
    error = torch.where(ctx.label_mask, prediction - label, 0.0)
    return error.square().mean(dim=(0, 2, 3))


class OffsetStart(sam.Emulator):
    """Starts from the history moved by a start input, so a rollout that
    doesn't pass the batch's start inputs fails.
    """

    start_inputs = ("offset",)

    def start(self, history, ctx, **inputs):
        return sam.RolloutState(history + inputs["offset"])


def emulator() -> sam.Emulator:
    torch.manual_seed(0)
    network = torch.nn.Conv2d((VARIABLES + FORCING) * INPUT_STEPS, VARIABLES, 1)

    class Network(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.conv = network

        def forward(self, prognostic, forcing, ctx):
            return self.conv(torch.cat((prognostic, forcing), dim=1))

    target = sam.targets.Increments(scale=torch.ones(VARIABLES), output_steps=1)
    return OffsetStart(
        Network(),
        out_channels=VARIABLES,
        input_steps=INPUT_STEPS,
        output_steps=1,
        target=target,
    )


def trajectory_batch(steps: int = STEPS) -> sam.ModelBatch:
    """A window cut from one true trajectory, as the data supplies it: each
    step's history is the previous step's moved on by its label.
    """
    generator = torch.Generator().manual_seed(1)
    states = torch.randn(steps + INPUT_STEPS, 2, VARIABLES, 3, 4, generator=generator)
    forcing = torch.randn(steps, 2, FORCING * INPUT_STEPS, 3, 4, generator=generator)
    wet = torch.rand(VARIABLES, 3, 4, generator=generator) > 0.3
    lat, lon = torch.linspace(-60, 60, 3), torch.linspace(0, 270, 4)
    batch = sam.ModelBatch(make_step_context(wet, (lat, lon), (lat, lon)))
    for k in range(steps):
        history = states[k : k + INPUT_STEPS].transpose(0, 1).flatten(1, 2)
        batch.append(history, forcing[k], states[k + INPUT_STEPS])
    batch.start_inputs = {"offset": torch.randn(2, 1, 1, 1, generator=generator)}
    return batch


def loss_and_gradients(objective, emulator, batch):
    emulator.zero_grad()
    output = objective.loss(emulator, batch)
    output.loss.backward()
    return output, [p.grad.clone() for p in emulator.parameters()]


def test_the_page_s_copy_of_the_recipe_matches_rollout_exactly():
    copy = page_class("The recipe", "MyRollout")
    model, batch = emulator(), trajectory_batch()
    for detach_every in (0, 2):
        expected, expected_grads = loss_and_gradients(
            sam.Rollout(squared_error, detach_every=detach_every), model, batch
        )
        copied, copied_grads = loss_and_gradients(
            copy(squared_error, detach_every=detach_every), model, batch
        )

        assert torch.equal(copied.loss_per_channel, expected.loss_per_channel)
        assert torch.equal(copied.loss, expected.loss)
        for copied_grad, expected_grad in zip(copied_grads, expected_grads):
            assert torch.equal(copied_grad, expected_grad)


def test_scheduled_sampling_always_fed_the_truth_sums_one_step_losses():
    # Fed the truth, each step predicts from the data's history for that step,
    # so the rollout's loss is the sum of each step's one-step loss.
    sampling = page_class("A variant: scheduled sampling", "ScheduledSampling")
    model, batch = emulator(), trajectory_batch()
    # A zero offset keeps each step's history the data's; the variant must
    # still pass the start inputs on.
    batch.start_inputs = {"offset": torch.zeros(2, 1, 1, 1)}
    one_step = sam.Rollout(squared_error)

    def per_channel(objective, batch):
        loss_per_channel = objective.loss(model, batch).loss_per_channel
        assert loss_per_channel is not None  # a Rollout reports one
        return loss_per_channel

    expected = torch.zeros(())
    for step in batch.steps:
        alone = sam.ModelBatch(batch.ctx)
        alone.append(step.prognostic, step.forcing, step.label)
        alone.start_inputs = batch.start_inputs
        expected = expected + per_channel(one_step, alone)

    forced = per_channel(sampling(squared_error, p_truth=1.0), batch)

    torch.testing.assert_close(forced, expected)
    # Without it, later steps start from predictions, and the losses differ.
    assert not torch.allclose(per_channel(one_step, batch), forced)
