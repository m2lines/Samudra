<!--
SPDX-FileCopyrightText: 2026 Samudra Authors

SPDX-License-Identifier: CC-BY-4.0
-->

# The rollout recipe

Samudra trains an emulator on short *rollouts*. Starting from the true ocean state, the emulator predicts the next
state, takes that prediction as its next input, and predicts again, for a few steps. Each prediction is compared with
the true state, and the comparisons add up to the loss. The code that does this is `sam.Rollout.loss`, fifteen lines
long. This page explains it line by line and shows how to change it.

The library doesn't give this loop hooks to plug into. Instead, every part the loop calls is public and documented,
and the loop is short enough to copy into a class of your own and edit. A training rollout can vary in at least six
ways, listed [below](#each-line-answers-one-question); hooks fitted to the variants we know of would cover only some of
them, while a copy of the loop can change any of them.

## Terms

- An **emulator** (`sam.Emulator`) wraps a neural network. One call of its `step` is a *model call*: from the current
  state and the forcing, it predicts the next `output_steps` states (one, for most models).
- A **history** is the newest `input_steps` states of the prognostic variables (the ones the model predicts),
  normalized and stacked by time into channels, oldest first: `(batch, input_steps * channels, lat, lon)`. With two
  input steps of five variables, a history has ten channels, the older state's five and then the newer state's.
- A **rollout state** (`sam.RolloutState`) is what carries from one model call to the next: the history, and any
  *memory* the emulator keeps (an LSTM's hidden state, say; `None` for most emulators).
- A **batch** (`sam.ModelBatch`) holds a window of consecutive model calls for several samples, stacked on a leading
  batch axis. `batch[k]` is a `sam.RolloutStep`, the data for call `k`:
    - `prognostic`, the true history before the call;
    - `forcing`, the forcing at each input time, such as wind stress and surface heat flux;
    - `label`, the true states the call should predict, `(batch, output_steps * channels, lat, lon)`;
    - `inputs`, any other data the emulator declared it needs at each call (the date, say).

    `batch.steps` lists them in time order, and `batch.ctx` (a `sam.StepContext`) holds what is the same at every call:
    the grid and its land masks.
- The **target** says what the network's output means: the next states (`States`), or increments on the newest input
  state (`Increments`). The loss compares predictions and labels in the target's *loss coordinates*, so under an
  `Increments` target it compares increments.
- An **objective** turns an emulator and a batch into the loss that training minimizes. `sam.Rollout` is the
  library's.

## The recipe

This is `sam.Rollout.loss`, copied into a subclass. It runs exactly as the library's does: `tests/test_rollout_recipe.py`
runs this code and checks that it gives the same loss and gradients, bit for bit.

```python
import torch

import samudra as sam


class MyRollout(sam.Rollout):
    def loss(self, emulator, batch):
        state = emulator.start(batch[0].prognostic, batch.ctx)  # where it starts
        loss_per_channel = torch.zeros(())
        for index, step in enumerate(batch.steps):
            if index > 0 and self.detach_every > 0 and index % self.detach_every == 0:
                state = state.detach()  # where gradients flow
            prediction, next_state = emulator.step(  # what drives each step
                state, step.forcing, batch.ctx, **step.inputs
            )
            loss_per_channel = loss_per_channel + self.loss_fn(  # compared with what
                *emulator.loss_coordinates(state.history, prediction, step.label),
                batch.ctx,
            )
            state = next_state  # what the next step takes
        return sam.TrainBatchOutput(loss_per_channel.mean(), loss_per_channel)  # combined
```

A subclass keeps the rest of `Rollout`: `window`, which asks the data for as many steps as the curriculum's rollout
length; `after_batch`, which refreshes a dynamic loss's channel weights; and the checkpointing of the loss's state.
`self.loss_fn` and `self.detach_every` are the objective's settings.

### Each line answers one question

| Line | Question | `Rollout`'s answer | Other answers |
| --- | --- | --- | --- |
| `emulator.start(...)` | Where does it start? | the data's history before the first step | a stored state (replay); the data plus noise; a learned initializer |
| `emulator.step(state, step.forcing, ...)` | What drives each step? | the step's forcing and inputs, from the data | altered forcing; another model's output |
| `state = next_state` | What does the next step take as input? | its own prediction | the truth (teacher forcing); a random mix of the two (scheduled sampling) |
| `self.loss_fn(...)` | What is each step compared against? | the step's label, in the target's coordinates | a modified label; a label at some steps only; nothing |
| `loss_per_channel + ...`, `.mean()` | How do the comparisons combine? | per-channel losses summed over steps; the loss is their mean over channels | per-step weights; extra terms over the whole rollout |
| `state.detach()` | Where do gradients flow? | through the whole rollout, cut every `detach_every` steps (never, at 0) | truncated backpropagation on another schedule |

## The parts

Each name below is public, and its docstring states its contract.

- `emulator.start(history, ctx) -> RolloutState` makes the first state from a history. An emulator with memory builds
  its first memory here.
- `emulator.step(state, forcing, ctx, **inputs) -> (prediction, next_state)` makes one model call. `prediction` is
  normalized, `(batch, output_steps * channels, lat, lon)`, and land in it is whatever the target decodes from zero
  (zero for `States`). `next_state` holds the history advanced with the prediction, and the emulator's new memory.
  Neither is detached.
- `emulator.loss_coordinates(history, prediction, label) -> (prediction, label)` puts a prediction and its label in
  the target's coordinates. `history` is the one the prediction was made from, `state.history` before the step.
- `emulator.advance_history(history, states)` drops the oldest `output_steps` states from a history and appends
  `states`, one model call's worth, keeping the history's shape. `step` does this with its prediction; passing a
  step's `label` feeds the next step the truth instead.
- `emulator.newest(history)` is the newest state in a history, `(batch, channels, lat, lon)`.
- `state.detach()` cuts a state from the autograd graph. `state.replace(history=..., memory=...)` swaps the history,
  the memory or both, and keeps everything else; a new history must have the old one's shape.
- `self.loss_fn(prediction, label, ctx)` returns one loss per channel, `output_steps * channels` values, time-major.
  Losses mask land themselves, through `ctx`.
- `sam.TrainBatchOutput(loss, loss_per_channel, metrics)` is what `loss` returns. `loss` is the scalar the trainer
  backpropagates; `loss_per_channel` is logged per variable and feeds a dynamic loss's weights; `metrics` holds named
  scalars to log, one for each name in the objective's `metric_names`.

## A variant: scheduled sampling

Scheduled sampling feeds the next step the truth instead of the model's prediction on some of the steps. A model that
always sees its own predictions learns from inputs that drift; one that always sees the truth never learns to recover
from its own errors. The variant is the recipe with three lines added:

```python
import torch

import samudra as sam


class ScheduledSampling(sam.Rollout):
    """Feed the next step the truth, rather than the prediction, on a fraction
    ``p_truth`` of the steps.
    """

    def __init__(self, loss_fn, *, p_truth, **kwargs):
        super().__init__(loss_fn, **kwargs)
        self.p_truth = p_truth

    def loss(self, emulator, batch):
        state = emulator.start(batch[0].prognostic, batch.ctx)
        loss_per_channel = torch.zeros(())
        for index, step in enumerate(batch.steps):
            if index > 0 and self.detach_every > 0 and index % self.detach_every == 0:
                state = state.detach()
            prediction, next_state = emulator.step(
                state, step.forcing, batch.ctx, **step.inputs
            )
            loss_per_channel = loss_per_channel + self.loss_fn(
                *emulator.loss_coordinates(state.history, prediction, step.label),
                batch.ctx,
            )
            if torch.rand(()) < self.p_truth:  # added
                history = emulator.advance_history(state.history, step.label)  # added
                next_state = next_state.replace(history=history)  # added
            state = next_state
        return sam.TrainBatchOutput(loss_per_channel.mean(), loss_per_channel)
```

On a step that draws the truth, the newest state in the next history is the label; the older states are whatever the
earlier steps fed in, and an emulator's memory is still the one its prediction made. With `p_truth=1.0`, every step
starts from the data's own history (teacher forcing), and the rollout's loss is the sum of each step's one-step loss.
With `p_truth=0.0` it is `Rollout`.

To pick it in a YAML config, register a config for it, as any objective (see [Extending Samudra](../config.md#extending-samudra)):

```python
from samudra.config import RolloutObjectiveConfig


@sam.register_objective("scheduled_sampling")
class ScheduledSamplingConfig(RolloutObjectiveConfig):
    p_truth: float = 0.5

    def build(self, loss, data):
        return ScheduledSampling(
            loss,
            p_truth=self.p_truth,
            detach_every=self.detach_every,
            delayed_loss_estimate=self.delayed_loss_estimate,
        )
```

```yaml
objective:
  type: scheduled_sampling
  p_truth: 0.25
```

## Other variants

Each is a line or two in a copy of the recipe.

- **The loss on the last step only.** Compare only when `index == len(batch) - 1`.
- **Discounted steps.** Multiply each step's loss by `self.discount ** index`.
- **Error persistence.** Compare each step with its label shifted by the error the rollout carries so far: the
  rollout's newest state minus the data's.

    ```python
    error = emulator.newest(state.history) - emulator.newest(step.prognostic)
    label = step.label + error.repeat(1, step.label.shape[1] // error.shape[1], 1, 1)
    ```

- **Noise on the initial state.** Start from `batch[0].prognostic + self.sigma * torch.randn_like(batch[0].prognostic)`.
- **Starting from a stored state.** Start from a history the objective kept from an earlier rollout, in place of
  `batch[0].prognostic` (replay).
- **A term over the whole rollout.** Add it to the loss, declare its name in `metric_names`, and return it in
  `metrics` so that it is logged:

    ```python
    class Penalized(sam.Rollout):
        metric_names = ("penalty",)
        ...
        return sam.TrainBatchOutput(
            loss_per_channel.mean() + self.weight * penalty,
            loss_per_channel,
            metrics={"penalty": penalty.detach()},
        )
    ```

If you find yourself making the same edit to the recipe as another experiment did, that is worth an issue: a
repeated edit is the evidence for a helper or a hook in the library.
