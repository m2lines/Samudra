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

- An **emulator** (`sam.Emulator`) wraps a neural network. One call of its `step` is a *model call*: from the
  newest `input_steps` states and the forcing, it predicts the next `output_steps` states. Both counts come from the
  data's settings, and the emulator keeps them as `emulator.input_steps` and `emulator.output_steps`; Samudra 2 takes
  two states and predicts one, and `output_steps` is never more than `input_steps`.
- Every tensor in a rollout is *normalized*: each variable is shifted by its mean and divided by its standard
  deviation, from statistics stored with the data.
- A **history** is the newest `input_steps` states of the prognostic variables (the ones the model predicts), stacked
  by time into channels, oldest first: `(batch, input_steps * channels, lat, lon)`. With two input steps of five
  variables, a history has ten channels, the older state's five and then the newer state's. A tensor laid out this
  way, one block of channels per time, is *time-major*.
- A **rollout state** (`sam.RolloutState`) is what carries from one model call to the next: the history, and any
  *memory* the emulator keeps (an LSTM's hidden state, say; `None` for most emulators).
- A **batch** (`sam.ModelBatch`) holds a window of consecutive model calls for several samples, stacked on a leading
  batch axis. `batch[k]` is a `sam.RolloutStep`, the data for call `k`:
    - `prognostic`, the true history before the call;
    - `forcing`, the forcing at each input time, such as wind stress and surface heat flux;
    - `label`, the true states the call should predict, `(batch, output_steps * channels, lat, lon)`;
    - `inputs`, any other data the emulator declared it needs at each call (the date, say).

    `batch.steps` lists them in time order, and `batch.ctx` (a `sam.StepContext`) holds what is the same at every call:
    `ctx.geometry`, the cells of the grid the emulator predicts on (their coordinates, areas and wet masks, and
    area-weighted reductions over them); `ctx.variables`, what each channel of a prediction, history or forcing tensor
    is; and `ctx.label_mask`, each prediction channel's wet mask.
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
        state = emulator.start(  # where it starts
            batch[0].prognostic, batch.ctx, **batch.start_inputs
        )
        loss_per_channel = torch.zeros(())
        for index, step in enumerate(batch.steps):
            if index > 0 and self.detach_every > 0 and index % self.detach_every == 0:
                state = state.detach()  # where gradients flow
            prediction, next_state = emulator.step(  # what drives each step
                state, step.forcing, batch.ctx, **step.inputs
            )
            loss_per_channel = loss_per_channel + self.loss_fn(  # compared with what
                *emulator.loss_coordinates(state, prediction, step.label, batch.ctx)
            )
            state = next_state  # what the next step takes
        return sam.TrainBatchOutput(  # combined
            loss_per_channel.mean(), loss_per_channel=loss_per_channel
        )
```

A subclass keeps the rest of `Rollout`: `window`, which asks the data for as many steps as the curriculum's rollout
length; `after_batch(emulator, batch, output, progress)`, which refreshes the weights of a *dynamic loss* (one that
weights each channel by its recent error, as Samudra 2 trains with); and the checkpointing of the loss's state.
`self.loss_fn` and `self.detach_every` are the objective's settings.

`start` takes `**batch.start_inputs`: the data an emulator's first state needs beyond the history, such as a
learned initializer's observations (`Emulator.start_inputs`). It is empty unless the emulator declares some, so keep
it in a copy of the recipe; a copy without it would never hand such an initializer its inputs.

### Each line answers one question

| Line | Question | `Rollout`'s answer | Other answers |
| --- | --- | --- | --- |
| `emulator.start(...)` | Where does it start? | the data's history before the first step | a stored state (replay); the data plus noise; a learned initializer reading `start_inputs` |
| `emulator.step(state, step.forcing, ...)` | What drives each step? | the step's forcing and inputs, from the data | altered forcing; another model's output |
| `state = next_state` | What does the next step take as input? | its own prediction | the truth (teacher forcing); a random mix of the two (scheduled sampling) |
| `self.loss_fn(...)` | What is each step compared against? | the step's label, in the target's coordinates | a modified label; a label at some steps only; nothing |
| `loss_per_channel + ...`, `.mean()` | How do the comparisons combine? | per-channel losses summed over steps; the loss is their mean over channels | per-step weights; extra terms over the whole rollout |
| `state.detach()` | Where do gradients flow? | through the whole rollout, cut every `detach_every` steps (never, at 0) | truncated backpropagation on another schedule |

## The parts

Each name below is public, and its docstring states its contract.

- `emulator.start(history, ctx, **start_inputs) -> RolloutState` makes the first state from a history. An emulator with
  memory builds its first memory here, and one that declares `start_inputs` reads them too (a learned initializer's
  observations, say). `history` may be `None` when those inputs replace it, as in an objective over a task's own
  batches that hold no states.
- `emulator.step(state, forcing, ctx, **inputs) -> (prediction, next_state)` makes one model call. `prediction` is
  normalized, `(batch, output_steps * channels, lat, lon)`, and land in it is whatever the target decodes from zero
  (zero for `States`). `next_state` holds the history advanced with the prediction, and the emulator's new memory.
  Neither is detached.
- `emulator.loss_coordinates(state, prediction, label, ctx) -> (prediction, label, ctx)` returns the loss's
  arguments: the prediction and its label in the target's coordinates, and the context. `state` is the one the
  prediction was made from, the state passed to `step`.
- `emulator.advance_history(history, states)` drops the oldest `output_steps` states from a history and appends
  `states`, one model call's worth, keeping the history's shape. `step` does this with its prediction; passing a
  step's `label` feeds the next step the truth instead.
- `emulator.newest(states)` is the newest state in any time-major run of states, `(batch, channels, lat, lon)`: a
  history, a label or a prediction. It raises unless the tensor holds a whole number of states.
- `state.detach()` cuts a state from the autograd graph, keeping its other fields. To swap a field, use Python's
  `dataclasses.replace(state, history=...)`, which keeps the rest and which mypy checks. `emulator.step` raises on a
  history that isn't `input_steps` states, before the network runs, so a replacement of the wrong shape fails loudly.
- `batch.repeat_interleave(M)` repeats each window M times on the batch axis, its copies together, for an ensemble:
  roll the repeated batch out as usual, and fold a prediction back into `(windows, M, ...)` with
  `prediction.unflatten(0, (-1, M))` for a loss that compares members, such as CRPS. The emulator sees an ordinary
  batch, so an ensemble needs nothing from it.
- `ctx.geometry.mean(x, levels=ctx.variables.prediction.levels)` is each channel's mean weighted by cell area, over
  the cells wet at its depth, `(batch, channels)`; `integral(x, over="area" | "volume", levels=...)` and
  `volume(levels)` are its sums. `ctx.variables.prediction.index("thetao", depth_level=0, step=-1)` is a channel's index in the newest output
  step (`step` may be left out when a view holds one step); ask the view of the tensor you index (`prediction`,
  `history` or `forcing`).
- `self.loss_fn(prediction, label, ctx)` returns one loss per channel, `output_steps * channels` values, time-major.
  Losses mask land themselves, through `ctx`.
- `sam.TrainBatchOutput(loss, *, loss_per_channel=None, metrics={})` is what `loss` returns. `loss` is the scalar the
  trainer backpropagates; `loss_per_channel`, for an objective that sets `reports_loss_per_channel = True` as `Rollout`
  does, is logged per variable and feeds a dynamic loss's weights; `metrics` holds named
  scalars to log, one for each name in the objective's `metric_names`.

## A variant: scheduled sampling

Scheduled sampling feeds the next step the truth instead of the model's prediction on some of the steps. A model that
always sees its own predictions learns from inputs that drift; one that always sees the truth never learns to recover
from its own errors. The variant is the recipe with three lines added:

```python
import dataclasses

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
        state = emulator.start(batch[0].prognostic, batch.ctx, **batch.start_inputs)
        loss_per_channel = torch.zeros(())
        for index, step in enumerate(batch.steps):
            if index > 0 and self.detach_every > 0 and index % self.detach_every == 0:
                state = state.detach()
            prediction, next_state = emulator.step(
                state, step.forcing, batch.ctx, **step.inputs
            )
            loss_per_channel = loss_per_channel + self.loss_fn(
                *emulator.loss_coordinates(state, prediction, step.label, batch.ctx)
            )
            if torch.rand(()) < self.p_truth:  # added
                history = emulator.advance_history(state.history, step.label)  # added
                next_state = dataclasses.replace(next_state, history=history)  # added
            state = next_state
        return sam.TrainBatchOutput(
            loss_per_channel.mean(), loss_per_channel=loss_per_channel
        )
```

On a step that draws the truth, the newest `output_steps` states in the next history are the label's; the older ones
are whatever the earlier steps fed in, and an emulator's memory is still the one its prediction made. With `p_truth=1.0`, every step
starts from the data's own history (teacher forcing), and the rollout's loss is the sum of each step's one-step loss.
With `p_truth=0.0` it is `Rollout`.

To pick it in a YAML config, register a config for it, as any objective (see [Extending Samudra](../config.md#extending-samudra)):

```python
from samudra.config import RolloutObjectiveConfig


@sam.register_objective("scheduled_sampling")
class ScheduledSamplingConfig(RolloutObjectiveConfig):
    p_truth: float = 0.5

    def build(self, loss, data, spec):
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

Each is a small edit to a copy of the recipe.

- **The loss on the last step only.** Compare only when `index == len(batch) - 1`.
- **Discounted steps.** Multiply each step's loss by `self.discount ** index`.
- **Error persistence.** Compare each step with its label shifted by the error the rollout carries so far: the
  rollout's newest state minus the data's.

    ```python
    error = emulator.newest(state.history) - emulator.newest(step.prognostic)
    label = step.label + error.repeat(1, emulator.output_steps, 1, 1)
    ```

- **Noise on the initial state.** Start from `batch[0].prognostic + self.sigma * torch.randn_like(batch[0].prognostic)`.
- **Starting from a stored state.** Start from a `RolloutState` the objective kept from an earlier rollout, in place of
  `emulator.start(...)` (replay). The stored state stays the objective's: a `ModelBatch` never carries one, and the
  library won't add one to it. So a copy of the recipe can't meet a stored state it doesn't check for, and silently
  start from the history instead. Shared replay buffers, when they come, will hand states to the objective, not to
  the batch.
- **A term over the whole rollout.** Compute it in the loop, as a 0-d tensor `term`, and return
  `sam.TrainBatchOutput(loss_per_channel.mean() + self.term_weight * term, loss_per_channel=loss_per_channel, metrics={"term":
  term.detach()})`. Declare its name with `metric_names = ("term",)` on the class, so that it is logged.

If you find yourself making the same edit to the recipe as another experiment did, that is worth an issue: a
repeated edit is the evidence for a helper or a hook in the library.
