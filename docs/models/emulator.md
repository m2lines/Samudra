<!--
SPDX-FileCopyrightText: 2026 Samudra Authors

SPDX-License-Identifier: CC-BY-4.0
-->

# Emulator

A model has two parts. The *network* is the architecture: given the input
history and forcing, it returns the next state. The *emulator* wraps a network
and turns one forward pass into a forecast. It zeroes land in the network's
output, turns it into states through its *target*, and feeds predictions back
in as input history.

A network is any `torch.nn.Module` whose `forward(prognostic, forcing, ctx)`
returns `(batch, output_steps * prognostic_channels, lat, lon)`. Keyword inputs
to `Emulator.step`, such as a noise vector, pass through to the network.

The target says what the network predicts. `States`, the default, has it
predict the next states. `Increments` has it predict increments on the newest
input, which is what `model.target: increments` builds. A new parameterization of the
prediction is a new subclass of `Target`. Samudra, samudra-multi and
SamudraMini are networks; their configs build them wrapped in an `Emulator`.

A model config builds its network with `build_network(spec)`. The
`NetworkSpec` it receives says what the network is built for: the channels of
the history, the forcing and the output, the numbers of input and output
steps, and the shape and type of the grid. `NetworkSpec.for_data(data)` makes the one for a
`sam.OceanData`. Plugins read its fields by name, so it can gain fields
without breaking them; [Extending Samudra](../config.md#extending-samudra)
lists them and registers a model that uses it.

## Rollouts

A rollout begins from `start(history, ctx)`, which returns a `RolloutState`:
the input history, plus any *memory* the emulator carries from step to step.
An emulator whose first state needs more than the history (a learned
initializer reading observations, say) names that data in `start_inputs` and
overrides `start(history, ctx, **inputs)`; training passes it from the batch's
`start_inputs`, once per window. If those inputs replace the history (an
initializer that infers the first states from observations), an objective over
the task's own batches, which hold no states, passes `history=None`;
`Rollout` always passes the batch's history. `OceanData` holds only states and forcing, so
it refuses such an emulator; a task's own data supplies the inputs.
Each `step(state, forcing, ctx)` returns the prediction and the next state:

```python
state = emulator.start(history, ctx)
for forcing in forcings:
    prediction, state = emulator.step(state, forcing, ctx)
```

`step` is the same for every emulator: it calls `predict`, zeroes land,
decodes through the target and advances the history. To change how an
emulator predicts, subclass `Emulator` and override `predict`, which returns
the output in the target's coordinates and the new memory. An emulator that
thinks in states, such as a baseline, encodes them through the target, so it
works with `States` and `Increments` alike. A sampler, an ensemble or a
baseline keeps the memory as it is:

```python
class Persistence(Emulator):
    def predict(self, state, forcing, ctx, **inputs):
        # Repeat the history's newest state for each output step.
        newest = self.newest(state.history)
        states = newest.repeat(1, self.output_steps, 1, 1)
        return self.target.encode(state.history, states), state.memory
```

A recurrent network (an LSTM, a state-space model) also overrides `start` to
build its first memory. Memory is a tensor, or a tuple, list or dict of
tensors, so a rollout can detach and move it without knowing what it holds.

A stochastic network draws its noise from torch's random state, as dropout
does. The library runs its own rollouts (validation, `samudra eval`) with
that state seeded from the run's seed and restored afterwards, so each
validation draws the same sequence of noise and doesn't change what
training draws. Which draw a window gets also depends on the order
validation visits windows in, which a single-process run shuffles. Seed it yourself (`torch.manual_seed`) before a `forecast`
you want to repeat. An ensemble is the objective's business, not the
emulator's: it rolls out `batch.repeat_interleave(M)`, each window's M
copies together on the batch axis (see the
[rollout recipe](../concepts/rollout-recipe.md)).

Training rollouts belong to an *objective*, not to the emulator: `Rollout`
(`samudra.objective`) steps the emulator over a batch and sums the per-step
losses, comparing them in `Emulator.loss_coordinates`, the target's coordinates, so
that an `Increments` target trains on increments. A training loop that changes
what the next step takes uses `advance_history` and `dataclasses.replace`; see
[the rollout recipe](../concepts/rollout-recipe.md).

::: samudra.emulator

::: samudra.models.network_spec

::: samudra.objective

::: samudra.targets
