<!--
SPDX-FileCopyrightText: 2026 Samudra Authors

SPDX-License-Identifier: CC-BY-4.0
-->

# Train

## Replay-buffer training

Ordinary training starts every rollout from a true ocean state, so the model only ever sees its own errors
`steps` model steps deep. Replay-buffer training starts rollouts from states the model predicted on earlier batches
instead, which exposes it to older errors without backpropagating through a longer rollout. It is off by default.
Turn it on by adding a `replay` block to the train config:

```yaml
steps: [4]                      # model steps per batch, as in ordinary training
replay:
  buffer_size: 32               # entries per rank; at least batch_size
  max_lead_steps: [3, 5, 7]     # curriculum of lead caps, in model steps
  max_lead_transition: [8, 16]  # epochs at which the cap advances
  refresh_every_n_batches: 16   # period of the random restarts from truth
  batches_per_epoch: null       # null: as many batches as ordinary training
```

or enable it with these defaults from the command line: `samudra train samudra_om4/train.yaml --replay '{}'`.

Each rank keeps `buffer_size` *entries*. An entry is a position in the training period and, once the model has
advanced it, the model's predicted prognostic state at that time. The entry's *lead* is the number of model steps
between the true state it started from and its current time. One model step is one call of the model, which advances
the state by `output_steps` time steps of the data.

Each batch draws `batch_size` entries and runs the usual `steps`-step rollout from each entry's current time. The
labels and boundary forcing are the true values for that time; only the initial state comes from the buffer. The loss
is the same sum over steps as in ordinary training, and gradients flow through all steps unless
`model.gradient_detach_interval` cuts them. The first prediction is then stored back, detached, as the entry's new
state, with its lead one higher.

An entry restarts from a random true state when its lead would reach the cap, so initial states are at most `cap - 1`
model steps old. The cap follows the `max_lead_steps` curriculum: it starts at the first value and advances at each
epoch in `max_lead_transition`. In addition, every `refresh_every_n_batches` batches, up to `batch_size` entries that
were not in the batch restart from truth.

Replay training reads data through the same loaders as ordinary training. Because an entry's position never depends
on what the model predicts, each epoch's batches are planned before it starts, and the plan serves as the loader's
batch sampler. An entry at lead 0 stores nothing: its state is the true input the loader reads anyway.

Constraints, checked when the config is loaded: `steps` and `data_stride` each hold a single value (no step
curriculum), there is one data source, and `buffer_size >= batch_size`. Epochs in `max_lead_transition` start at 2,
since epochs count from 1.

After each epoch, every rank writes its buffer to `replay_buffer_rank<rank>.pt` next to the checkpoints, replacing the
previous copy. Resuming from a checkpoint restores the buffer saved after the same epoch. If that file is missing or
comes from a different epoch, the run logs a warning and every entry starts again from truth. A buffer saved for other
training windows (different times, stride, history length or prognostic variables) is rejected with an error, because
its states would be paired with forcing and labels from other times.

`train/batch/replay_mean_lead` logs the mean lead of each batch's initial states.

## API Reference

::: samudra.train

::: samudra.replay
