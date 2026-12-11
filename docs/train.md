<!--
SPDX-FileCopyrightText: 2026 Samudra Authors

SPDX-License-Identifier: CC-BY-4.0
-->

# Train

## Rollout curriculum

Training backpropagates through a rollout of `steps` model calls. One number trains at a fixed length:

```yaml
steps: 4
```

A list of stages trains in a curriculum, for example short rollouts first and longer ones later, as GraphCast and
Keisler (2022) do. Each stage starts at its `from_epoch` (1-based; the first stage starts at epoch 1, so it can omit
it) and lasts until the next stage starts. Resuming at any epoch enters the same stage as an unbroken run.

Memory grows with rollout length times batch size. A stage may set its own `batch_size` and
`gradient_accumulation_steps` to keep the effective batch constant as rollouts lengthen; a stage that doesn't uses the
top-level values:

```yaml
batch_size: 4
gradient_accumulation_steps: 1
steps:
  - {length: 1}
  - {length: 2,  from_epoch: 30}
  - {length: 4,  from_epoch: 45}
  - {length: 8,  from_epoch: 55}
  - {length: 16, from_epoch: 62, batch_size: 2, gradient_accumulation_steps: 2}
  - {length: 32, from_epoch: 67, batch_size: 1, gradient_accumulation_steps: 4}
```

On the command line, pass a length (`--steps=64`) or the stages as JSON
(`--steps='[{"length": 1}, {"length": 4, "from_epoch": 20}]'`).

Validation runs one step per sample and keeps `batch_size` in every stage.

A constant effective batch keeps the batch each gradient averages over, but not anything computed per micro-batch:

* Models with `norm: batch` (BatchNorm, and SyncBatchNorm under DDP) normalize with each micro-batch's statistics and
  update their running statistics from it. A micro-batch of 1 per rank gives noisy statistics, so prefer `norm: layer`
  or keep the micro-batch large in such a model.
* The `dynamic` loss updates its weights once per micro-batch, so a smaller micro-batch makes it adapt faster and with
  more noise.

A stage whose `from_epoch` is after `epochs` never runs; loading such a config warns.

Older configs wrote the curriculum as parallel lists, `steps: [1, 4]` with `step_transition: [20]`. They still load,
with a deprecation warning, and mean the same as `steps: [{length: 1}, {length: 4, from_epoch: 20}]`.

::: samudra.train
