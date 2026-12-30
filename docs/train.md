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
with a `FutureWarning`, and mean the same as `steps: [{length: 1}, {length: 4, from_epoch: 20}]`.

## Precision

`model.precision: bf16` runs the network in bfloat16 mixed precision, under `torch.autocast`. The emulator applies it
around every step, so training, validation, `forecast` and `samudra eval` all run the network as it was trained. A
module can opt out locally: Samudra's output convolution always runs in float32. Code that calls the network itself,
outside the emulator's steps, enters `emulator.autocast()` to match. The default is `fp32`, except for `samudra_multi`
and `samudra_mini`, whose flash attention needs `bf16`. Autocast takes its device from the model's weights, so a `bf16`
model also runs in bfloat16 on Apple's MPS, where the networks' own autocast used to leave it in float32. Older configs set `use_bfloat16: true`; it still loads, with a
`FutureWarning`, as `precision: bf16`.

## Schedules, validation and several GPUs

A learning-rate schedule steps once per epoch, or with `interval: step` once per optimizer update; its lengths count
in the same unit. A per-update schedule spans the updates the run will make, which the trainer counts from the
curriculum's batch sizes and gradient accumulation. Every built-in schedule works with several parameter groups, each
from its own learning rate:

```yaml
scheduler: {type: cosine_with_warmup, interval: step, warmup_steps: 500}
```

One-step validation runs every epoch by default. `validation_every: {epochs: N}` runs it every N epochs (1, 1 + N,
...), and `validation_every: {updates: N}` every N optimizer updates, mid-epoch, for runs whose epochs are long. Its
metrics are then logged with the batch it follows, and the best checkpoint is chosen there. That checkpoint is marked
as saved mid-epoch: evaluate or fine-tune from it, but resume training from the latest checkpoint. Updates after the
last multiple of N, including at the end of the run, go unvalidated. The validation's time is logged with that
batch as `validation_seconds`, and, since it runs inside the epoch, it is also part of `epoch_total_seconds`. Rollout validation keeps
its own `rollout_validation.frequency`. An architecture search reads validation every epoch, so it requires the
default.

On several GPUs, `ddp: {find_unused_parameters: true}` lets some parameters get no gradient on a step, as with
drop-path or idle experts. It costs a pass over the autograd graph each step, so it is off by default.

## Gradient clipping and skipped updates

Before each update, the trainer scales the gradients down so that their norm, over all parameters together, is at most
`grad_clip` (1.0 by default). An objective can also clip the gradients its own way, such as each parameter group to its
own norm, and skip an update, after a loss spike say; see
[Updates](concepts/architecture.md#updates-and-how-an-objective-can-gate-them). Such an objective usually runs with
`grad_clip: null`, which turns the global clip off. Applying gradients that aren't finite stops training either way; an
objective can skip such an update instead.

::: samudra.train
