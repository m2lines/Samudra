<!--
SPDX-FileCopyrightText: 2026 Samudra Authors

SPDX-License-Identifier: CC-BY-4.0
-->

# Architecture

## Overview

Samudra is organized around a few core components that work together to train and evaluate neural ocean emulators.

```
                        Training Pipeline
 ┌─────────────────────────────────────────────────────────┐
 │                                                         │
 │  ┌──────────┐    ┌─────────┐    ┌──────────────────┐    │
 │  │ Data     │───▶│ Trainer │───▶│ Model            │    │
 │  │ (Zarr)   │    │         │    │ (Samudra[-multi])│    │
 │  └──────────┘    │         │◀───│                  │    │
 │                  │         │    └──────────────────┘    │
 │                  │         │                            │
 │                  │         │───▶ Loss ───▶ Optimizer    │
 │                  └─────────┘                            │
 │                       │                                 │
 │                       ▼                                 │
 │                  Aggregator ───▶ W&B / Metrics          │
 └─────────────────────────────────────────────────────────┘
```

The emulator autoregressively predicts future ocean states. During training, short rollouts (K=4 steps) are used. During inference, the model runs freely for hundreds of steps without ground-truth feedback.

## Core Components

```
 ┌───────────────────────────────────────────────────────────┐
 │                     Configuration                         │
 │               (YAML + Pydantic validation)                │
 └──────────┬──────────────┬──────────────┬──────────────────┘
            │              │              │
            ▼              ▼              ▼
 ┌──────────────┐  ┌──────────────┐  ┌──────────────┐
 │   Datasets   │  │    Models    │  │   Training   │
 │  Training    │  │   Emulator   │  │   Trainer    │
 │  Windows     │  │   Samudra    │  │   stepper    │
 │  Inference   │  │  [-multi]    │  │   Scheduler  │
 └──────┬───────┘  └──────┬───────┘  └──────┬───────┘
        │                 │                 │
        └────────┬────────┘                 │
                 ▼                          ▼
          ┌─────────────┐          ┌──────────────┐
          │   Stepper   │◀────────▶│  Aggregator  │
          │ validate    │          │  Metrics     │
          │ rollout     │          │  Plotting    │
          │ inference   │          └──────────────┘
          └─────────────┘
```

### Models

Each model is a *network* (the architecture, one forward pass) wrapped in an
`Emulator` (`samudra.emulator`), which adds:

- Residual prediction (predict the change, not the absolute state)
- Ocean masking (land vs. ocean)
- Input history: feeding each prediction back in as the next input

`emulator.forecast(data, steps, start=...)` runs a free-running forecast through
the data's validation split and returns an `xr.Dataset` in physical units, laid
out like the source (depth-stacked variables, land as NaN, the source's
coordinates), so it lines up with the truth.

**Samudra** (`samudra.models.samudra`) uses a ConvNeXt U-Net backbone for ocean emulation at 1° resolution.

**Samudra 2** uses the same `Samudra` class with a wider U-Net (`[280,380,480,520]` vs `[200,250,300,400]`), reduced ConvNeXt expansion factor (2 vs 4), zonally-periodic upsampling, and a dynamic variance-weighted loss. Scales to 1°, 1/2°, and 1/4° resolution.

**samudra-multi** (`samudra.models.samudra_multi`) uses an encoder → processor → decoder architecture, supporting multi-scale training on different resolutions simultaneously.

**SamudraMini** (`samudra.models.samudra_mini`) is a single PerceiverIO model with one token per grid cell, for lightweight experiments.

### Objective

An *objective* (`samudra.objective`) turns an emulator and a batch into the
loss training minimizes. `Rollout` rolls the emulator out over the batch's
steps, sums the per-step losses, and cuts the gradient every `detach_every`
steps. It also refreshes the dynamic loss's channel weights after each batch.

An objective can report named scalar metrics, such as each term of its loss.
It declares their names in `metric_names` and returns a 0-d tensor for each in
`TrainBatchOutput.metrics` on every batch. To report them in validation too,
it implements the `Validates` protocol: a `validate(emulator, batch)` that
returns the same names, which one-step validation calls on each batch. The
trainer checks the declaration once, when it is built, so a bad one fails
before any data loads. They are logged as
`train/batch/<name>`, `train/mean/<name>` and `val/<name>`. Checkpoints are
chosen once an epoch, so the `validation_score` that selects them can be
`train/mean/<name>` or `val/<name>`, not a per-batch metric.

The trainer's `Curriculum` (`samudra.curriculum`) sets the rollout length,
batch size and gradient accumulation for each epoch. The objective's
`window(stage)` says how many steps of forcing and labels each training
sample holds in that stage, and the trainer rebuilds its data loaders when
the stage changes.

#### Updates, and how an objective can gate them

An *update* is one step of the optimizer. The trainer runs the objective's
`loss` forward and backward on the stage's `gradient_accumulation_steps`
micro-batches, summing their gradients; with several GPUs, the last backward
also averages the gradients across them. Then it applies the update:

1. If the objective implements the `GatesUpdates` protocol, the trainer calls
   its `before_update(emulator, optimizer)`. It may change the gradients in
   place (clip each parameter group to its own norm, say) and returns whether
   to apply the update.
2. The trainer clips all the gradients together to the norm `grad_clip`. With
   `grad_clip` set to `None` it doesn't clip. Either way, gradients that aren't
   finite stop training.
3. The optimizer steps, and the trainer updates the exponential moving average
   (EMA) of the weights and counts the update.

A learning-rate schedule whose `interval` is `step` then steps.

When `before_update` returns `False`, the trainer drops the gradients and
skips steps 2 and 3: the weights, the optimizer's state, the EMA and the count
of updates stay as they were. The schedule still steps, so the learning rate
follows the data seen, as a schedule that steps per epoch does. Because the
gate comes before step 2, it can skip gradients that aren't finite rather than
stop training. The batch's progress records the skip (`update == "skipped"`),
so validation every N updates counts only applied ones, and the cumulative
`progress/updates_skipped` counts the rest.

The objective's `after_batch` runs after every micro-batch, whether or not
its update is applied: after `before_update` for the update's last
micro-batch, and before it for the others. State that `after_batch` updates,
such as the dynamic loss's channel weights, therefore sees a skipped spike
unless the objective guards it.

Each GPU runs its own copy of the loop, so every copy must decide alike or
their weights drift apart. The gradients are averaged already, but the loss an
objective sees is its own GPU's: reduce it across GPUs before deciding. With
more than one GPU, the trainer compares the decisions with one all-reduce of a
single integer per update, and raises on every GPU if they differ or if one
isn't a `bool`. It does so only for an objective that gates; other objectives'
loops have no extra communication.

A rule that keeps running statistics, such as the average loss a spike is
measured against, keeps them in the objective's `state_dict` and
`load_state_dict`, which checkpoints save and restore, so a resumed run picks
up where it stopped. This objective clips each parameter group to its own
norm, and skips an update whose loss isn't finite or is more than five times
its running mean. It refreshes a dynamic loss's channel weights only after an
applied update, from its last micro-batch:

```python
import torch

import samudra as sam
from samudra.utils.distributed import all_reduce_mean


class SkipSpikes(sam.objective.Rollout):
    def __init__(self, loss_fn, factor=5.0, **kwargs):
        super().__init__(loss_fn, **kwargs)
        self.factor = factor
        self.mean = torch.tensor(float("nan"))  # before the first update
        self.losses = []
        self.applied = None  # the update's decision, until after_batch reads it

    def loss(self, emulator, batch):
        output = super().loss(emulator, batch)
        self.losses.append(output.loss.detach())  # this micro-batch's loss
        return output

    def before_update(self, emulator, optimizer):
        # The mean over this update's micro-batches and every GPU.
        loss = all_reduce_mean(torch.stack(self.losses).mean()).cpu()
        self.losses.clear()
        finite = bool(torch.isfinite(loss))
        spike = bool(loss > self.factor * self.mean)  # False before a mean
        self.applied = finite and not spike
        if self.applied:
            self.mean = loss if self.mean.isnan() else 0.9 * self.mean + 0.1 * loss
            for group in optimizer.param_groups:
                torch.nn.utils.clip_grad_norm_(
                    group["params"], 1.0, error_if_nonfinite=True
                )
        return self.applied

    def after_batch(self, emulator, batch, output):
        # Only the update's last micro-batch comes after before_update.
        if self.applied:
            super().after_batch(emulator, batch, output)
        self.applied = None

    def state_dict(self):
        return {"loss": super().state_dict(), "mean": self.mean}

    def load_state_dict(self, state):
        super().load_state_dict(state["loss"])
        self.mean = state["mean"]
```

Train it with `grad_clip=None` (`grad_clip: null` in YAML), so the global
clip doesn't also scale the gradients it clipped. A rule for real runs would
also bound how many updates in a row it skips, since a loss that stays high
never lowers the mean it is compared with. It records each loss in `loss`,
because `after_batch` comes too late for the update's last micro-batch.

### Stepper

`samudra.stepper` holds the evaluation-side loops:

- `validate_batch` — one-step validation without gradient updates
- `validate_rollout`, `run_rollout` — long autoregressive rollouts

### Data Pipeline

A data source config (`samudra.config`) opens a Zarr store and its normalization statistics, puts them in canonical channel form (`thetao_0` … `thetao_18`, `zos`, and so on), and returns a `CanonicalSource` (`samudra.utils.data`) for each time split. From there:

- `TrainingWindows` (`samudra.datasets`) indexes the rollout windows a training sample needs. A loading backend (`cpu`, `gpu`, or `rust` for the Rust loader) turns them into `ModelBatch` objects, normalized and masked by `BatchPreprocessor`.
- `OceanData` (`samudra.data`) is the data the trainer sees in a configured run: the sources, their layout, and the training and validation loaders for an objective's window.
- `InferenceDataset` serves long evaluation rollouts. It supports a single resolution.
- Published data covers 2°, 1°, 1/2°, and 1/4° (see [Data](../data.md)).

#### Batches

A *batch* is what the trainer hands the objective for one training step: a few training samples, stacked along a
leading batch axis. Each sample is a window of consecutive time steps, as many as the objective's window asks for.

The stock emulators train on `ModelBatch`es (`samudra.datasets`). A `ModelBatch` holds one `RolloutStep` per model
call in the window, so `batch[0]` is the first step and `len(batch)` is the window's length. Each step carries the
prognostic input history, the forcing, the label (the true state the model should predict) and any other inputs the
emulator declared. The batch's `ctx` holds what is the same at every step: the grid and its land masks.

Batches come from the data, one curriculum stage at a time. When a stage begins, the trainer asks its data for that
stage's training and validation loaders, passing the objective's window and the stage's batch size. In each epoch it
iterates the training loader, gives each batch to `objective.loss(emulator, batch)`, and steps the optimizer after the
stage's gradient accumulation. Besides passing the batch to the objective and to callbacks, the trainer reads two
things from it:

- `load_stats`: how long the batch took to load, logged as `train/batch/data_load_time`, or `None` if the loader
  doesn't know, and then nothing is logged.
- `counts(world_size)`: how much data the batch holds, summed over every GPU, as a `sam.BatchCounts`: sample windows,
  model examples (one per step of each window), grid cells predicted and target values, and, for a batch on a single
  grid, that grid's size. These become the `progress/*` metrics, which give runs with different batch sizes, GPU
  counts or resolutions a shared x-axis in W&B.

Those two members make a *training batch* (the `samudra.datasets.TrainBatch` protocol), and the trainer is written
against that protocol rather than against `ModelBatch`. It reads the data the same way, through two more protocols:

- A *batch loader* (`samudra.datasets.TrainBatchLoader[B]`) iterates over batches of type `B`, has a length, and can
  be reshuffled each epoch (`set_epoch`) and closed.
- *Trainer data* (`samudra.data.TrainerData[B]`) has a `layout`, the variables and channels the model predicts, and
  builds a stage's training and validation loaders of `B` from an objective's window. `OceanData` is
  `TrainerData[ModelBatch]`.

These are structural types: a class fits by having the right attributes and methods, without subclassing or
importing them.

##### A batch type of your own

A step that a `ModelBatch` can't hold, such as one over two grids, gets a batch type of its own. It needs three
parts: the batch, with `load_stats` and `counts`; trainer data whose loaders yield it; and an objective whose `loss`
takes it. They go to `Trainer` as usual. For example, a batch with a fine grid and a coarse one:

```python
import dataclasses

import torch

import samudra as sam
from samudra.curriculum import TrainStage
from samudra.objective import Window
from samudra.utils.data import LoadStats


@dataclasses.dataclass
class TwoGrids:
    fine: torch.Tensor  # (batch, channel, lat, lon)
    coarse: torch.Tensor
    load_stats: LoadStats | None = None

    def counts(self, world_size: int) -> sam.BatchCounts:
        samples = self.fine.shape[0] * world_size
        cells = samples * (self.fine[0, 0].numel() + self.coarse[0, 0].numel())
        # On two grids, so it gives no single grid size.
        return sam.BatchCounts(
            sample_windows=samples,
            model_examples=samples,
            output_grid_cells=cells,
            target_values=cells * self.fine.shape[1],
        )


class TwoGridObjective:
    def window(self, stage: TrainStage) -> Window:
        return Window(steps=stage.length)

    def loss(self, emulator: sam.Emulator, batch: TwoGrids) -> sam.TrainBatchOutput: ...


trainer = sam.Trainer(emulator, TwoGridObjective(), two_grid_data, curriculum=curriculum)
```

`tests/test_train_batch.py` has the whole example, with its loader and data. A few rules go with it:

- **The type checker checks the pairing.** `Trainer` is generic in the batch type. When the objective's `loss` and the
  loader's `__iter__` are annotated, mypy accepts `Trainer(emulator, objective, data)` only if they agree on it. An
  unannotated method, or a bare `Objective`, reads as `Any` and isn't checked.
- **The layout names the channels.** The trainer logs the objective's `loss_per_channel` by the data's
  `layout.prognostic_var_names`, so it must have one entry for each.
- **Every GPU sees the same number of batches.** Under distributed training each rank's loader must yield as many
  batches as the others, and reshuffle alike in `set_epoch`.
- **Some built-in parts read `ModelBatch`es.** The one-step `Validation` callback scores the trainer's validation
  batches with its own `OceanData`, so it must be given the data the trainer was built with; given other data, `fit`
  stops before it loads any. A run on a batch type of its own validates with a callback of its own. The model summary
  traces the network on a `ModelBatch`; for another batch it lists the parameters.

### Configuration

YAML-based configuration with Pydantic validation (`samudra.config`). Supports `!include` directives and command-line overrides. See [Configuration](../config.md).

### Training Loop

`samudra.train` orchestrates the full training process. `Trainer(emulator, objective, data, *, curriculum, optimizer, schedule, ema, grad_clip, callbacks, ...)` holds the loop and the state that is part of the math, and `trainer.fit(epochs)` trains. `Trainer.from_config(cfg)` builds one from a training config, and `Trainer.from_yaml(path, overrides)` from a YAML file or packaged preset such as `samudra_om4/train.yaml`. Both do the setup a run needs outside the loop (output directories, seeds, the backend, the W&B run, and resuming or fine-tuning from a checkpoint), and `trainer.fit()` then trains for the config's epochs.

- Builds the optimizer and learning rate scheduler from the functions it is given, and steps the schedule after each
  epoch or each optimizer update
- Runs the training loop: for each epoch, computes each batch's loss with the objective, through DDP when distributed
- Trains on `ModelBatch`es, or on a loader's own batch type paired with an objective that reads it (see
  [A batch type of your own](#a-batch-type-of-your-own))
- Applies each update after clipping the gradients to a norm (`grad_clip`), unless the objective skips it (see
  [Updates](#updates-and-how-an-objective-can-gate-them))
- Runs one-step validation as a callback every N epochs (every epoch by default) or every N optimizer updates, and
  saves checkpoints at the end of every epoch
- Supports distributed training via PyTorch DDP and SLURM
- Saves checkpoints (model state, optimizer, epoch) for resumption
- Applies EMA (Exponential Moving Average) to model weights
- Logs metrics and visualizations to Weights & Biases

### Evaluation

`samudra.eval` runs long autoregressive rollouts for model evaluation:

- Loads a trained checkpoint and runs free-running inference (hundreds of steps, no ground-truth feedback)
- Computes metrics against ground-truth data: area-weighted RMSE and bias
- Produces per-variable, per-depth, and spatial metric breakdowns
- Optionally scores the rollout against observation products (`samudra.metrics`)
- Writes predicted fields to Zarr output for downstream analysis and visualization

### Aggregator

The aggregator system (`samudra.aggregator`) is a separate component that collects and organizes metrics during both training and evaluation:

- `ValidateAggregator` — computes map metrics, reduced metrics, and snapshot visualizations during training validation
- `RolloutValidationAggregator` — scores rollout validation during training, including the normalized RMSE used to select checkpoints
- `InferenceEvaluatorAggregator` — collects metrics during long inference rollouts
- `TrainAggregator` — tracks training loss breakdowns by channel, depth, and variable
