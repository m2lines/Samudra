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
steps.

Every objective has two methods: `window(stage)`, described below, and
`loss(emulator, batch)`, which returns a `TrainBatchOutput` holding the loss.
That is all most objectives need. Two kinds of addition are declared, and
the trainer checks them once, when it is built:

- **Named metrics.** An objective can report named scalar metrics, such as
  each term of its loss. It declares their names in `metric_names` (the
  `ReportsMetrics` protocol) and returns a 0-d tensor for each in
  `TrainBatchOutput.metrics` on every batch. They are logged as
  `train/batch/<name>` and `train/mean/<name>`. An objective that also
  defines `validate(emulator, batch)` (`Validates`) returns the same names
  from it; one-step validation calls it on each batch and logs them as
  `val/<name>`. Checkpoints are chosen once an epoch, so the
  `validation_score` that selects them can be `train/mean/<name>` or
  `val/<name>`, not a per-batch metric.
- **State, and work after each batch.** An objective with state of its own
  subclasses `ObjectiveModule`, an `nn.Module`. Its state is a module's
  state: parameters and buffers (a learned loss weight, a teacher network, a
  counter) are in its `state_dict`, which checkpoints save and restore, and
  anything that isn't a tensor goes through PyTorch's `get_extra_state` and
  `set_extra_state`. Its trainable parameters are trained with the
  emulator's. It receives the emulator as an argument and must not hold it.
  Its `after_batch(emulator, end)` runs after every training batch, after the
  callbacks, with the same `BatchEnd` they get: the batch, what `loss`
  returned, the batch's logs and its `progress`, whose `optimizer_stepped`
  says whether the optimizer stepped after it (with gradient accumulation,
  only every few batches). It does nothing unless overridden.

The base class gives these defaults, so the trainer never asks whether an
objective has a hook, and a type checker checks an override's signature. An
objective that is an `nn.Module` must subclass `ObjectiveModule`, and one
that isn't mustn't define `after_batch` or `state_dict`; the trainer refuses
either, so state can't be left out of a checkpoint by accident. Every GPU
must hold the same state, since checkpoints save the main process's.

`Rollout` is an `ObjectiveModule`. With the dynamic loss (`loss: dynamic`),
its `after_batch` re-estimates the channel weights, which are its extra
state. That `after_batch` is final, so a subclass can't drop the update; a
variant that also acts after each batch holds a `Rollout` and calls its
`after_batch`. A dynamic loss needs a `Rollout`: building a trainer from a
config that pairs it with another objective fails.

The trainer's `Curriculum` (`samudra.curriculum`) sets the rollout length,
batch size and gradient accumulation for each epoch. The objective's
`window(stage)` says how many steps of forcing and labels each training
sample holds in that stage, and the trainer rebuilds its data loaders when
the stage changes.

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
- *Trainer data* (`samudra.data.TrainerData[B]`) builds a stage's training and validation loaders of `B` from an
  objective's window. `OceanData` is `TrainerData[ModelBatch]`, and also has the `layout` of the variables the model
  predicts.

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

    def loss(self, emulator: sam.Emulator, batch: TwoGrids) -> sam.TrainBatchOutput:
        # One loss over both grids, with no breakdown by channel.
        loss = self.error(emulator, batch.fine) + self.error(emulator, batch.coarse)
        return sam.TrainBatchOutput(loss)


# two_grid_data's loaders yield TwoGrids, and its layout is None.
trainer = sam.Trainer(emulator, TwoGridObjective(), two_grid_data, curriculum=curriculum)
```

`tests/test_train_batch.py` has the whole example, with its loader and data. A few rules go with it:

- **The type checker checks the pairing.** `Trainer` is generic in the batch type. When the objective's `loss` and the
  loader's `__iter__` are annotated, mypy accepts `Trainer(emulator, objective, data)` only if they agree on it. An
  unannotated method, or a bare `Objective`, reads as `Any` and isn't checked.
- **A per-channel loss is optional.** This applies to any objective, whatever its batch type. A `TrainBatchOutput`
  holds the `loss`, and, as keywords, the `metrics` the objective declares and an optional `loss_per_channel`: one
  value per output step and prognostic channel, time-major. An objective whose loss breaks down by channel says so
  once, with a class attribute `reports_loss_per_channel = True` (`Rollout` does), and returns `loss_per_channel` on
  every batch. One whose loss doesn't, such as a JEPA-style loss in a latent space, leaves both out. The trainer raises
  on a batch that disagrees with the declaration, before any update. A declared per-channel loss is averaged over
  ranks, and it unlocks two callbacks, each given the layout that names the channels: `PerChannelLoss` logs it by
  channel, depth and variable (`train/loss/channel/<name>_loss`, and so on), and `LossScales` logs the dynamic loss's
  channel weights. Each stops a fit before it starts if the objective reports no per-channel loss. `build_trainer`
  adds `PerChannelLoss` for an objective that reports one.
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
