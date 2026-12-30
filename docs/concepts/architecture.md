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

#### Batches of one's own

The trainer doesn't need `OceanData` or `ModelBatch` themselves, only a few protocols (structural types: any class
with the right attributes and methods fits, without subclassing or importing them):

- A *training batch* (`samudra.datasets.TrainBatch`) has `load_stats`, how long it took to load (or `None`), and
  `counts(world_size)`, how much data it holds, as a `sam.BatchCounts`, for the `progress/*` metrics. `ModelBatch` is
  one.
- A *batch loader* (`samudra.datasets.TrainBatchLoader[B]`) iterates over batches of type `B`, has a length, and can
  be reshuffled and closed.
- *Trainer data* (`samudra.data.TrainerData[B]`) has a `layout` and builds a curriculum stage's train and validation
  loaders of `B` (`StageLoaders[B]`) from an objective's window. `OceanData` is `TrainerData[ModelBatch]`. The
  layout sets the per-channel loss logging, so an objective's `loss_per_channel` must follow it.

So a step that a `ModelBatch` can't hold, such as a step over two grids, can be a batch type of its own, with trainer
data that yields it and an objective (`Objective[B]`) that reads it. `Trainer` is generic in the batch type. When the
objective's `loss` and the loader's `__iter__` are annotated, mypy accepts `Trainer(emulator, objective, data)` only
if the objective and the data agree on it; an unannotated method or a bare `Objective` reads as `Any` and isn't
checked. The trainer passes the batch to the objective and the callbacks as it is. The one-step `Validation` callback
scores the trainer's validation batches with its own `OceanData`, so it must be given the data the trainer was built
with; otherwise `fit` stops before it loads any data. A run on its own batch type validates with a callback of its
own. The model summary traces the network only on a `ModelBatch`; for another batch it lists the parameters.

### Configuration

YAML-based configuration with Pydantic validation (`samudra.config`). Supports `!include` directives and command-line overrides. See [Configuration](../config.md).

### Training Loop

`samudra.train` orchestrates the full training process. `Trainer(emulator, objective, data, *, curriculum, optimizer, schedule, ema, grad_clip, callbacks, ...)` holds the loop and the state that is part of the math, and `trainer.fit(epochs)` trains. `Trainer.from_config(cfg)` builds one from a training config, and `Trainer.from_yaml(path, overrides)` from a YAML file or packaged preset such as `samudra_om4/train.yaml`. Both do the setup a run needs outside the loop (output directories, seeds, the backend, the W&B run, and resuming or fine-tuning from a checkpoint), and `trainer.fit()` then trains for the config's epochs.

- Builds the optimizer and learning rate scheduler from the functions it is given
- Runs the training loop: for each epoch, computes each batch's loss with the objective, through DDP when distributed
- Trains on `ModelBatch`es, or on a loader's own batch type paired with an objective that reads it (see
  [Batches of one's own](#batches-of-ones-own))
- Runs validation and checkpointing as callbacks at the end of each epoch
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
