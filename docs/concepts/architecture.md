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
 │  Training    │  │  Base Model  │  │   Trainer    │
 │  Windows     │  │   Samudra    │  │   stepper    │
 │  Inference   │  │  [-multi]    │  │   Scheduler  │
 └──────┬───────┘  └──────┬───────┘  └──────┬───────┘
        │                 │                 │
        └────────┬────────┘                 │
                 ▼                          ▼
          ┌──────────────┐         ┌──────────────┐
          │   stepper    │◀───────▶│  Aggregator  │
          │ train_batch  │         │  Metrics     │
          │ validate_*   │         │  Plotting    │
          │ run_rollout  │         └──────────────┘
          └──────────────┘
```

### Models

Each model is a *network* (the architecture, one forward pass) wrapped in an
`Emulator` (`samudra.emulator`), which adds:

- Residual prediction (predict the change, not the absolute state)
- Ocean masking (land vs. ocean)
- Autoregressive rollout, with gradient detaching for multi-step training

**Samudra** (`samudra.models.samudra`) uses a ConvNeXt U-Net backbone for ocean emulation at 1° resolution.

**Samudra 2** uses the same `Samudra` class with a wider U-Net (`[280,380,480,520]` vs `[200,250,300,400]`), reduced ConvNeXt expansion factor (2 vs 4), zonally-periodic upsampling, and a dynamic variance-weighted loss. Scales to 1°, 1/2°, and 1/4° resolution.

**samudra-multi** (`samudra.models.samudra_multi`) uses an encoder → processor → decoder architecture, supporting multi-scale training on different resolutions simultaneously.

**SamudraMini** (`samudra.models.samudra_mini`) is a single PerceiverIO model with one token per grid cell, for lightweight experiments.

Each model implements `forward_once(prognostic, boundary, ctx)`, one model call. `BaseModel.forward` runs a multi-step training rollout over a batch and applies the loss at each step; `BaseModel.inference` runs a free-running rollout from an `InferenceDataset`.

### Stepper

`samudra.stepper` provides module-level functions that the training and evaluation loops call:

- `train_batch`: one training rollout over a batch, returning the loss
- `validate_batch`: one-step validation without gradient updates
- `validate_rollout`: a bounded autoregressive rollout scored during training
- `run_rollout`: a long autoregressive rollout for evaluation, optionally written to Zarr

### Data Pipeline

A data source config (`samudra.config`) opens a Zarr store and its normalization statistics, puts them in canonical channel form (`thetao_0` … `thetao_18`, `zos`, and so on), and returns a `CanonicalSource` (`samudra.utils.data`) for each time split. From there:

- `TrainingWindows` (`samudra.datasets`) indexes the rollout windows a training sample needs. A loading backend (`cpu`, `gpu`, or `rust` for the Rust loader) turns them into `ModelBatch` objects, normalized and masked by `BatchPreprocessor`.
- `InferenceDataset` serves long evaluation rollouts. It supports a single resolution.
- Published data covers 2°, 1°, 1/2°, and 1/4° (see [Data](../data.md)).

### Configuration

YAML-based configuration with Pydantic validation (`samudra.config`). Supports `!include` directives and command-line overrides. See [Configuration](../config.md).

### Training Loop

`samudra.train` orchestrates the full training process:

- The `Trainer` class initializes the model, optimizer, and learning rate scheduler
- Runs the training loop: for each epoch, iterates over batches via `stepper.train_batch`
- Performs multi-step autoregressive rollouts, with an optional curriculum of rollout lengths and gradient detaching
- Runs one-step validation via `stepper.validate_batch`, and optionally rollout validation via `stepper.validate_rollout`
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
