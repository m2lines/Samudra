<!--
SPDX-FileCopyrightText: 2026 Samudra Authors

SPDX-License-Identifier: CC-BY-4.0
-->

# Quick Start

## Run in Google Colab

The [Colab quickstart](https://colab.research.google.com/github/m2lines/Samudra/blob/main/notebooks/samudra-quickstart.ipynb)
installs the latest stable Samudra release from PyPI and walks through a
complete, YAML-configured training run on a free-tier GPU. It writes and
displays an editable configuration, trains and validates Samudra 2 on public
2° OM4 data with live batch progress, saves a checkpoint, and plots one
held-out sea-surface-height prediction.

PyPI installation, public S3 streaming, and a Colab GPU provide a
browser-based workflow from configuration through visualization. The same
editable YAML is a starting point for longer runs, more variables, and
higher-resolution experiments.

## Training from Python

The [Python Quickstart](python-quickstart.md) builds the same kind of run from
Python objects (`import samudra as sam`) instead of YAML, and ends with a
forecast in physical units.

## Training a Model

Training is configured via YAML files. To launch a training run with the default Samudra configuration:

```bash
uv run samudra train samudra_om4/train.yaml
```

The samudra-multi model supports multi-scale training across different resolutions:

```bash
uv run samudra train samudra_multi_om4/train.yaml
```

### Validation and checkpoint selection

The `samudra_om4/train.yaml` preset runs a 360-day autoregressive validation
rollout every epoch, within the existing one-year validation split. With two
roughly five-day outputs per model call, this is about 36 calls. Validation
runs on rank 0 and streams one model call's targets at a time.

The best-validation checkpoint minimizes
`rollout_val/360d/normalized_rmse/channel_mean`: spatial, area-weighted RMSE
on wet cells in normalized units, averaged equally over prognostic channels
and forecast times. The square root is taken before averaging over channels
and time. Non-finite rollout scores cannot win checkpoint selection.
W&B receives this scalar alongside the existing physical-unit rollout metrics
and single-step validation metrics.

```yaml
rollout_validation:
  days: [360]
  frequency: 1
  steps_forward: 1
validation_score: rollout_rmse
```

For multiple horizons, checkpoint selection uses the longest horizon. If
`frequency` is increased, only rollout epochs can replace the best-validation
checkpoint; latest and periodic checkpoints continue to be saved.

Day horizons are measured from the newest input state, so the validation split
must hold all `input_steps` states plus the requested days. Only whole model
calls are scored: a horizon that ends partway through a call's outputs rounds
down, with a warning. W&B receives the leads actually scored as
`rollout_val/360d/first_lead_days` and `rollout_val/360d/last_lead_days`.

To use single-step checkpoint selection and disable rollout validation,
set `validation_score: one_step_rmse` and
`rollout_validation: null`. Rollout selection currently requires a single data
source. When resuming, changing the selection metric or configured horizon resets
the saved best score so incompatible scores are not compared. The checkpoint's
`best_validation_score` stores the selected score, and search ranks runs by it.
The multi-source preset uses `one_step_rmse`, a
normalized, area-weighted score independent of dynamic training loss weights.
`validation_score: validation_loss` is available only with a fixed loss.
`validation_loss` continues to report single-step loss.

These three names each stand for a metric to minimize. `validation_score` can
also name any logged metric with the direction that is better, for example a
metric an objective reports in validation:

```yaml
validation_score: {metric: val/crps, mode: min}   # or max, or {target: 1}
```

`mode: max` keeps the highest score, and `mode: {target: 1}` the one nearest 1.
A metric under `rollout_val/` is compared on rollout validation epochs, and other
metrics every epoch, so the metric must be logged then.

### Data Paths

Training configs reference OM4 ocean model data stored in Zarr format. The bundled
`samudra_om4/train.yaml` includes `data/om4.yaml`, which lists one data source whose
locations are relative paths:

```yaml
# src/samudra/configs/data/om4.yaml (excerpt)
sources:
  - type: om4
    data_location: OM4.zarr
    data_means_location: OM4_means.zarr
    data_stds_location: OM4_stds.zarr
```

Relative locations are resolved against `experiment.data_root`, so the usual way to
point a run at your copy of the data is on the command line:

```bash
uv run samudra train samudra_om4/train.yaml --experiment.data_root /path/to/om4_onedeg
```

`data/om4_demo.yaml` reads the public data on OSN directly, with no download (see the
[README](https://github.com/m2lines/Samudra#how-to-run)). See [Configuration](../config.md)
for absolute and S3 locations, and [Data](../data.md) for the published resolutions.

## Evaluation

Run a long autoregressive rollout against ground-truth data:

```bash
uv run samudra eval samudra_om4/eval.yaml
```

This produces metrics (area-weighted RMSE and bias, per variable and depth, over the rollout) and
writes predicted fields to a Zarr output file.

## Visualization

Generate maps, time series, and probability density plots from evaluation outputs:

```bash
uv run samudra viz samudra_om4/viz.yaml
```

## Configuration

All commands accept `--help` for available options:

```bash
uv run samudra train --help
uv run samudra eval --help
uv run samudra viz --help
```

You can override any config key from the command line:

```bash
uv run samudra train samudra_om4/train.yaml --epochs 100 --learning_rate 1e-4
```

See [Configuration](../config.md) for details on the configuration system.
