<!--
SPDX-FileCopyrightText: 2026 Samudra Authors

SPDX-License-Identifier: CC-BY-4.0
-->

# Configuration

## Overview

Configuration is defined by `config.py` and values are stored in YAML files within the `src/samudra/configs/`
directory. Configuration files can include other configuration files using the `!include` directive.

Each configuration file is associated with a Pydantic model — you can generate JSON schemas
for them with `uv run src/samudra/config_schema.py` (which is run automatically in pre-commit).
To associate a configuration file with a Pydantic model, generate the JSON schema (if it doesn't
already exist) and then add this line to the top of the config file:

```yaml
# yaml-language-server: $schema=path/to/schema.json
```

This is what the `config_schema.py` script uses to determine which model to validate against,
and also enables autocomplete/type checking in VS Code via the [YAML extension](https://marketplace.visualstudio.com/items?itemName=redhat.vscode-yaml).

## Command Line Configuration

The train and eval modules accept the configuration file as a positional argument.
You can override arbitrary keys on the command line — see `--help` for details. When overriding
an object (as opposed to a single scalar value) via the command line, you can either supply JSON
like `--data '{"key": "value"}'` or a YAML file with a leading `@` symbol: `--data @src/samudra/configs/data/file.yaml`.

Training runs create a YAML file in the checkpoint directory with the final configuration used which
you can use to reproduce the run by passing to train e.g. `uv run -m samudra.train path/to/config.yaml`.

## Data locations

Each data source reads its data from `data_location`, plus the statistics stores for that data: its means and
standard deviations. Samudra opens them together as one `xarray.DataTree` per source, with the data at the root and one
child per statistic. The stores stay separate on disk.

By default the statistics stores are found by the release's naming convention. For OM4 and CM4, a data store
`<stem>.zarr` has its means in `<stem>_means.zarr` and its stds in `<stem>_stds.zarr`, in the same directory. For
LLC, the statistics are embedded in the data store itself. Set `data_means_location` or `data_stds_location` to read a
statistic from somewhere else:

```yaml
sources:
  - type: om4
    data_location: om4_onedeg/OM4.zarr  # means: om4_onedeg/OM4_means.zarr, stds: om4_onedeg/OM4_stds.zarr
  - type: om4
    data_location: data.zarr
    data_means_location: means.nc       # explicit locations override the convention
    data_stds_location: stds.nc
```

The scaled residual head (`model.residual.scale: increment_rms`, below) needs one more statistic: the *increment
RMS*, each channel's root-mean-square one-step change over wet cells, written by `ocean_preprocessing.make_norm_datasets`
beside the means and stds. A source reads it from `data_increment_rms_location` when that is set. Otherwise it reads
`<stem>_increment_rms.zarr` only when the training or eval config needs it. LLC sources don't support it. To add
the store beside an existing dataset without rewriting its means and stds, run
`python -m ocean_preprocessing.make_norm_datasets <data store> --statistics increment_rms`, over the interval the means
and stds were computed over (`--start`, `--end`; the command reads it from those stores when they record it).

Every one of these is a *location*, which can be written two ways:

- **A relative string** (e.g. `OM4.zarr`). It is resolved against `experiment.data_root`,
  so the same data config works against a local copy or a bucket just by changing the root:
  `--experiment.data_root /scratch/om4` or a structured root in the config.
- **A structured, absolute location** with an explicit `type`. This ignores `data_root`
  and points at exactly one place. Two types are supported:

```yaml
# Read a Zarr store directly from S3 (or an S3-compatible endpoint like OSN).
data_location:
  type: s3
  endpoint_url: "https://nyu1.osn.mghpcc.org"  # omit for AWS S3
  anon: true                                   # read a public bucket without credentials
  bucket: m2lines-pubs
  path: Samudra/v2026-09/om4_twodeg/OM4.zarr

# Read a Zarr/NetCDF store from an absolute local path.
data_location:
  type: local
  path: /scratch/om4/OM4.zarr
```

For a signed request (`anon: false`, the default) credentials come from the environment
(the usual `AWS_*` variables); the config never carries secrets. Set `anon: true` to read a
public bucket — such as the open datasets on OSN — with no credentials at all, which also
avoids a stale `AWS_ACCESS_KEY_ID` being rejected by a non-AWS endpoint.

`src/samudra/configs/data/om4_demo.yaml` is a ready-made source that streams the public 2°
OM4 dataset from OSN over S3 with no local download and no credentials. Because its
locations are absolute, `experiment.data_root` is unused and can be omitted entirely. The
same `--data` flag works across train, eval, and viz — for viz it names the ground-truth
source (`groundtruth_location` defaults to the source's `data_location`):

```bash
samudra train samudra_om4/train.yaml --data @data/om4_demo.yaml
samudra eval  samudra_om4/eval.yaml  --data @data/om4_demo.yaml
samudra viz   samudra_om4/viz.yaml   --data @data/om4_demo.yaml
```

## Residual prediction

By default a model predicts each next state directly. With `model.residual`, it instead predicts one-step increments:
the first output step is added to the newest input, and each later one to the step before it. `residual: true` adds
the network output unscaled. `scale: increment_rms` multiplies it by each channel's typical one-step change, q, so the
network emits unit-scale increments:

```yaml
model:
  residual:                # or true for an unscaled head; omit or false to predict full states
    scale: increment_rms   # default none: add the network output unscaled
```

The loss compares the network's outputs with the label in the same units: the increment from the step before, divided
by q. So with `scale: increment_rms`, every channel's error counts in units of its own typical change, and slowly
changing fields such as deep temperature are not drowned out by fast ones such as velocities. This is the Δ-norm
recipe, and it works with any loss (`mse`, `mae`, `dynamic`, …). Validation loss uses the same units. For an unscaled
head the loss equals the loss on states, since the error is the same.

A checkpoint records its residual head, or that it has none. Loading it into a model with a different head, or with a
head when it was trained without one, fails with the `model.residual` setting it was trained with. So an eval config
must set `model.residual` as training did and read the same increment RMS store.

`model.residual` replaced `model.pred_residuals`: write `residual: true` for `pred_residuals: true`. A config that still
sets `pred_residuals: true` fails validation with that message. `pred_residuals: false`, the old default that saved run
configs spell out, still loads and means no head. Checkpoints
trained before this change load without `model.residual` if they were trained without `pred_residuals`. Those trained
with `pred_residuals: true` and one output step per call load with `residual: true`. They record no head, so loading
can't check that choice. With several output steps, `pred_residuals: true` added each output to the input in the same
slot rather than to the step before, so those checkpoints don't load with `model.residual`.

## Rollout labels

When `steps` is more than 1, training rolls the model out: from the second step on, its input is its own earlier
prediction, which is off from the data by the error it has made so far. `rollout_label` sets what those later steps
are graded against:

```yaml
rollout_label: error_persistence   # default: data
```

* `data` grades every step against the data's next state. Since the input is already off, this asks the model to
  erase its whole accumulated error in one step, which the real ocean never does. With a residual head scaled by
  `increment_rms`, an error of a few typical changes in a slowly changing channel (deep temperature) becomes a label
  several times larger than any real step.
* `error_persistence` shifts each later label by the model's current error, the newest input minus the data's at that
  time. The model is then graded on the step it takes from its own state against the step the data took: with a
  residual head, the first output step's label increment equals the data's increment. The shift is not detached, so
  the label moves with the model's own state. Details:
  * With several output steps, the same shift applies to each. Later output steps are anchored, as at the first
    rollout step, on the model's own previous output step.
  * Only the newest input step's error is used. With several input steps, the older ones keep the model's own values.

The first step and validation are unchanged, since their inputs are the data's. `error_persistence` needs a rollout
(`steps` above 1), and it does not train the model to steer back toward the data, so check long rollouts for drift.
Its training losses grade a different target, so don't compare them with those of a run using `data` labels. With
`delayed_loss_estimate`, a dynamic loss's channel weights also come from these losses.

## API Reference

::: samudra.config

::: samudra.config_base
