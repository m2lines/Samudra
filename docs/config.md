<!--
SPDX-FileCopyrightText: 2026 Samudra Authors

SPDX-License-Identifier: CC-BY-4.0
-->

# Configuration

## Overview

Configuration is defined by `config.py` and values are stored in YAML files within the `src/samudra/configs/`
directory. Configuration files can include other configuration files using the `!include` directive, with a path
relative to the including file. A path that names no file there names a bundled preset, as the config argument does,
so a config outside the package can write `data: !include data/om4.yaml`. A config can
also use types that code outside Samudra registers, such as models and losses: see [Extending Samudra](#extending-samudra).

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

An object from the command line merges into the config's, key by key, so `--model.last_kernel_size=5` changes one
field and keeps the rest. An object of another registered type merges only into the fields that type also declares:
with `--model=@arm.yaml`, where `arm.yaml` says `type: otter`, the config's U-Net settings are dropped (and logged),
since Otter doesn't take them, while `--optimizer.type=adamw` keeps an Adam config's `weight_decay`. The same holds at
any depth (`--model.pad.type=open` changes only the padding). A config object without `type:` is compared as the type
its fields imply.

Training runs create a YAML file in the checkpoint directory with the final configuration used which
you can use to reproduce the run by passing to train e.g. `uv run -m samudra.train path/to/config.yaml`.

## Extending Samudra

Code outside Samudra can add a type of data source, model, target, padding, loss, objective, optimizer, learning-rate
schedule or callback, and a config picks it by name with `type:`:

| Config field | Register with | Subclass | `build` takes | and returns |
| --- | --- | --- | --- | --- |
| `data.sources`, a list | `sam.register_data_source` | `BaseDataSourceConfig` | the data root and the loader's source backend | the source's splits |
| `model` | `sam.register_model` | `BaseModelConfig` | the run's data | the emulator |
| `model.target` | `sam.register_target` | `TargetConfig` | the data | the target |
| `model.pad` | `sam.register_padding` | `PaddingConfig` | the network's `sam.NetworkSpec` | the `Padding` every block uses |
| `loss` | `sam.register_loss` | `LossConfig` | the data, the model config and the device | the loss function |
| `objective` | `sam.register_objective` | `ObjectiveConfig` | the loss, the data, and a `sam.ObjectiveSpec` (the curriculum and the run's seed) | the objective |
| `optimizer` | `sam.register_optimizer` | `OptimizerConfig` | the learning rate | a function from parameters to the optimizer |
| `scheduler` | `sam.register_schedule` | `ScheduleConfig` | the optimizer and the schedule's length in its `interval` (epochs, or optimizer updates) | the schedule |
| `callbacks`, a list | `sam.register_callback` | `CallbackConfig` | the data and the run's output directory | the callback |

A name alone is short for that type with its default fields: `loss: mae` means `loss: {type: mae}`, and
`optimizer: adamw` means `optimizer: {type: adamw}`. A data source says how to read its store into canonical
channels; the Python loaders (`loading.type: cpu` or `gpu`) read any source, and the Rust loader reads only sources
whose class sets `native_readable`, as OM4 and CM4 do, which a config checks when it loads. Samudra's own types
register the same way; `samudra plugins`
lists them. Callbacks listed under `callbacks` run after validation and before the checkpoint and the loggers, so the
metrics they add to an epoch's logs are logged and can be the `validation_score`. So a callback that raises at the end
of an epoch also stops that epoch's checkpoint from being written. Samudra registers none, since its own are set by
other fields. A loss can also return callbacks it needs during training from `callbacks(loss)`, as the dynamic loss
does to log its weights.

For example, an optimizer:

```python
from functools import partial

import torch

import samudra as sam
from samudra.config import OptimizerConfig


@sam.register_optimizer("sgd")
class SGDConfig(OptimizerConfig):
    momentum: float = 0.9

    def build(self, learning_rate):
        return partial(torch.optim.SGD, lr=learning_rate, momentum=self.momentum)
```

```yaml
optimizer:
  type: sgd
  momentum: 0.5
```

The rest of this section uses models as the example; every kind of type works the same way.

`model.type` picks the model: `samudra`, `samudra_multi` or `samudra_mini`. A config without `type` still loads: the
model's fields say which one it is, and Samudra if none do. Code outside Samudra adds a type by registering its config
class. Its `build` method gets the run's data and returns the emulator. The stock `build` makes the network with
`build_network`, and the target from `target`, and passes both to `build_emulator`, which returns a plain `Emulator`.
A model whose emulator predicts differently overrides `build_emulator` to return its own `Emulator` subclass:

```python
import torch

import samudra as sam
from samudra.config import SamudraConfig


class Gained(sam.Emulator):
    """Samudra's network, with its output scaled by a trained gain."""

    def __init__(self, network, *, gain: float, **kwargs) -> None:
        super().__init__(network, **kwargs)
        self.gain = torch.nn.Parameter(torch.tensor(gain))

    def predict(self, state, forcing, ctx, **inputs):
        output, memory = super().predict(state, forcing, ctx, **inputs)
        return self.gain * output, memory


@sam.register_model("gained")
class GainedConfig(SamudraConfig):
    gain: float = 1.0

    def build_emulator(self, network, *, data, target) -> sam.Emulator:
        return Gained(
            network,
            gain=self.gain,
            out_channels=data.out_channels,
            input_steps=data.input_steps,
            output_steps=data.output_steps,
            target=target,
            precision=self.precision,
        )
```

A model with a network of its own subclasses `BaseModelConfig` and implements `build_network(spec)`, which returns
any `torch.nn.Module`. The stock `build` passes it a `sam.NetworkSpec`, a frozen dataclass that describes what the
network is built for:

| Field | What it is |
| --- | --- |
| `history_channels` | channels of the `history` tensor the network takes: `input_steps` states of the prognostic variables |
| `forcing_channels` | channels of the `forcing` tensor, whatever it holds (today the boundary variables at each input step) |
| `out_channels` | channels the network returns: `output_steps` prognostic states |
| `input_steps` | how many states the history holds |
| `output_steps` | how many states the network predicts |
| `grid_shapes` | the horizontal shape `(y, x)` of each training source's tensors, in source order |
| `grid_type` | the grid every source is on (`gaussian`, `tripolar` or `llc`) |

An input layer that stacks `history` and `forcing` takes `history_channels + forcing_channels`. On a curvilinear
grid `y` and `x` are index axes, not latitude and longitude; branch with
`samudra.constants.is_rectilinear(spec.grid_type)` rather than assume they are. Read the fields by name: the spec
(`samudra.NetworkSpec`) gains fields as the library learns more about the data, every new field has a default, and a
network that reads the ones it needs keeps building. A padding (`PaddingConfig.build(spec)`) runs at every resolution
the network reaches, so it sizes itself from the tensor it pads and reads only `spec.grid_type`.

```python
import torch
from torch import nn

import samudra as sam
from samudra.config import BaseModelConfig


class TinyConv(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, width: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, width, 3, padding=1), nn.GELU(),
            nn.Conv2d(width, out_channels, 3, padding=1),
        )

    def forward(self, history, forcing, ctx):
        return self.net(torch.cat([history, forcing], dim=1))


@sam.register_model("tiny_conv")
class TinyConvConfig(BaseModelConfig):
    width: int = 64

    def build_network(self, spec: sam.NetworkSpec) -> nn.Module:
        return TinyConv(
            spec.history_channels + spec.forcing_channels, spec.out_channels, self.width
        )
```

A model that builds its emulator some other way overrides `build` itself.

Subclassing `SamudraConfig` keeps its fields (`unet`, `target`, `pad`, …). The decorator adds the `type` field, so the
YAML picks the class with `type: gained`, and each of its fields can be set there or on the command line:

```yaml
model:
  type: gained
  gain: 2.0
  unet: ...
```

```bash
samudra train my_train.yaml --model.gain 3.0
```

The decorator runs when its module is imported, in one of three ways:

- A script imports the module before it loads a config. This works for any code that builds a config in Python.
- The config lists the module under `plugins:`. `from_yaml`, `from_yaml_and_cli` and the `samudra` commands import
  each module there before they read the rest of the config.

  ```yaml
  plugins: [my_project.models]
  model:
    type: gained
  ```

  An entry ending in `.py` is a file, relative to the config that lists it, so a script beside the config needs no
  `PYTHONPATH`. It imports as the module its file name gives, with its directory first on `sys.path`, so it can import
  the modules beside it. As for a script, the directory stays there, so a file beside the plugin named like a module
  imported later (`profile.py`, say) shadows that module. A run saves its config with the file's absolute path.

  ```yaml
  plugins: [../experiments/gained/gained.py]
  ```

  `--plugins` adds plugins on the command line, as module names or files relative to the working directory, repeated
  or comma-separated. A control config then needn't list the plugin an arm's model comes from:

  ```bash
  samudra train control.yaml --plugins=gained.py --model=@gained_arm.yaml
  ```

- An installed package names the module as an entry point in the `samudra.plugins` group. The `samudra` commands,
  `from_yaml` and `from_yaml_and_cli` load every such module; `import samudra` loads none. In the package's
  `pyproject.toml`:

  ```toml
  [project.entry-points."samudra.plugins"]
  my_project = "my_project.models"
  ```

`samudra plugins` lists the registered types and where each came from. Name modules after it to load them as well.

Registering a name that's taken raises an error naming the module that took it. Running the same definition again is
fine: running a notebook cell again (in Jupyter or Colab) or reloading a module replaces the class it registered. A
cell run again with a new name registers the new name as well; restart the kernel to drop the old one.

Pass `replace=True` to replace a type defined elsewhere on purpose, including one of Samudra's own. A config whose
`type` isn't registered fails validation with the registered names.

A type a notebook registers is used from a YAML config in the same process like any other: register it in a cell, then
load the config with `TrainConfig.from_yaml(path)` or `TrainConfig.from_yaml_and_cli([path, ...])`.

`sam.registry.isolated()` undoes every registration and registry made inside its block, and forgets the modules that
made them, so importing them again registers them again. Use it in a plugin's tests, so one test's types don't leak
into the next:

```python
import samudra as sam


def test_sgd_loads_from_yaml(tmp_path):
    with sam.registry.isolated():
        import my_project.optimizers  # registers "sgd"; imported again by the next test that needs it

        ...
```

Registries belong to the process, so `isolated()` isn't thread-safe. Under pytest-xdist each worker is its own
process, so it's safe there.

`samudra.testing` gives a plugin's tests the data and config Samudra's own tests train with, so they need neither a
checkout nor real data. `mock_om4(directory)` writes a small OM4-shaped dataset there once, under a file lock, and
returns the directory to use as `experiment.data_root`. `mock_train_config(data_root, output_dir, overrides)` is the
test config (a tiny U-Net for two epochs on the CPU, W&B off), with command-line overrides applied:

```python
from pathlib import Path

import samudra as sam
import samudra.testing
from samudra.train import build_trainer

PLUGIN = Path(__file__).parent / "my_model.py"


def test_my_model_trains(tmp_path_factory, tmp_path):
    # Shared by every test, and by every pytest-xdist worker.
    data_root = samudra.testing.mock_om4(tmp_path_factory.getbasetemp().parent / "data")
    with sam.registry.isolated():  # the config loads the plugin
        cfg = samudra.testing.mock_train_config(
            data_root, tmp_path, [f"--plugins={PLUGIN}", "--model.type=mine", "--epochs=1"]
        )
        build_trainer(cfg).fit(cfg.epochs)
```

The dataset takes about 2 GB, so share one directory between tests, as above. It doesn't notice a newer samudra that
builds it differently, so use a fresh directory after upgrading.

Each model declares only the settings its network reads. Samudra's U-Net settings `last_kernel_size`, `pad` and
`add_3d_coordinates` belong to `samudra`; `samudra_multi` also reads `pad` and `add_3d_coordinates`. Configs written
when every model had them still load: a model that doesn't read one ignores it at its old default (`3`, `circular`,
`false`) and rejects any other value.

`pad` takes a registered padding type, so a grid's topology reaches every block of the network: `pad: {type: globe,
mode: circular}`, or a padding a plugin registers with `sam.register_padding`. A longitude mode alone (`circular`,
`constant`, `reflect` or `replicate`) is short for the globe padding with that mode. A padding config's
`build(spec)` receives the same `NetworkSpec` as the network, so a padding for a curvilinear grid can check
`spec.grid_type` and refuse a grid it doesn't fit.

A run saves its config with `plugin_sources`: the package, version and module of each type the run used that isn't
Samudra's. To rerun it, install those packages.

### A plugin's own registry

A plugin can make a registry for parts of its own that vary, so that its configs pick them by `type:` as Samudra's
do. `sam.new_registry(category, base)` makes one from a config base class, which declares `type: str` and may be
abstract. Classes register with the registry's `register` decorator, and a field annotated
`Annotated[Base, REGISTRY.slot]` takes any of them. For example, a loss whose penalty on each error is chosen by
type:

```python
import abc
from collections.abc import Callable
from typing import Annotated

import torch
import torch.nn.functional as F
from pydantic import Field

import samudra as sam
from samudra.config import LossConfig
from samudra.config_base import BaseConfig


class PenaltyConfig(BaseConfig, abc.ABC):
    """How a pointwise loss penalizes each error."""

    type: str = ""

    @abc.abstractmethod
    def build(self) -> Callable[[torch.Tensor], torch.Tensor]: ...


PENALTIES = sam.new_registry("penalty", PenaltyConfig)


@PENALTIES.register("power")
class PowerConfig(PenaltyConfig):
    exponent: float = Field(2.0, ge=1.0)  # below 1, the gradient at an error of 0 is NaN

    def build(self):
        return lambda error: error.abs() ** self.exponent


@PENALTIES.register("huber")
class HuberConfig(PenaltyConfig):
    delta: float = 1.0

    def build(self):
        return lambda error: F.huber_loss(
            error, torch.zeros_like(error), reduction="none", delta=self.delta
        )


@sam.register_loss("pointwise")
class PointwiseLossConfig(LossConfig):
    penalty: Annotated[PenaltyConfig, PENALTIES.slot] = PowerConfig()

    def build(self, data, model, device):
        penalty = self.penalty.build()

        def loss(pred, label, ctx):  # per channel, over wet cells
            wet = ctx.label_mask.to(torch.bool).expand_as(pred)
            error = (pred - label).masked_fill(~wet, 0)
            count = wet.sum(dim=(0, 2, 3)).clamp_min(1)
            return penalty(error).sum(dim=(0, 2, 3)) / count

        return loss
```

```yaml
loss:
  type: pointwise
  penalty: {type: huber, delta: 0.5}   # or `penalty: huber`, with its default fields
```

A penalty type that isn't registered fails validation with the registered names, and another plugin can add one with
`@PENALTIES.register(...)` once it imports this module. Making a registry again from the same definition of its base
class, as running the notebook cell that makes it again does, sets the same registry up again with no types. Configs
that hold its slot, such as `PointwiseLossConfig` above, then reject every penalty until the penalties' cells run
again, and take the new classes when they do. Another base under a category that's taken raises, as does making one
of Samudra's own registries again.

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

Scaled increments (`model.target: {type: increments, scale: increment_rms}`, below) need one more statistic: the *increment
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

## Targets: states or increments

`model.target` says what the network predicts. By default, `states`, it predicts each next state directly. With
`increments`, it predicts one-step increments instead: the first output step is added to the newest input, and each
later one to the step before it. Unscaled, it adds the network output as it is. `scale: increment_rms` multiplies it by
each channel's typical one-step change, q, so the network emits unit-scale increments:

```yaml
model:
  target:
    type: increments
    scale: increment_rms   # default none: add the network output unscaled
```

The loss compares the network's outputs with the label in the same units: the increment from the step before, divided
by q. So with `scale: increment_rms`, every channel's error counts in units of its own typical change, and slowly
changing fields such as deep temperature are not drowned out by fast ones such as velocities. This is the Δ-norm
recipe, and it works with any loss (`mse`, `mae`, `dynamic`, …). Validation loss uses the same units. For unscaled
increments the loss equals the loss on states, since the error is the same.

A checkpoint records its target. Loading it into a model with a different target fails with the `model.target` setting
it was trained with. So an eval config must set `model.target` as training did and read the same increment RMS store.

<details markdown>
<summary>Migrating from old residual configurations</summary>

The old version, `model.residual`, still loads: `residual: true` means `target: increments`, `residual: false` or no
setting means `target: states`, and a mapping such as `residual: {scale: increment_rms}` means increments with those
options. A config sets one of the two, not both.

`model.pred_residuals` came before both: write `target: increments` for `pred_residuals: true`. A config that still
sets `pred_residuals: true` fails validation with that message. `pred_residuals: false`, the old default that saved run
configs spell out, still loads and means states. Checkpoints trained before targets were recorded load with
`target: states` if they were trained without `pred_residuals`. Those trained with `pred_residuals: true` and one
output step per call load with `target: increments`. They record no target, so loading can't check that choice. With
several output steps, `pred_residuals: true` added each output to the input in the same slot rather than to the step
before, so those checkpoints don't load with increments.

</details>

## Objective

`objective` says what training minimizes, from the loss. The default, `rollout`, sums the loss over each autoregressive
rollout's steps:

```yaml
objective:
  type: rollout
  detach_every: 0                # detach the gradient every this many steps; 0 never does
  delayed_loss_estimate: false
```

The old config settings still load: `model.gradient_detach_interval` sets `detach_every`, and a top-level
`delayed_loss_estimate` sets `delayed_loss_estimate`. A config that sets one both ways, to different values, fails.

## API Reference

::: samudra.config

::: samudra.config_base

::: samudra.registry
