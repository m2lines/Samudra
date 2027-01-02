<!--
SPDX-FileCopyrightText: 2026 Samudra Authors

SPDX-License-Identifier: CC-BY-4.0
-->

# Testing code built on Samudra

A plugin (a model, loss, objective or other type registered as [Extending Samudra](config.md#extending-samudra)
describes) can be tested with what Samudra's own tests use: isolated registries, and a small mock dataset with a config
that trains on it in seconds on a CPU.

## Isolated registries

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

## Mock data and a training config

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

## API reference

::: samudra.testing
