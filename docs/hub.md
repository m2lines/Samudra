<!--
SPDX-FileCopyrightText: 2026 Samudra Authors

SPDX-License-Identifier: CC-BY-4.0
-->

# Sharing emulators on the Hugging Face Hub

An emulator can be saved, pushed to the [Hugging Face Hub](https://huggingface.co/docs/hub), and loaded back by
name, with the same method names as Hugging Face's own libraries: `from_pretrained`, `save_pretrained` and
`push_to_hub`. Install the extra first:

```bash
pip install "samudra[hf]"
```

## Load an emulator

```python
import samudra as sam

data = sam.OceanData.from_pretrained("m2lines/samudra2-om4-2deg")
emulator = sam.Emulator.from_pretrained("m2lines/samudra2-om4-2deg", data=data)
forecast = emulator.forecast(data, steps=6)
```

`OceanData.from_pretrained` builds the data the emulator was trained on: its variables, normalization statistics,
masks and time splits. `Emulator.from_pretrained` builds the emulator for that data, loads its weights, and puts it in
eval mode. Passing `data` reuses the data already built; without it, the emulator builds its own. Both take the Hub's
usual `revision` and `token`, and a local directory works in place of a repo name.

The data is read from the stores the config names, as written. Relative locations are read against `data_root` (the
working directory by default), so an emulator meant for others should name data they can read, such as the public
stores in [Data](data.md).

## Share an emulator

`save_pretrained` writes an emulator to a directory, and `push_to_hub` uploads it to a Hub model repo, creating the
repo if needed. Both take the config the emulator was built from: a training config, an eval config, or the
pretrained config of an emulator loaded from the Hub. To share a training run's final EMA weights:

```python
import samudra as sam
from samudra.config import TrainConfig

cfg = TrainConfig.from_yaml("runs/my-run/config.yaml")
data = cfg.data.build(cfg.experiment.resolved_data_root, include_inference=False)
emulator = cfg.model.build(data).load_checkpoint("runs/my-run/saved_nets/ema_ckpt.pt")
emulator.push_to_hub("me/my-emulator", config=cfg, private=True)
```

Pushing needs a Hub login (`hf auth login`) or a `token`. `private` applies only when the repo is created.
`model_card` replaces the short model card that is written by default. Describe the training data, splits and scores
there.

A repo holds:

| File | What |
| --- | --- |
| `config.yaml` | The `data` and `model` sections of the config, the plugin files and packages their types come from, and the samudra version |
| `model.safetensors` | The weights, in [safetensors](https://huggingface.co/docs/safetensors) format |
| `plugins/` | The plugin files that define the emulator's types, if any |
| `README.md` | The model card |

## Models of your own

A model registered in a plugin file ([Extending Samudra](config.md#extending-samudra)) travels with its weights:
`save_pretrained` copies the file into `plugins/`. Keep the file self-contained, because files it imports from beside
it aren't copied. A plugin from an installed package is recorded as a requirement (`name==version`) instead, and
loading fails, naming it, if it isn't installed.

Plugin files are code, so loading a repo that has them runs them. `from_pretrained` refuses unless you pass
`trust_remote_code=True`, as Hugging Face's libraries do. Read the files first.

A type registered in a notebook cell or a script can't travel: it has no file to copy. Move it into a `.py` file, load
it with `plugins:`, and save again.

## API reference

::: samudra.hub
