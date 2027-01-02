# SPDX-FileCopyrightText: 2026 Samudra Authors
#
# SPDX-License-Identifier: Apache-2.0

"""Share emulators on the Hugging Face Hub: save, push and load them by name.

Install the extra first: ``pip install "samudra[hf]"``. Then::

    import samudra as sam

    emulator = sam.Emulator.from_pretrained("m2lines/samudra2-om4-2deg")
    data = sam.OceanData.from_pretrained("m2lines/samudra2-om4-2deg")
    forecast = emulator.forecast(data, steps=6)

    emulator.push_to_hub("me/my-emulator", config=cfg)

A pretrained emulator is a directory, local or a Hub model repo, holding:

- ``config.yaml``: the ``data`` and ``model`` sections of the config the emulator
  was built from, and the plugin files and packages its types come from;
- ``model.safetensors``: the emulator's weights;
- ``plugins/``: the plugin files that define its types, if any;
- ``README.md``: a model card, when pushed.

Loading rebuilds the data the config names (its variables, statistics and
masks, read from the data's stores) and the emulator for it, then loads the
weights. The data's locations are read as written, relative ones against
``data_root``, so an emulator meant for others should name data they can read.

Plugin files are Python code, so loading one from a repo runs it: pass
``trust_remote_code=True`` to allow that, after reading the files.
"""

import importlib.metadata
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch
import yaml

from samudra.config import DataConfig, PretrainedConfig
from samudra.config_base import configs_in
from samudra.utils.location import LocalLocation

if TYPE_CHECKING:
    from samudra.data import OceanData
    from samudra.emulator import Emulator

__all__ = ["load_data", "load_emulator", "push_to_hub", "save_pretrained"]

CONFIG_NAME = "config.yaml"
WEIGHTS_NAME = "model.safetensors"
PLUGINS_DIR = "plugins"
# Non-tensor state (a target's record of its kind) travels in the weights file's metadata.
_EXTRA_STATE_KEY = "samudra.non_tensor_state"


def _hub() -> Any:
    try:
        import huggingface_hub
    except ImportError as error:
        raise ImportError(
            'Sharing emulators on the Hugging Face Hub needs the hf extra: pip install "samudra[hf]"'
        ) from error
    return huggingface_hub


def _safetensors() -> Any:
    try:
        import safetensors.torch
    except ImportError as error:
        raise ImportError(
            'Saving and loading emulator weights needs the hf extra: pip install "samudra[hf]"'
        ) from error
    return safetensors.torch


def _plugin_files(model: Any, data: DataConfig) -> tuple[list[Path], list[str]]:
    """The plugin files and installed packages the configs' types come from."""
    from samudra.registry import _REGISTRIES

    files: dict[str, Path] = {}
    requires: set[str] = set()
    for value in [*configs_in(model), *configs_in(data)]:
        name = getattr(value, "type", None)
        for registry in _REGISTRIES:
            if not (
                isinstance(name, str)
                and name in registry
                and registry[name] is type(value)
            ):
                continue
            source = registry.source(name)
            if source.distribution == "samudra":
                continue
            what = f"{registry.category} {name!r} (module {source.module})"
            if source.distribution is not None:
                requires.add(f"{source.distribution}=={source.version}")
            elif source.module in ("__main__", "__mp_main__"):
                raise ValueError(
                    f"The {what} is defined in a script or notebook, so it can't travel "
                    "with the emulator. Move it into a .py file and load it as a plugin "
                    "(plugins: [my_model.py]), then save again."
                )
            elif "." in source.module:
                raise ValueError(
                    f"The {what} comes from a package that isn't installed as a "
                    "distribution. Install the package (pip install -e .) so the emulator "
                    "can require it, or move the type into a single .py plugin file."
                )
            else:
                files[source.module] = Path(str(sys.modules[source.module].__file__))
    return sorted(files.values()), sorted(requires)


def save_pretrained(
    emulator: "Emulator",
    directory: str | os.PathLike[str],
    *,
    data: DataConfig,
    model: Any,
) -> Path:
    """Write ``emulator`` as a pretrained directory: its config, weights and plugin files.

    ``data`` and ``model`` are the config sections it was built from.
    """
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    plugin_files, requires = _plugin_files(model, data)
    if plugin_files:
        (directory / PLUGINS_DIR).mkdir(exist_ok=True)
    plugins = []
    for file in plugin_files:
        shutil.copyfile(file, directory / PLUGINS_DIR / file.name)
        plugins.append(f"{PLUGINS_DIR}/{file.name}")
    config = PretrainedConfig(
        data=data,
        model=model,
        plugins=plugins,
        requires=requires,
        samudra_version=importlib.metadata.version("samudra"),
    )
    (directory / CONFIG_NAME).write_text(
        yaml.safe_dump(config.model_dump(mode="json"), sort_keys=False)
    )
    tensors: dict[str, torch.Tensor] = {}
    other: dict[str, Any] = {}
    for key, value in emulator.state_dict().items():
        if isinstance(value, torch.Tensor):
            tensors[key] = value.detach().cpu().contiguous()
        else:
            other[key] = value
    try:
        metadata = {_EXTRA_STATE_KEY: json.dumps(other)}
    except TypeError as error:
        raise TypeError(
            f"The emulator's non-tensor state must be JSON: {sorted(other)}"
        ) from error
    _safetensors().save_file(tensors, directory / WEIGHTS_NAME, metadata=metadata)
    return directory


def push_to_hub(
    emulator: "Emulator",
    repo_id: str,
    *,
    data: DataConfig,
    model: Any,
    private: bool | None = None,
    token: str | None = None,
    revision: str | None = None,
    commit_message: str = "Upload emulator",
    model_card: str | None = None,
) -> str:
    """Save ``emulator`` as a pretrained directory and upload it to the Hub model repo ``repo_id``.

    The repo is created if needed; ``private`` applies only then. Returns the
    commit's URL.
    """
    hub = _hub()
    api = hub.HfApi(token=token)
    api.create_repo(repo_id, private=private, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        folder = save_pretrained(emulator, tmp, data=data, model=model)
        (folder / "README.md").write_text(model_card or _model_card(repo_id, folder))
        commit = api.upload_folder(
            repo_id=repo_id,
            folder_path=folder,
            revision=revision,
            commit_message=commit_message,
        )
    return str(commit)


def _model_card(repo_id: str, folder: Path) -> str:
    config = yaml.safe_load((folder / CONFIG_NAME).read_text())
    model_type = config["model"].get("type", "samudra")
    return f"""---
library_name: samudra
tags:
- ocean
- climate
- emulator
---

# {repo_id}

A [Samudra](https://github.com/m2lines/Samudra) ocean emulator (model type `{model_type}`),
made with samudra {config["samudra_version"]}.

```python
import samudra as sam

emulator = sam.Emulator.from_pretrained("{repo_id}")
data = sam.OceanData.from_pretrained("{repo_id}")
forecast = emulator.forecast(data, steps=6)
```

`config.yaml` holds the data and model it was built with.
"""


def _local_directory(
    name_or_path: str | os.PathLike[str], *, revision: str | None, token: str | None
) -> Path:
    path = Path(name_or_path)
    if path.is_dir():
        return path
    if path.exists() or str(name_or_path).startswith((".", "/")):
        raise FileNotFoundError(
            f"{name_or_path} is not a pretrained emulator directory"
        )
    return Path(
        _hub().snapshot_download(str(name_or_path), revision=revision, token=token)
    )


def _config(directory: Path, *, trust_remote_code: bool) -> PretrainedConfig:
    from samudra.registry import import_plugins, load_entry_points

    raw = yaml.safe_load((directory / CONFIG_NAME).read_text())
    missing = []
    for requirement in raw.get("requires", []):
        name, _, _ = requirement.partition("==")
        try:
            importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            missing.append(requirement)
    if missing:
        raise ImportError(
            f"{directory} needs packages that aren't installed: {', '.join(missing)}"
        )
    load_entry_points()
    if raw.get("plugins"):
        if not trust_remote_code:
            files = ", ".join(str(directory / p) for p in raw["plugins"])
            raise ValueError(
                f"This emulator's types come from plugin files, which are code: {files}. "
                "Read them, then pass trust_remote_code=True to load them."
            )
        import_plugins(str(directory / p) for p in raw["plugins"])
    return PretrainedConfig.model_validate(raw)


def load_data(
    name_or_path: str | os.PathLike[str],
    *,
    revision: str | None = None,
    token: str | None = None,
    trust_remote_code: bool = False,
    data_root: str | os.PathLike[str] | None = None,
) -> "OceanData":
    """The data a pretrained emulator was built for: variables, statistics, masks and splits."""
    directory = _local_directory(name_or_path, revision=revision, token=token)
    config = _config(directory, trust_remote_code=trust_remote_code)
    root = LocalLocation(path=Path(data_root or Path.cwd()).expanduser().resolve())
    return config.data.build(root, include_inference=False)


def load_emulator(
    name_or_path: str | os.PathLike[str],
    *,
    data: "OceanData | None" = None,
    revision: str | None = None,
    token: str | None = None,
    trust_remote_code: bool = False,
    data_root: str | os.PathLike[str] | None = None,
) -> "Emulator":
    """A pretrained emulator, built for its data and holding its weights, in eval mode.

    Pass ``data`` (from ``load_data``) to reuse data already built; by default
    it is built from the config.
    """
    directory = _local_directory(name_or_path, revision=revision, token=token)
    config = _config(directory, trust_remote_code=trust_remote_code)
    if data is None:
        root = LocalLocation(path=Path(data_root or Path.cwd()).expanduser().resolve())
        data = config.data.build(root, include_inference=False)
    emulator = config.model.build(data)
    weights_file = directory / WEIGHTS_NAME
    state: dict[str, Any] = dict(_safetensors().load_file(weights_file))
    with _safetensors_open(weights_file) as opened:
        metadata = opened.metadata() or {}
    state.update(json.loads(metadata.get(_EXTRA_STATE_KEY, "{}")))
    emulator.load_state_dict(state)
    return emulator.eval()


def _safetensors_open(path: Path) -> Any:
    from safetensors import safe_open

    return safe_open(str(path), framework="pt")
