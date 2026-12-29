# SPDX-FileCopyrightText: 2026 Samudra Authors
#
# SPDX-License-Identifier: Apache-2.0

"""What the experiment's tests share: a tiny control and its inputs, the data
a model's build reads, and an end-to-end training run on the mock data.
"""

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import torch
import yaml

from samudra.config import SamudraConfig, TrainConfig
from samudra.emulator import Emulator
from samudra.train import run_training

CHANNELS, FORCING, GRID = 3, 2, (24, 48)
ROOT = Path(__file__).parents[2]
# The control's U-Net at toy size; the tiny grid is too narrow for dilation 8.
TINY_UNET = {
    "ch_width": [8, 12, 16, 16],
    "dilation": [1, 1, 1, 1],
    "core_block": {"block_type": "conv_next_block", "norm": "batch"},
}
# What a model's build reads of the data, for these inputs.
DATA = SimpleNamespace(
    layout=SimpleNamespace(
        prognostic_var_names=["x"] * CHANNELS, boundary_var_names=["f"] * FORCING
    ),
    input_steps=2,
    out_channels=CHANNELS,
    train_sources=[SimpleNamespace(grid_size=GRID)],
)


def _tiny_control() -> Emulator:
    """The control's kind of emulator, a Samudra U-Net, at toy size."""
    torch.manual_seed(0)
    config = SamudraConfig.model_validate({"checkpointing": None, "unet": TINY_UNET})
    return config.build(DATA)  # type: ignore[arg-type]


def _inputs(seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    """A batch of two histories and forcings, two steps each."""
    generator = torch.Generator().manual_seed(seed)
    history = torch.randn(2, 2 * CHANNELS, *GRID, generator=generator)
    forcing = torch.randn(2, 2 * FORCING, *GRID, generator=generator)
    return history, forcing


def train_and_save(
    tmp_path: Path, overrides: list[str], plugin: str, model: dict[str, Any]
) -> Path:
    """Train ``model`` on the mock data, as ``samudra train`` does with a
    config that lists ``plugin``; the run's directory.

    The plugin goes in the YAML: the command line can't name plugins.
    """
    with open(ROOT / "tests" / "configs" / "train_default.yaml") as f:
        values = yaml.safe_load(f)
    values["plugins"] = [plugin]
    values["model"] = model
    path = tmp_path / "train.yaml"
    path.write_text(yaml.safe_dump(values))
    cfg = TrainConfig.from_yaml_and_cli([str(path), *overrides])
    cfg.prepare_output_dirs()
    run_training(cfg)
    return cfg.experiment.output_dir
