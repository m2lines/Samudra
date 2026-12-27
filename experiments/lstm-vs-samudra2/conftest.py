# SPDX-FileCopyrightText: 2026 Samudra Authors
#
# SPDX-License-Identifier: Apache-2.0

"""Fixtures the experiment's tests share: a tiny control, its inputs, and the
mock OM4 data the root test suite caches.
"""

import os
from collections.abc import Callable
from pathlib import Path

import pytest
import torch

from samudra.config import SamudraConfig
from samudra.emulator import Emulator

CHANNELS, FORCING, GRID = 3, 2, (24, 48)
ROOT = Path(__file__).parents[2]


def _tiny_control() -> Emulator:
    """The control's kind of emulator, a residual Samudra U-Net, at toy size."""
    torch.manual_seed(0)
    config = SamudraConfig.model_validate(
        {
            "checkpointing": None,
            "unet": {
                "ch_width": [8, 12, 16, 16],
                "dilation": [1, 1, 1, 1],  # The tiny grid is too narrow for 8.
                "core_block": {"block_type": "conv_next_block", "norm": "batch"},
            },
        }
    )
    network = config.build_network(
        prog_channels=2 * CHANNELS,
        boundary_channels=2 * FORCING,
        out_channels=CHANNELS,
        input_steps=2,
        grid_sizes=[GRID],
    )
    return Emulator(network, out_channels=CHANNELS, input_steps=2)


def _inputs(seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    """A batch of two histories and forcings, two steps each."""
    generator = torch.Generator().manual_seed(seed)
    history = torch.randn(2, 2 * CHANNELS, *GRID, generator=generator)
    forcing = torch.randn(2, 2 * FORCING, *GRID, generator=generator)
    return history, forcing


@pytest.fixture
def make_control() -> Callable[[], Emulator]:
    return _tiny_control


@pytest.fixture
def make_inputs() -> Callable[[int], tuple[torch.Tensor, torch.Tensor]]:
    return _inputs


@pytest.fixture
def mock_om4() -> Path:
    """The mock OM4 data; a root test (e.g. tests/test_trainer.py) builds it."""
    root = (
        Path(os.environ["SAMUDRA_TEST_DATA_CACHE"]).expanduser() / "v1"
        if "SAMUDRA_TEST_DATA_CACHE" in os.environ
        else ROOT / ".data_cache"
    )
    path = root / "mock-om4"
    if not path.exists():
        pytest.skip("mock OM4 data not cached")
    return path


@pytest.fixture
def mock_overrides(mock_om4: Path, tmp_path: Path) -> list[str]:
    """Config overrides for a training run and forecast on the mock data, on the CPU."""
    return [
        f"--experiment.data_root={mock_om4}",
        f"--experiment.base_output_dir={tmp_path}",
        "--backend=cpu",
        "--data.loading.num_workers=0",
        "--data.inference_loading.num_workers=0",
        "--data.inference_loading.persistent_workers=false",
    ]
