# SPDX-FileCopyrightText: 2026 Samudra Authors
#
# SPDX-License-Identifier: Apache-2.0

"""What the experiment's tests share: a tiny control, its inputs, the data a
model's build reads, and the mock OM4 data the root test suite caches.

Not a conftest.py: the root suite's tests/ is on pytest's pythonpath, so
`import conftest` would find its conftest instead.

    uv run pytest experiments/lstm-vs-samudra2
"""

import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest
import torch

from samudra.config import SamudraConfig
from samudra.emulator import Emulator

CHANNELS, FORCING, GRID = 3, 2, (24, 48)
ROOT = Path(__file__).parents[2]
CTX = cast(Any, None)  # The tiny networks use no grid context.
# The control's U-Net at toy size; the tiny grid is too narrow for dilation 8.
TINY_UNET = {
    "ch_width": [8, 12, 16, 16],
    "dilation": [1, 1, 1, 1],
    "core_block": {"block_type": "conv_next_block", "norm": "batch"},
}
# What a model's build reads of the data, for two-step inputs.
DATA = cast(
    Any,
    SimpleNamespace(
        layout=SimpleNamespace(
            prognostic_var_names=["x"] * CHANNELS,
            boundary_var_names=["f"] * FORCING,
            grid_type="gaussian",
        ),
        input_steps=2,
        output_steps=1,
        out_channels=CHANNELS,
        masked_fill_value=0.0,
        normalize_before_mask=True,
        train_sources=[SimpleNamespace(grid_size=GRID)],
    ),
)


def tiny_control() -> Emulator:
    """The control's kind of emulator, a Samudra U-Net, at toy size."""
    torch.manual_seed(0)
    config = SamudraConfig.model_validate({"checkpointing": None, "unet": TINY_UNET})
    return config.build(DATA)


def inputs(seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    """A batch of two histories and forcings, two steps each."""
    generator = torch.Generator().manual_seed(seed)
    history = torch.randn(2, 2 * CHANNELS, *GRID, generator=generator)
    forcing = torch.randn(2, 2 * FORCING, *GRID, generator=generator)
    return history, forcing


def carried(emulator: Emulator, steps: int = 3) -> list[Any]:
    """The memory an emulator hands on after each of ``steps`` calls."""
    history, forcing = inputs(0)
    state = emulator.start(history, CTX)
    seen = []
    with torch.no_grad():
        for _ in range(steps):
            _, memory = emulator.predict(state, forcing, CTX)
            seen.append(memory)
            state = type(state)(history, memory)
    return seen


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
