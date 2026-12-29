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
from fixtures import ROOT, _inputs, _tiny_control

from samudra.emulator import Emulator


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
