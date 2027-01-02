# SPDX-FileCopyrightText: 2026 Samudra Authors
#
# SPDX-License-Identifier: Apache-2.0

import os
import pathlib
from collections.abc import Generator

import numpy as np
import pytest
import torch
import xarray as xr
from samudra_verification.profiles import (
    configure_profiles,
    register_torch_random,
    tag_project_items,
)

from samudra.config import TrainBackendConfig, TrainConfig
from samudra.geometry import Geometry
from samudra.testing import TEST_DATA_LAYOUT as TEST_DATA_LAYOUT
from samudra.testing import TEST_FULL_DATA_LAYOUT as TEST_FULL_DATA_LAYOUT
from samudra.testing import DataSourceDims as DataSourceDims
from samudra.testing import cached_mock_source as cached_data_source
from samudra.testing import canonicalize_mock_om4 as canonicalize_mock_om4
from samudra.train import Trainer
from samudra.utils.ctx import BatchGrid, StepContext
from samudra.utils.data import CanonicalSource, Masks
from samudra.utils.multiton import MultitonScope
from samudra.variables import Variables

configure_profiles(default_profile="unit")
register_torch_random()


def pytest_collection_modifyitems(items):
    tag_project_items(items, project="samudra", root=pathlib.Path(__file__).parent)


REMOTE_DATA = "https://nyu1.osn.mghpcc.org/m2lines-pubs/Samudra/"
# Test-only config fixtures live alongside the tests (they aren't shipped in the
# wheel, unlike the presets under src/samudra/configs).
TEST_CONFIGS_DIR = pathlib.Path(__file__).parent / "configs"
DEFAULT_CONFIG = "train_default.yaml"
SAMUDRA_MULTI_CONFIG = "train_samudra_multi.yaml"
ALL_CONFIGS = [DEFAULT_CONFIG, "train_default_2step.yaml", SAMUDRA_MULTI_CONFIG]
TEST_DATA_CACHE_VERSION = "v1"


TrainPair = tuple[TrainConfig, Trainer]


def cache_dir(pytestconfig: pytest.Config) -> pathlib.Path:
    if shared_cache := os.environ.get("SAMUDRA_TEST_DATA_CACHE"):
        dir = pathlib.Path(shared_cache).expanduser() / TEST_DATA_CACHE_VERSION
    else:
        dir = pytestconfig.rootpath / ".data_cache"
    dir.mkdir(parents=True, exist_ok=True)
    return dir


@pytest.fixture(scope="session", params=ALL_CONFIGS)
def config_name(request: pytest.FixtureRequest) -> str:
    return request.param


@pytest.fixture(scope="session", params=[0, 1], ids=lambda x: f"hist{x}")
def history(request: pytest.FixtureRequest) -> int:
    return request.param


# Run a test for both CPU and GPU, and allows selecting or skipping CUDA tests.
@pytest.fixture(
    params=["cpu", pytest.param("cuda", marks=pytest.mark.cuda)], scope="session"
)
def backend(request) -> TrainBackendConfig:
    return request.param


@pytest.fixture(scope="session", params=["mock", "mock-om4", "compact"])
def data_source(request, pytestconfig) -> CanonicalSource:
    """Returns remote and in-memory `xarray.Dataset`s for tests."""
    return cached_data_source(cache_dir(pytestconfig), request.param)


@pytest.fixture(scope="session", params=[[]])
def extra_config_args(request) -> list[str]:
    return request.param


_NEXT_TEST_ID = 0


def unique_test_name(config_name: str, pytestconfig: pytest.Config) -> str:
    global _NEXT_TEST_ID
    _NEXT_TEST_ID += 1
    worker_id = getattr(pytestconfig, "workerinput", {}).get("workerid", "local")
    return f"test_{worker_id}_{config_name}_{_NEXT_TEST_ID}"


@pytest.fixture(scope="function")
def train_config(
    data_source: CanonicalSource,
    pytestconfig: pytest.Config,
    config_name: str,
    backend: TrainBackendConfig,
    extra_config_args: list[str],
) -> TrainConfig:
    """
    This fixture is used to create a config/trainer pair for each possible
    configuration.
    """
    cache = cache_dir(pytestconfig)
    assert (cache / data_source.name).exists(), (
        "Expected cache to be created by data_source fixture"
    )

    # Open default training script; modify it as necessary.
    train_config = TrainConfig.from_yaml_and_cli(
        [
            # file to read
            str(TEST_CONFIGS_DIR / config_name),
            "--experiment.data_root",
            str(cache / data_source.name),
            "--backend",
            backend,
            "--experiment.name",
            # we make a unique name to avoid collisions on disk for output files
            unique_test_name(config_name, pytestconfig),
        ]
        + extra_config_args
    )

    return train_config


@pytest.fixture(scope="function")
def trainer_pair(
    train_config,
    request,
    config_name: str,
) -> Generator[tuple[TrainConfig, Trainer], None, None]:
    """Provides a state-scoped config and trainer for tests."""
    with MultitonScope():
        trainer = Trainer.from_config(train_config)

        # cur_step will set the number of pairs in the input/output sample
        trainer.init_data_loaders(train_config.stage_at(1))

        yield train_config, trainer


@pytest.fixture
def dummy_source():
    h, w = 4, 8
    coords = {"lat": np.arange(h), "lon": np.arange(w)}
    data = xr.Dataset(
        {
            "thetao_0": (("lat", "lon"), np.zeros((h, w))),
            "hfds": (("lat", "lon"), np.zeros((h, w))),
        },
        coords=coords,
    )
    masks = Masks(torch.ones(1, h, w), torch.ones(h, w))
    source = CanonicalSource.from_canonical_datasets(
        name="dummy",
        data=data,
        means=data.mean(dim=["lat", "lon"]),
        stds=data.std(dim=["lat", "lon"]),
        masks=masks,
        data_layout=TEST_DATA_LAYOUT,
    )
    yield source


def make_step_context(
    label_mask: torch.Tensor,
    input_resolution_cpu: tuple[torch.Tensor, torch.Tensor] | None = None,
    output_resolution_cpu: tuple[torch.Tensor, torch.Tensor] | None = None,
    *,
    output_steps: int = 1,
    input_steps: int = 1,
) -> StepContext:
    """A ``StepContext`` whose ``label_mask`` is ``label_mask``, ``(output_steps *
    channels, y, x)``, on a rectilinear grid with the given 1-D axes (evenly
    spaced ones by default).

    Each prognostic channel ``v_k`` sits on its own depth level ``k``, so any
    per-channel mask fits; the steps' masks must repeat. Tests that build
    batches by hand use it where the data would build the context.
    """
    channels, ny, nx = label_mask.shape
    if channels % output_steps:
        raise ValueError(f"{channels} channels aren't {output_steps} steps")
    per_step = channels // output_steps
    wet = label_mask.bool()[:per_step]
    if not torch.equal(label_mask.bool(), wet.repeat(output_steps, 1, 1)):
        raise ValueError("each output step's mask must be the same")
    if input_resolution_cpu is None:
        lat = torch.linspace(-80.0, 80.0, ny)
        lon = torch.arange(nx) * (360.0 / nx)
        input_resolution_cpu = (lat, lon)
    output_resolution_cpu = output_resolution_cpu or input_resolution_cpu
    lat, lon = output_resolution_cpu
    names = [f"v_{k}" for k in range(per_step)]
    return StepContext(
        geometry=Geometry.from_grid(
            lat=lat,
            lon=lon,
            wet=wet,
            thickness=[1.0] * per_step,
            grid_type="gaussian",
            # Unit areas: hand-built grids can be a single cell, which has no
            # spacing to find its edges from.
            area=torch.ones(ny, nx),
        ),
        variables=Variables.of(
            prognostic=names,
            forcing=["f"],
            input_steps=input_steps,
            output_steps=output_steps,
        ),
        grid=BatchGrid(input_resolution_cpu, output_resolution_cpu),
    )
