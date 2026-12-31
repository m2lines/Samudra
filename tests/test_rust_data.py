# SPDX-FileCopyrightText: 2026 Samudra Authors
#
# SPDX-License-Identifier: Apache-2.0

import dataclasses
import threading
import time
from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest
import torch
import xarray as xr

from samudra.datasets import TrainingWindows

pytest.importorskip("samudra_rust_loader")

import samudra.native_loader as native_loader
import samudra.rust_reader as rust_reader
from samudra.callbacks import Callback
from samudra.config import (
    InferenceDataLoadingConfig,
    Om4DataSourceConfig,
    Om4TimeConfig,
    RolloutCurriculum,
    RustDataLoadingConfig,
    TrainConfig,
    ValidationEvery,
)
from samudra.constants import build_om4_layout
from samudra.data import Loaders, OceanData
from samudra.datasets import TorchTrainDataset
from samudra.native_loader import CudaPrefetch, HostPrefetch, NativeBatchLoader
from samudra.native_reader import NativeOm4Reader, PhysicalVariable, build_om4_reader
from samudra.rust_reader import RustIoRuntime
from samudra.train import build_trainer
from samudra.utils.data import (
    CanonicalReadRequest,
    CanonicalSource,
    SourceTree,
    XarrayCanonicalReader,
)
from samudra.utils.location import LocalLocation, UnresolvedLocation
from samudra.utils.multiton import MultitonScope
from samudra.utils.samplers import DistributedEquivalenceGroupBatchSampler
from samudra.utils.train import collate_host_batches


def native_om4_source(source, location, runtime):
    xarray_reader = source.reader
    assert isinstance(xarray_reader, XarrayCanonicalReader)
    return dataclasses.replace(
        source,
        _reader=build_om4_reader(
            xarray_reader, location, source.data_layout, runtime, backend="rust"
        ),
    )


def reference_dataset(dataset):
    """Keep parity checks independent of the native I/O under test."""
    import copy

    def xarray_source(source):
        reader = source.reader
        assert isinstance(reader, NativeOm4Reader)
        return dataclasses.replace(source, _reader=reader.xarray_reader)

    windows = copy.copy(dataset.windows)
    windows.input_source = xarray_source(windows.input_source)
    windows.label_source = xarray_source(windows.label_source)
    return TorchTrainDataset(windows)


def rust_train_loader(
    *args: Any, max_concurrent_reads: int, **kwargs: Any
) -> NativeBatchLoader:
    del max_concurrent_reads
    datasets, *rest = args
    prefetch = (
        CudaPrefetch() if kwargs.pop("prefetch_to_device", False) else HostPrefetch()
    )
    return NativeBatchLoader(
        [dataset.windows for dataset in datasets], *rest, prefetch=prefetch, **kwargs
    )


def make_flat_om4_source(
    tmp_path: Path,
    *,
    prefix: str,
    lat_size: int,
    lon_size: int,
    scale: float = 1.0,
    offset: float = 0.0,
) -> CanonicalSource:
    layout = build_om4_layout(prognostic_vars_key="thetao_1", boundary_vars_key="hfds")
    time_size = 20
    coords = {
        "time": xr.date_range(
            "2000-01-01",
            periods=time_size,
            freq="5D",
            calendar="julian",
            use_cftime=True,
        ),
        "lat": np.linspace(-60, 60, lat_size),
        "lon": np.linspace(0, 270, lon_size),
    }
    prognostic = np.arange(time_size * lat_size * lon_size, dtype=np.float32).reshape(
        time_size, lat_size, lon_size
    ) * np.float32(scale) + np.float32(offset)
    boundary = prognostic * np.float32(0.5) + np.float32(7)
    data_vars: dict[str, tuple[tuple[str, ...], np.ndarray]] = {
        "thetao_0": (("time", "lat", "lon"), prognostic),
        "hfds": (("time", "lat", "lon"), boundary),
    }
    wet = np.ones((lat_size, lon_size), dtype=bool)
    for mask_name in ("mask_0",):
        data_vars[mask_name] = (("lat", "lon"), wet)
    data = xr.Dataset(data_vars, coords=coords)
    means = data[["thetao_0", "hfds"]].mean(("time", "lat", "lon"))
    stds = data[["thetao_0", "hfds"]].std(("time", "lat", "lon"))

    data_path = tmp_path / f"{prefix}data.zarr"
    means_path = tmp_path / f"{prefix}means.zarr"
    stds_path = tmp_path / f"{prefix}stds.zarr"
    data.to_zarr(data_path, mode="w", consolidated=True)
    means.to_zarr(means_path, mode="w", consolidated=True)
    stds.to_zarr(stds_path, mode="w", consolidated=True)

    source = CanonicalSource.from_datasets(
        data,
        means,
        stds,
        data_layout=layout,
        prognostic_var_names=layout.prognostic_var_names,
        boundary_var_names=layout.boundary_var_names,
    )
    return native_om4_source(source, LocalLocation(path=data_path), RustIoRuntime(2))


@pytest.fixture
def flat_om4_source(tmp_path):
    return make_flat_om4_source(
        tmp_path,
        prefix="",
        lat_size=3,
        lon_size=4,
    )


@pytest.fixture
def flat_om4_destination(tmp_path):
    return make_flat_om4_source(
        tmp_path,
        prefix="destination-",
        lat_size=2,
        lon_size=3,
        scale=-0.25,
        offset=100.0,
    )


@pytest.fixture
def compact_om4_source(tmp_path):
    prognostic_variables = [
        "thetao_0",
        "thetao_1",
        "thetao_2",
        "so_0",
        "so_1",
        "so_2",
        "zos",
    ]
    layout = dataclasses.replace(
        build_om4_layout(prognostic_vars_key="thetao_1", boundary_vars_key="hfds"),
        prognostic_var_names=prognostic_variables,
    )
    time_size = 20
    level_size = len(layout.depth_levels)
    lat_size, lon_size = 3, 4
    coords = {
        "time": xr.date_range(
            "2000-01-01",
            periods=time_size,
            freq="5D",
            calendar="julian",
            use_cftime=True,
        ),
        "lev": np.asarray(layout.depth_levels),
        "y": np.linspace(-60, 60, lat_size),
        "x": np.linspace(0, 270, lon_size),
    }
    depth = np.arange(
        time_size * level_size * lat_size * lon_size, dtype=np.float32
    ).reshape(time_size, level_size, lat_size, lon_size)
    thetao = depth * np.float32(0.25) - np.float32(12)
    salinity = depth * np.float32(0.05) + np.float32(30)
    surface = np.arange(time_size * lat_size * lon_size, dtype=np.float32).reshape(
        time_size, lat_size, lon_size
    )
    zos = surface * np.float32(0.02) - np.float32(1)
    boundary = surface * np.float32(-0.5) + np.float32(7)
    thetao[4, 1, 0, 2] = np.nan
    salinity[3, 2, 2, 1] = np.nan
    zos[3, 1, 2] = np.nan
    wetmask = np.ones((level_size, lat_size, lon_size), dtype=bool)
    wetmask[0, 0, 0] = False
    wetmask[1, 1, 1] = False
    wetmask[2, 2, 2] = False
    data = xr.Dataset(
        {
            "thetao": (
                ("lev", "time", "y", "x"),
                thetao.transpose(1, 0, 2, 3),
            ),
            "so": (
                ("lev", "time", "y", "x"),
                salinity.transpose(1, 0, 2, 3),
            ),
            "zos": (("time", "y", "x"), zos),
            "hfds": (("time", "y", "x"), boundary),
            "wetmask": (("lev", "y", "x"), wetmask),
        },
        coords=coords,
    )
    means = data[["thetao", "so", "zos", "hfds"]].mean(("time", "y", "x"))
    stds = data[["thetao", "so", "zos", "hfds"]].std(("time", "y", "x"))
    data_path = tmp_path / "compact-data.zarr"
    means_path = tmp_path / "compact-means.zarr"
    stds_path = tmp_path / "compact-stds.zarr"
    data.to_zarr(data_path, mode="w", consolidated=True)
    means.to_zarr(means_path, mode="w", consolidated=True)
    stds.to_zarr(stds_path, mode="w", consolidated=True)

    canonicalizer = Om4DataSourceConfig(
        train_time=Om4TimeConfig.model_validate(
            {"start": "2000-01-01", "end": "2000-01-31"}
        ),
        val_time=Om4TimeConfig.model_validate(
            {"start": "2000-02-01", "end": "2000-03-01"}
        ),
        data_location=UnresolvedLocation(path=str(data_path)),
        data_means_location=UnresolvedLocation(path=str(means_path)),
        data_stds_location=UnresolvedLocation(path=str(stds_path)),
        prognostic_vars_key="thetao_1",
        boundary_vars_key="hfds",
    )
    canonical, _ = canonicalizer.canonicalize_datasets(
        SourceTree.from_datasets(data, means=means, stds=stds)
    )
    canonical_data, canonical_means, canonical_stds = (
        canonical.data,
        canonical.means,
        canonical.stds,
    )
    source = CanonicalSource.from_datasets(
        canonical_data,
        canonical_means,
        canonical_stds,
        data_layout=layout,
        prognostic_var_names=layout.prognostic_var_names,
        boundary_var_names=layout.boundary_var_names,
    )
    return native_om4_source(source, LocalLocation(path=data_path), RustIoRuntime(2))


@pytest.mark.parametrize(
    ("input_steps", "output_steps"), [(1, 1), (2, 2), (3, 1), (3, 2)]
)
@pytest.mark.parametrize("steps", [1, 2])
@pytest.mark.parametrize("stride", [1, 2])
@pytest.mark.parametrize("normalize_before_mask", [True, False])
def test_compact_rust_loader_consumes_existing_prefetch_schedule(
    compact_om4_source, input_steps, output_steps, steps, stride, normalize_before_mask
):
    dataset = TorchTrainDataset(
        TrainingWindows(
            input_source=compact_om4_source,
            label_source=None,
            prognostic_var_names=compact_om4_source.data_layout.prognostic_var_names,
            boundary_var_names=compact_om4_source.data_layout.boundary_var_names,
            input_steps=input_steps,
            output_steps=output_steps,
            steps=steps,
            normalize_before_mask=normalize_before_mask,
            masked_fill_value=-1.0,
            stride=stride,
        )
    )
    schedule = [[3, 1], [0, 2]]
    loader = rust_train_loader(
        [dataset],
        schedule,
        torch.device("cpu"),
        max_concurrent_reads=2,
        prefetch_batches=2,
    )

    for actual, batch_indices in zip(loader, schedule):
        expected_raw = collate_host_batches(
            [reference_dataset(dataset)[index] for index in batch_indices]
        )
        expected = dataset.to_model_batch(expected_raw, torch.device("cpu"))
        for actual_step, expected_step in zip(actual.steps, expected.steps):
            for actual_tensor, expected_tensor in zip(
                actual_step.tensors(), expected_step.tensors(), strict=True
            ):
                torch.testing.assert_close(
                    actual_tensor, expected_tensor, rtol=0, atol=0, equal_nan=True
                )


def test_training_windows_overlapping_history_targets_and_last_window(flat_om4_source):
    dataset = TorchTrainDataset(
        TrainingWindows(
            input_source=flat_om4_source,
            label_source=None,
            prognostic_var_names=["thetao_0"],
            boundary_var_names=["hfds"],
            input_steps=3,
            output_steps=1,
            steps=2,
            stride=2,
            normalize_before_mask=True,
            masked_fill_value=0.0,
        )
    )
    assert len(dataset) == 12
    plan = dataset.windows.window_plan([0, 11])
    np.testing.assert_array_equal(
        plan.steps[0].input.request.time_indices, [[0, 2, 4], [11, 13, 15]]
    )
    np.testing.assert_array_equal(plan.steps[0].label.request.time_indices, [[6], [17]])
    np.testing.assert_array_equal(
        plan.steps[1].input.request.time_indices, [[2, 4, 6], [13, 15, 17]]
    )
    np.testing.assert_array_equal(plan.steps[1].label.request.time_indices, [[8], [19]])
    assert dataset.windows.ctx.label_mask.shape == (1, 1, 3, 4)
    with pytest.raises(IndexError, match="out of range"):
        dataset.windows.window_plan([12])


@pytest.mark.parametrize("source_fixture", ["flat_om4_source", "compact_om4_source"])
@pytest.mark.parametrize(
    "encoding",
    [
        {"scale_factor": 0.5},
        {"add_offset": 10.0},
        {"_FillValue": -9999.0},
        {"missing_value": -9999.0},
        {"missing_value": [np.nan, -9999.0]},
    ],
)
def test_native_source_rejects_cf_encoding_before_opening_reader(
    source_fixture, encoding, request, tmp_path, monkeypatch
):
    source = request.getfixturevalue(source_fixture)
    reader = source.reader
    with xr.open_zarr(reader.path, mask_and_scale=False) as physical:
        data = physical.load()
    variable = "thetao" if "thetao" in data else "thetao_0"
    encoded_path = tmp_path / "encoded.zarr"
    # Write actual encoding metadata: Xarray moves these keys from attrs to
    # encoding when the native adapter opens this physical store.
    data[variable].encoding.clear()
    data[variable].attrs.pop("_FillValue", None)
    if "missing_value" in encoding:
        data[variable].attrs.update(encoding)
        data.to_zarr(encoded_path, consolidated=True)
    else:
        data.to_zarr(encoded_path, encoding={variable: encoding}, consolidated=True)
    runtime = RustIoRuntime(1)

    def no_native_open():
        pytest.fail("Unsupported encoding reached native reader construction")

    monkeypatch.setattr(rust_reader, "_load_extension", no_native_open)
    with pytest.raises(ValueError, match="does not support CF encoding") as error:
        native_om4_source(
            dataclasses.replace(source, _reader=reader.xarray_reader),
            LocalLocation(path=encoded_path),
            runtime,
        )
    assert variable in str(error.value)
    assert next(iter(encoding)) in str(error.value)
    assert str(encoded_path) in str(error.value)
    assert "loading.type='cpu'" in str(error.value)


@pytest.mark.parametrize("source_fixture", ["flat_om4_source", "compact_om4_source"])
def test_native_source_allows_nan_fill_values(source_fixture, request, tmp_path):
    source = request.getfixturevalue(source_fixture)
    reader = source.reader
    with xr.open_zarr(reader.path, mask_and_scale=False) as physical:
        data = physical.load()
    variable = "thetao" if "thetao" in data else "thetao_0"
    data[variable].encoding.clear()
    data[variable].attrs.pop("_FillValue", None)
    encoded_path = tmp_path / "allowed-fill.zarr"
    data.to_zarr(
        encoded_path, encoding={variable: {"_FillValue": np.nan}}, consolidated=True
    )
    native = native_om4_source(
        dataclasses.replace(source, _reader=reader.xarray_reader),
        LocalLocation(path=encoded_path),
        RustIoRuntime(1),
    )
    times = np.array([0, 4], dtype=np.int64)
    actual = torch.from_numpy(native.read(times, ("thetao_0",)))
    np.testing.assert_array_equal(actual.numpy(), source.read(times, ["thetao_0"]))


def test_train_data_device_preparation_caches_static_tensors(flat_om4_source):
    dataset = TorchTrainDataset(
        TrainingWindows(
            input_source=flat_om4_source,
            label_source=None,
            prognostic_var_names=["thetao_0"],
            boundary_var_names=["hfds"],
            input_steps=1,
            output_steps=1,
            steps=1,
            normalize_before_mask=True,
            masked_fill_value=0.0,
        )
    )
    raw = collate_host_batches(
        [reference_dataset(dataset)[0], reference_dataset(dataset)[1]]
    )
    device = torch.device("cpu")

    first = dataset.to_model_batch(raw, device)
    cached_static = dict(dataset.preparer._input._device_static)
    cached_ctx = dataset.preparer._device_ctx[device]
    second = dataset.to_model_batch(raw, device)

    assert first.ctx is cached_ctx
    assert second.ctx is cached_ctx
    assert dataset.preparer._input._device_static.keys() == cached_static.keys()
    for key, expected in cached_static.items():
        assert all(
            actual is expected_tensor
            for actual, expected_tensor in zip(
                dataset.preparer._input._device_static[key], expected
            )
        )


def test_training_windows_exposes_shaped_full_rollout_plan(flat_om4_source):
    dataset = TorchTrainDataset(
        TrainingWindows(
            input_source=flat_om4_source,
            label_source=None,
            prognostic_var_names=["thetao_0"],
            boundary_var_names=["hfds"],
            input_steps=2,
            output_steps=2,
            steps=2,
            normalize_before_mask=True,
            masked_fill_value=0.0,
            stride=2,
        )
    )

    plan = dataset.windows.window_plan([2, 0])

    assert plan.dataset_id == dataset.id
    assert len(plan.steps) == 2
    np.testing.assert_array_equal(
        plan.steps[0].input.request.time_indices, [[2, 4], [0, 2]]
    )
    np.testing.assert_array_equal(
        plan.steps[0].label.request.time_indices, [[6, 8], [4, 6]]
    )
    np.testing.assert_array_equal(
        plan.steps[1].input.request.time_indices, [[6, 8], [4, 6]]
    )
    assert plan.steps[0].boundary.source is dataset.windows.input_source
    assert dataset.batch_compatibility_key == dataset.id
    assert not hasattr(dataset, "_device_static")


@pytest.mark.parametrize(
    ("input_steps", "output_steps"), [(1, 1), (2, 2), (3, 1), (3, 2)]
)
@pytest.mark.parametrize("steps", [1, 2])
@pytest.mark.parametrize("stride", [1, 2])
@pytest.mark.parametrize("normalize_before_mask", [True, False])
def test_rust_loader_consumes_existing_batch_schedule(
    flat_om4_source, input_steps, output_steps, steps, stride, normalize_before_mask
):
    dataset = TorchTrainDataset(
        TrainingWindows(
            input_source=flat_om4_source,
            label_source=None,
            prognostic_var_names=["thetao_0"],
            boundary_var_names=["hfds"],
            input_steps=input_steps,
            output_steps=output_steps,
            steps=steps,
            normalize_before_mask=normalize_before_mask,
            masked_fill_value=0.0,
            stride=stride,
        )
    )
    schedule = [[3, 1], [0, 2]]
    loader = rust_train_loader(
        [dataset],
        schedule,
        torch.device("cpu"),
        max_concurrent_reads=2,
        prefetch_batches=2,
    )

    actual_batches = list(loader)

    assert len(actual_batches) == len(schedule)
    assert len(loader) == len(schedule)
    assert not hasattr(loader, "_dataloader")
    for actual, batch_indices in zip(actual_batches, schedule):
        expected_raw = collate_host_batches(
            [reference_dataset(dataset)[index] for index in batch_indices]
        )
        expected = dataset.to_model_batch(expected_raw, torch.device("cpu"))
        for actual_step, expected_step in zip(actual.steps, expected.steps):
            for actual_tensor, expected_tensor in zip(
                actual_step.tensors(), expected_step.tensors(), strict=True
            ):
                torch.testing.assert_close(
                    actual_tensor, expected_tensor, rtol=0, atol=0, equal_nan=True
                )


def test_rust_loader_matches_cpu_with_separate_destination(
    flat_om4_source, flat_om4_destination
):
    dataset = TorchTrainDataset(
        TrainingWindows(
            input_source=flat_om4_source,
            label_source=flat_om4_destination,
            prognostic_var_names=["thetao_0"],
            boundary_var_names=["hfds"],
            input_steps=2,
            output_steps=2,
            steps=2,
            normalize_before_mask=False,
            masked_fill_value=-1.0,
            stride=2,
        )
    )
    batch_indices = [0, 2]
    loader = rust_train_loader(
        [dataset],
        [batch_indices],
        torch.device("cpu"),
        max_concurrent_reads=2,
        prefetch_batches=1,
    )

    actual = next(iter(loader))
    expected_raw = collate_host_batches(
        [reference_dataset(dataset)[index] for index in batch_indices]
    )
    expected = dataset.to_model_batch(expected_raw, torch.device("cpu"))

    for actual_step, expected_step in zip(actual.steps, expected.steps):
        for actual_tensor, expected_tensor in zip(
            actual_step.tensors(), expected_step.tensors(), strict=True
        ):
            torch.testing.assert_close(
                actual_tensor, expected_tensor, rtol=0, atol=0, equal_nan=True
            )


def test_rust_loader_deduplicates_full_rollout_before_preprocessing(
    flat_om4_source, monkeypatch
):
    dataset = TorchTrainDataset(
        TrainingWindows(
            input_source=flat_om4_source,
            label_source=None,
            prognostic_var_names=["thetao_0"],
            boundary_var_names=["hfds"],
            input_steps=2,
            output_steps=2,
            steps=2,
            normalize_before_mask=True,
            masked_fill_value=0.0,
            stride=1,
        )
    )
    loader = rust_train_loader(
        [dataset],
        [[0, 1]],
        torch.device("cpu"),
        max_concurrent_reads=2,
        prefetch_batches=1,
    )
    chunk_batch = loader._batch_readers[0].load_chunk_batch([0, 1])

    # The materialized layout would contain 24 planes: input, boundary, and
    # label each have two samples by two times for both rollout steps. The
    # unique plan retains only seven prognostic and five boundary time planes.
    assert sorted(group.shape[0] for group in chunk_batch.groups) == [5, 7]
    assert sum(group.shape[0] for group in chunk_batch.groups) == 12

    calls = 0
    preparer = loader._batch_readers[0].preparer
    original = preparer.normalize_and_mask_device_planes

    def record_preprocessing(*args, **kwargs):
        nonlocal calls
        calls += 1
        return original(*args, **kwargs)

    monkeypatch.setattr(
        preparer, "normalize_and_mask_device_planes", record_preprocessing
    )
    actual = next(iter(loader))
    expected_raw = collate_host_batches(
        [reference_dataset(dataset)[0], reference_dataset(dataset)[1]]
    )
    expected = dataset.to_model_batch(expected_raw, torch.device("cpu"))

    # Input and label share one unique prognostic transform; boundary uses the
    # other. Neither transform is repeated for each rollout step.
    assert calls == 2
    for actual_step, expected_step in zip(actual.steps, expected.steps):
        for actual_tensor, expected_tensor in zip(
            actual_step.tensors(), expected_step.tensors(), strict=True
        ):
            torch.testing.assert_close(
                actual_tensor, expected_tensor, rtol=0, atol=0, equal_nan=True
            )


def test_rust_loader_preserves_homogeneous_dataset_id_invariant(flat_om4_source):
    first = TorchTrainDataset(
        TrainingWindows(
            input_source=flat_om4_source,
            label_source=None,
            prognostic_var_names=["thetao_0"],
            boundary_var_names=["hfds"],
            input_steps=1,
            output_steps=1,
            steps=1,
            normalize_before_mask=True,
            masked_fill_value=0.0,
        )
    )
    second = TorchTrainDataset(
        TrainingWindows(
            input_source=flat_om4_source,
            label_source=None,
            prognostic_var_names=["thetao_0"],
            boundary_var_names=["hfds"],
            input_steps=1,
            output_steps=1,
            steps=1,
            normalize_before_mask=True,
            masked_fill_value=0.0,
        )
    )
    loader = rust_train_loader(
        [first, second],
        [[0, len(first)]],
        torch.device("cpu"),
        max_concurrent_reads=1,
        prefetch_batches=1,
    )

    with pytest.raises(AssertionError, match="heterogenous batches"):
        next(iter(loader))


def test_distributed_sampler_never_crosses_dataset_ids(flat_om4_source):
    datasets = [
        TorchTrainDataset(
            TrainingWindows(
                input_source=flat_om4_source,
                label_source=None,
                prognostic_var_names=["thetao_0"],
                boundary_var_names=["hfds"],
                input_steps=1,
                output_steps=1,
                steps=1,
                normalize_before_mask=True,
                masked_fill_value=0.0,
                stride=stride,
            )
        )
        for stride in (1, 2)
    ]

    schedules = []
    for rank in range(2):
        sampler = DistributedEquivalenceGroupBatchSampler(
            datasets=datasets,
            batch_size=4,
            num_replicas=2,
            rank=rank,
            shuffle=False,
            drop_last=False,
        )
        loader = rust_train_loader(
            datasets,
            sampler,
            torch.device("cpu"),
            max_concurrent_reads=1,
            prefetch_batches=1,
        )
        schedule = list(sampler)
        schedules.append(schedule)
        for batch_indices in schedule:
            loader._resolve_batch(batch_indices)

    assert len(schedules[0]) == len(schedules[1])


def test_rust_batch_reads_correct_times_after_time_slice(flat_om4_source):
    sliced = flat_om4_source.slice_time(
        Om4TimeConfig.model_validate({"start": "2000-01-11", "end": "2000-03-01"})
    )

    dataset = TorchTrainDataset(
        TrainingWindows(
            input_source=sliced,
            label_source=None,
            prognostic_var_names=["thetao_0"],
            boundary_var_names=["hfds"],
            input_steps=2,
            output_steps=2,
            steps=2,
            normalize_before_mask=True,
            masked_fill_value=0.0,
            stride=1,
        )
    )
    batch_indices = [0, 1]
    expected_raw = collate_host_batches(
        [reference_dataset(dataset)[index] for index in batch_indices]
    )
    expected = dataset.to_model_batch(expected_raw, torch.device("cpu"))
    loader = rust_train_loader(
        [dataset],
        [batch_indices],
        torch.device("cpu"),
        max_concurrent_reads=2,
        prefetch_batches=1,
    )
    actual = next(iter(loader))

    for actual_step, expected_step in zip(actual.steps, expected.steps):
        for actual_tensor, expected_tensor in zip(
            actual_step.tensors(), expected_step.tensors(), strict=True
        ):
            torch.testing.assert_close(
                actual_tensor, expected_tensor, rtol=0, atol=0, equal_nan=True
            )


def test_native_reader_maps_an_already_sliced_canonical_dataset(
    flat_om4_source,
):
    native_reader = cast(Any, flat_om4_source.reader)
    canonical = dataclasses.replace(
        flat_om4_source, _reader=native_reader.xarray_reader
    )
    sliced = canonical.slice_time(
        Om4TimeConfig.model_validate({"start": "2000-01-11", "end": "2000-03-01"})
    )
    native = native_om4_source(
        sliced,
        LocalLocation(path=Path(native_reader.path)),
        RustIoRuntime(2),
    )
    dataset = TorchTrainDataset(
        TrainingWindows(
            input_source=native,
            label_source=None,
            prognostic_var_names=["thetao_0"],
            boundary_var_names=["hfds"],
            input_steps=2,
            output_steps=2,
            steps=1,
            normalize_before_mask=True,
            masked_fill_value=0.0,
        )
    )
    indices = [0, 1]
    expected_raw = collate_host_batches(
        [reference_dataset(dataset)[index] for index in indices]
    )
    expected = dataset.to_model_batch(expected_raw, torch.device("cpu"))
    loader = rust_train_loader(
        [dataset],
        [indices],
        torch.device("cpu"),
        max_concurrent_reads=2,
        prefetch_batches=1,
    )

    actual = next(iter(loader))

    for actual_step, expected_step in zip(actual.steps, expected.steps, strict=True):
        for actual_tensor, expected_tensor in zip(
            actual_step.tensors(), expected_step.tensors(), strict=True
        ):
            torch.testing.assert_close(
                actual_tensor, expected_tensor, rtol=0, atol=0, equal_nan=True
            )


def test_trainer_selects_rust_loader_with_no_pytorch_workers(
    flat_om4_source, tmp_path, monkeypatch
):
    data_root = Path(cast(Any, flat_om4_source.reader).path).parent
    config_path = Path(__file__).resolve().parent / "configs/train_default.yaml"
    config = TrainConfig.from_yaml_and_cli(
        [
            str(config_path),
            "--experiment.data_root",
            str(data_root),
            "--experiment.base_output_dir",
            str(tmp_path / "outputs"),
            "--backend",
            "cpu",
        ]
    )
    config.data.sources = [
        Om4DataSourceConfig(
            train_time=Om4TimeConfig.model_validate(
                {"start": "2000-01-01", "end": "2000-02-10"}
            ),
            val_time=Om4TimeConfig.model_validate(
                {"start": "2000-02-15", "end": "2000-03-20"}
            ),
            data_location=UnresolvedLocation(path="data.zarr"),
            data_means_location=UnresolvedLocation(path="means.zarr"),
            data_stds_location=UnresolvedLocation(path="stds.zarr"),
            prognostic_vars_key="thetao_1",
            boundary_vars_key="hfds",
        )
    ]
    config.data.loading = RustDataLoadingConfig(
        prefetch_batches=2, max_concurrent_reads=2
    )
    config.data.inference_loading = InferenceDataLoadingConfig(num_workers=3)
    config.batch_size = 2
    config.data.strides = [1, 2]
    config.steps = RolloutCurriculum.model_validate(1)

    with MultitonScope():
        trainer = build_trainer(config)

        def no_torch_dataset(*args, **kwargs):
            pytest.fail("Native batch construction created a TorchTrainDataset")

        monkeypatch.setattr(TorchTrainDataset, "__init__", no_torch_dataset)
        trainer.init_data_loaders(config.stage_at(1))
        batch = next(iter(trainer.train_loader))

    assert isinstance(trainer.data, OceanData)
    assert trainer.data.bundle.inference_source is None
    assert isinstance(trainer.train_loader, NativeBatchLoader)
    assert isinstance(trainer.val_loader, NativeBatchLoader)
    assert not hasattr(trainer.train_loader, "_dataloader")
    assert len(trainer.train_loader._batch_readers) == 2
    assert isinstance(trainer.loaders, Loaders)
    for batch_indices in trainer.loaders.train_sampler:
        trainer.train_loader._resolve_batch(batch_indices)
    for batch_indices in trainer.loaders.val_sampler:
        trainer.val_loader._resolve_batch(batch_indices)
    assert len(batch) == 1


def test_trainer_selects_rust_loader_for_compact_om4(compact_om4_source, tmp_path):
    data_root = Path(cast(Any, compact_om4_source.reader).path).parent
    config_path = Path(__file__).resolve().parent / "configs/train_default.yaml"
    config = TrainConfig.from_yaml_and_cli(
        [
            str(config_path),
            "--experiment.data_root",
            str(data_root),
            "--experiment.base_output_dir",
            str(tmp_path / "outputs"),
            "--backend",
            "cpu",
        ]
    )
    config.data.sources = [
        Om4DataSourceConfig(
            train_time=Om4TimeConfig.model_validate(
                {"start": "2000-01-01", "end": "2000-02-10"}
            ),
            val_time=Om4TimeConfig.model_validate(
                {"start": "2000-02-15", "end": "2000-03-20"}
            ),
            data_location=UnresolvedLocation(path="compact-data.zarr"),
            data_means_location=UnresolvedLocation(path="compact-means.zarr"),
            data_stds_location=UnresolvedLocation(path="compact-stds.zarr"),
            prognostic_vars_key="thetao_1",
            boundary_vars_key="hfds",
        )
    ]
    config.data.loading = RustDataLoadingConfig(
        prefetch_batches=2, max_concurrent_reads=2
    )
    config.batch_size = 2
    config.data.strides = [1, 2]
    config.steps = RolloutCurriculum.model_validate(1)

    with MultitonScope():
        trainer = build_trainer(config)
        trainer.init_data_loaders(config.stage_at(1))
        batch = next(iter(trainer.train_loader))

    assert isinstance(trainer.train_loader, NativeBatchLoader)
    assert isinstance(trainer.val_loader, NativeBatchLoader)
    assert all(
        cast(NativeOm4Reader, dataset._input_reader)._reader_variables["thetao_0"]
        == PhysicalVariable("thetao", 0)
        for dataset in trainer.train_loader._batch_readers
    )
    assert len(batch) == 1


def test_rust_loader_validates_mid_epoch_while_training_is_paused(tmp_path):
    # Large enough for the test config's two-level U-Net.
    make_flat_om4_source(tmp_path, prefix="grid8-", lat_size=8, lon_size=8)
    config_path = Path(__file__).resolve().parent / "configs/train_default.yaml"
    config = TrainConfig.from_yaml_and_cli(
        [
            str(config_path),
            "--experiment.data_root",
            str(tmp_path),
            "--experiment.base_output_dir",
            str(tmp_path / "outputs"),
            "--backend",
            "cpu",
        ]
    )
    config.data.sources = [
        Om4DataSourceConfig(
            train_time=Om4TimeConfig.model_validate(
                {"start": "2000-01-01", "end": "2000-02-10"}
            ),
            val_time=Om4TimeConfig.model_validate(
                {"start": "2000-02-15", "end": "2000-03-20"}
            ),
            data_location=UnresolvedLocation(path="grid8-data.zarr"),
            data_means_location=UnresolvedLocation(path="grid8-means.zarr"),
            data_stds_location=UnresolvedLocation(path="grid8-stds.zarr"),
            prognostic_vars_key="thetao_1",
            boundary_vars_key="hfds",
        )
    ]
    config.data.loading = RustDataLoadingConfig(
        prefetch_batches=2, max_concurrent_reads=2
    )
    config.batch_size = 1
    config.epochs = 1
    config.debug = True
    config.steps = RolloutCurriculum.model_validate(1)
    config.validation_every = ValidationEvery(updates=1)

    class ValidatedBatches(Callback):
        count = 0

        def on_batch_end(self, trainer, end):
            self.count += "val/mean/loss" in end.logs

    validated = ValidatedBatches()
    with MultitonScope():
        trainer = build_trainer(config)
        trainer.callbacks.append(validated)
        trainer.fit()

    # A debug epoch trains up to 4 batches, each one update.
    assert validated.count == trainer.train_progress.optimizer_steps > 1


def test_rust_loader_prefetches_next_batch_during_consumption(
    flat_om4_source, monkeypatch
):
    dataset = TorchTrainDataset(
        TrainingWindows(
            input_source=flat_om4_source,
            label_source=None,
            prognostic_var_names=["thetao_0"],
            boundary_var_names=["hfds"],
            input_steps=1,
            output_steps=1,
            steps=1,
            normalize_before_mask=True,
            masked_fill_value=0.0,
        )
    )
    loader = rust_train_loader(
        [dataset],
        [[0], [1], [2]],
        torch.device("cpu"),
        max_concurrent_reads=1,
        prefetch_batches=2,
    )
    original_load = loader._batch_readers[0].load_chunk_batch
    second_started = threading.Event()
    call_count = 0

    def slow_load(indices, *, buffer_pool=None):
        nonlocal call_count
        call_count += 1
        if call_count == 2:
            second_started.set()
        time.sleep(0.03)
        return original_load(indices, buffer_pool=buffer_pool)

    monkeypatch.setattr(loader._batch_readers[0], "load_chunk_batch", slow_load)
    iterator = cast(Any, iter(loader))

    next(iterator)

    assert second_started.wait(timeout=0.2)
    assert len(iterator._host._pending) <= 2
    iterator.close()
    assert not any(
        thread.name.startswith("samudra-native-prefetch")
        for thread in threading.enumerate()
    )


def test_rust_loader_surfaces_prefetch_errors(flat_om4_source, monkeypatch):
    dataset = TorchTrainDataset(
        TrainingWindows(
            input_source=flat_om4_source,
            label_source=None,
            prognostic_var_names=["thetao_0"],
            boundary_var_names=["hfds"],
            input_steps=1,
            output_steps=1,
            steps=1,
            normalize_before_mask=True,
            masked_fill_value=0.0,
        )
    )
    loader = rust_train_loader(
        [dataset],
        [[0]],
        torch.device("cpu"),
        max_concurrent_reads=1,
        prefetch_batches=1,
    )

    def fail_load(_indices, **_kwargs):
        raise ValueError("intentional Rust producer failure")

    monkeypatch.setattr(loader._batch_readers[0], "load_chunk_batch", fail_load)

    with pytest.raises(ValueError, match="intentional Rust producer failure"):
        next(iter(loader))

    assert not any(
        thread.name.startswith("samudra-native-prefetch")
        for thread in threading.enumerate()
    )


def test_rust_loader_closes_prefetch_when_partial_iterator_is_abandoned(
    flat_om4_source,
):
    dataset = TorchTrainDataset(
        TrainingWindows(
            input_source=flat_om4_source,
            label_source=None,
            prognostic_var_names=["thetao_0"],
            boundary_var_names=["hfds"],
            input_steps=1,
            output_steps=1,
            steps=1,
            normalize_before_mask=True,
            masked_fill_value=0.0,
        )
    )
    loader = rust_train_loader(
        [dataset],
        [[0], [1], [2]],
        torch.device("cpu"),
        max_concurrent_reads=1,
        prefetch_batches=2,
    )

    next(iter(loader))

    assert loader._active_iterator is not None
    assert loader._active_iterator() is None
    assert not any(
        thread.name.startswith("samudra-native-prefetch")
        for thread in threading.enumerate()
    )


@pytest.mark.cuda
def test_rust_loader_reclaims_completed_pinned_prefetch_on_early_close(
    flat_om4_source, monkeypatch
):
    dataset = TorchTrainDataset(
        TrainingWindows(
            input_source=flat_om4_source,
            label_source=None,
            prognostic_var_names=["thetao_0"],
            boundary_var_names=["hfds"],
            input_steps=1,
            output_steps=1,
            steps=1,
            normalize_before_mask=True,
            masked_fill_value=0.0,
        )
    )
    loader = rust_train_loader(
        [dataset],
        [[0], [1], [2]],
        torch.device("cuda"),
        max_concurrent_reads=1,
        prefetch_batches=2,
    )
    acquired: list[int] = []
    released: list[int] = []
    assert loader._pinned_pool is not None
    original_acquire = loader._pinned_pool.acquire
    original_release = loader._pinned_pool.release_tensors

    def tracked_acquire(shape):
        tensor = original_acquire(shape)
        acquired.append(id(tensor))
        return tensor

    def tracked_release(tensors, event=None):
        released.extend(id(tensor) for tensor in tensors)
        return original_release(tensors, event)

    monkeypatch.setattr(loader._pinned_pool, "acquire", tracked_acquire)
    monkeypatch.setattr(loader._pinned_pool, "release_tensors", tracked_release)

    for _ in range(3):
        iterator = cast(Any, iter(loader))
        for future in iterator._host._pending:
            future.result()
        iterator.close()

    assert sorted(released) == sorted(acquired)
    assert len(set(acquired)) < len(acquired)


@pytest.mark.cuda
def test_rust_loader_reclaims_pinned_prefetch_after_producer_error(
    flat_om4_source, monkeypatch
):
    dataset = TorchTrainDataset(
        TrainingWindows(
            input_source=flat_om4_source,
            label_source=None,
            prognostic_var_names=["thetao_0"],
            boundary_var_names=["hfds"],
            input_steps=1,
            output_steps=1,
            steps=1,
            normalize_before_mask=True,
            masked_fill_value=0.0,
        )
    )
    loader = rust_train_loader(
        [dataset],
        [[0], [1]],
        torch.device("cuda"),
        max_concurrent_reads=1,
        prefetch_batches=2,
    )
    acquired: list[int] = []
    released: list[int] = []
    assert loader._pinned_pool is not None
    original_acquire = loader._pinned_pool.acquire
    original_release = loader._pinned_pool.release_tensors

    def tracked_acquire(shape):
        tensor = original_acquire(shape)
        acquired.append(id(tensor))
        return tensor

    def tracked_release(tensors, event=None):
        released.extend(id(tensor) for tensor in tensors)
        return original_release(tensors, event)

    monkeypatch.setattr(loader._pinned_pool, "acquire", tracked_acquire)
    monkeypatch.setattr(loader._pinned_pool, "release_tensors", tracked_release)
    original_load = loader._batch_readers[0].load_chunk_batch
    call_count = 0

    def fail_then_load(indices, **kwargs):
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            raise ValueError("intentional Rust producer failure")
        return original_load(indices, **kwargs)

    monkeypatch.setattr(loader._batch_readers[0], "load_chunk_batch", fail_then_load)

    with pytest.raises(ValueError, match="intentional Rust producer failure"):
        next(iter(loader))

    assert sorted(released) == sorted(acquired)


@pytest.mark.cuda
def test_rust_loader_prefetches_pinned_batch_on_dedicated_cuda_stream(
    flat_om4_source, monkeypatch
):
    dataset = TorchTrainDataset(
        TrainingWindows(
            input_source=flat_om4_source,
            label_source=None,
            prognostic_var_names=["thetao_0"],
            boundary_var_names=["hfds"],
            input_steps=2,
            output_steps=2,
            steps=2,
            normalize_before_mask=True,
            masked_fill_value=0.0,
        )
    )
    schedule = [[0, 1], [2, 3], [4, 5]]
    loader = rust_train_loader(
        [dataset],
        schedule,
        torch.device("cuda"),
        max_concurrent_reads=2,
        prefetch_batches=2,
        prefetch_to_device=True,
    )
    observed_streams = []
    observed_pinned = []
    pointers: list[int] = []
    assert loader._pinned_pool is not None
    original_acquire = loader._pinned_pool.acquire
    original_prepare = loader._prepare_batch

    def tracked_acquire(shape):
        tensor = original_acquire(shape)
        pointers.append(tensor.data_ptr())
        return tensor

    def record_prepare(loaded):
        _, raw = loaded
        observed_pinned.append(all(tensor.is_pinned() for tensor in raw.groups))
        observed_streams.append(torch.cuda.current_stream())
        torch.cuda._sleep(20_000_000)
        return original_prepare(loaded)

    monkeypatch.setattr(loader._pinned_pool, "acquire", tracked_acquire)
    monkeypatch.setattr(loader, "_prepare_batch", record_prepare)
    iterator = cast(Any, iter(loader))
    actual_batches = list(iterator)

    # __next__ enqueues batch N+1 before returning batch N to the model stream.
    assert observed_pinned == [True, True, True]
    assert all(stream != torch.cuda.default_stream() for stream in observed_streams)
    # The artificial stream delay keeps batch N's H2D copies active while the host
    # producer acquires batch N+1, so their two read-group buffers must be distinct.
    assert set(pointers[:2]).isdisjoint(pointers[2:4])
    for actual, batch_indices in zip(actual_batches, schedule):
        expected_raw = collate_host_batches(
            [reference_dataset(dataset)[index] for index in batch_indices]
        )
        expected = dataset.to_model_batch(expected_raw, torch.device("cpu"))
        assert actual.ctx.label_mask.device.type == "cuda"
        for actual_step, expected_step in zip(actual.steps, expected.steps):
            for actual_tensor, expected_tensor in zip(
                actual_step.tensors(), expected_step.tensors(), strict=True
            ):
                torch.testing.assert_close(
                    actual_tensor.cpu(),
                    expected_tensor,
                    rtol=0,
                    atol=0,
                    equal_nan=True,
                )
    iterator.close()


@pytest.mark.cuda
def test_rust_loader_reuses_pinned_buffers_after_cuda_event(
    flat_om4_source, monkeypatch
):
    dataset = TorchTrainDataset(
        TrainingWindows(
            input_source=flat_om4_source,
            label_source=None,
            prognostic_var_names=["thetao_0"],
            boundary_var_names=["hfds"],
            input_steps=1,
            output_steps=1,
            steps=1,
            normalize_before_mask=True,
            masked_fill_value=0.0,
        )
    )
    loader = rust_train_loader(
        [dataset],
        [[0, 1, 2, 3], [4], [5, 6], [7], [8, 9, 10], [11]],
        torch.device("cuda"),
        max_concurrent_reads=1,
        prefetch_batches=1,
        prefetch_to_device=True,
    )
    pointers: list[int] = []
    assert loader._pinned_pool is not None
    original_acquire = loader._pinned_pool.acquire

    def tracked_acquire(shape):
        tensor = original_acquire(shape)
        pointers.append(tensor.data_ptr())
        return tensor

    monkeypatch.setattr(loader._pinned_pool, "acquire", tracked_acquire)

    list(loader)
    torch.cuda.synchronize()
    probe = loader._pinned_pool.acquire((1,))
    loader._pinned_pool.release_tensors([probe])

    assert len(loader._pinned_pool._free) <= 3
    assert len(set(pointers)) < len(pointers)


@pytest.mark.parametrize(
    "device_type,device_prefetch,fail_at",
    [
        ("cpu", False, 1),
        pytest.param("cuda", False, 1, marks=pytest.mark.cuda),
        pytest.param("cuda", True, 1, marks=pytest.mark.cuda),
        pytest.param("cuda", True, 2, marks=pytest.mark.cuda),
    ],
)
def test_preparation_failure_closes_retained_iterator_and_releases_buffers(
    flat_om4_source, monkeypatch, device_type, device_prefetch, fail_at
):
    dataset = TorchTrainDataset(
        TrainingWindows(
            input_source=flat_om4_source,
            label_source=None,
            prognostic_var_names=["thetao_0"],
            boundary_var_names=["hfds"],
            input_steps=1,
            output_steps=1,
            steps=1,
            normalize_before_mask=True,
            masked_fill_value=0.0,
        )
    )
    loader = rust_train_loader(
        [dataset],
        [[0], [1], [2], [3]],
        torch.device(device_type),
        max_concurrent_reads=1,
        prefetch_batches=2,
        prefetch_to_device=device_prefetch,
    )
    # Retain host iterators and exceptions so destructors cannot make a missing
    # explicit cleanup path pass this test, including failure during iter(loader).
    hosts = []
    original_host_init = native_loader._HostPrefetchIterator.__init__

    def retain_host(host, *args):
        original_host_init(host, *args)
        hosts.append(host)

    monkeypatch.setattr(native_loader._HostPrefetchIterator, "__init__", retain_host)
    acquired: list[int] = []
    released: list[int] = []
    events: list[torch.cuda.Event | None] = []
    if loader._pinned_pool is not None:
        pool = loader._pinned_pool
        original_acquire = pool.acquire
        original_release = pool.release_tensors

        def acquire(shape):
            value = original_acquire(shape)
            acquired.append(id(value))
            return value

        def release(tensors, event=None):
            released.extend(id(value) for value in tensors)
            events.append(event)
            return original_release(tensors, event)

        monkeypatch.setattr(pool, "acquire", acquire)
        monkeypatch.setattr(pool, "release_tensors", release)

    original_prepare = loader._prepare_batch
    calls = 0

    def fail_after_preparing(loaded):
        nonlocal calls
        calls += 1
        result = original_prepare(loaded)
        if calls == fail_at:
            # Complete queued host reads explicitly; never depend on a sleep or
            # I/O speed to leave completed buffers for close() to reclaim.
            for future in list(hosts[0]._pending):
                future.result()
            raise ValueError("intentional batch preparation failure")
        return result

    monkeypatch.setattr(loader, "_prepare_batch", fail_after_preparing)
    iterator = None
    with pytest.raises(
        ValueError, match="intentional batch preparation failure"
    ) as error:
        iterator = iter(loader)
        next(iterator)
    assert str(error.value) == "intentional batch preparation failure"
    host = hosts[0]
    assert host._closed
    assert not host._pending
    assert not any(thread.is_alive() for thread in host._executor._threads)
    if iterator is not None:
        with pytest.raises(StopIteration):
            next(iterator)
    if device_type == "cuda":
        assert acquired
        assert sorted(acquired) == sorted(released)
        # Preparation queued GPU copies before failing, so current-batch buffers
        # must be released behind an event, not immediately recycled.
        assert sum(event is not None for event in events) == fail_at
        torch.cuda.synchronize()
    loader.close()


@pytest.mark.parametrize("source_fixture", ["flat_om4_source", "compact_om4_source"])
@pytest.mark.parametrize(
    "indices", [np.array(3), np.array([[4, 2], [2, 1]]), np.empty((0, 2), dtype=int)]
)
def test_native_ordinary_reads_use_the_configured_reader(
    source_fixture, indices, request, monkeypatch
):
    source = request.getfixturevalue(source_fixture).slice_time(
        Om4TimeConfig.model_validate({"start": "2000-01-06", "end": "2000-03-10"})
    )
    reader = cast(NativeOm4Reader, source.reader)
    channels = ("hfds", "thetao_0")
    expected = reader.xarray_reader.read(CanonicalReadRequest(indices, channels))

    def no_xarray_reads(*args, **kwargs):
        pytest.fail("Native canonical read fell back to Xarray")

    monkeypatch.setattr(type(reader.xarray_reader), "read", no_xarray_reads)
    np.testing.assert_array_equal(source.read(indices, channels), expected)


@pytest.mark.parametrize("source_fixture", ["flat_om4_source", "compact_om4_source"])
@pytest.mark.parametrize("indices", [np.array([4, 2, 2, 0]), np.empty(0, dtype=int)])
def test_native_bulk_reads_use_positions_in_the_current_time_slice(
    source_fixture, indices, request
):
    source = request.getfixturevalue(source_fixture).slice_time(
        Om4TimeConfig.model_validate({"start": "2000-01-06", "end": "2000-03-10"})
    )
    source = source.slice_time(
        Om4TimeConfig.model_validate({"start": "2000-01-16", "end": "2000-03-01"})
    )
    reader = cast(NativeOm4Reader, source.reader)
    channels = ("hfds", "thetao_0")
    expected = reader.xarray_reader.read(CanonicalReadRequest(indices, channels))
    output = np.full(expected.shape, np.nan, dtype=np.float32)

    reader.read_into(indices, channels, output)

    np.testing.assert_array_equal(output, expected)


def test_rust_source_serves_the_increment_rms(flat_om4_source, tmp_path):
    # The native reader serves statistics through its xarray reader, so the
    # residual head's scale is the same whichever loader reads the planes.
    tau = {"thetao_0": 0.25, "hfds": 0.5}
    rms = xr.Dataset({name: xr.DataArray(value) for name, value in tau.items()})
    rms.attrs["over"] = "wet"
    rms.to_zarr(tmp_path / "data_increment_rms.zarr")
    source_cfg = Om4DataSourceConfig(
        train_time=Om4TimeConfig.model_validate(
            {"start": "2000-01-01", "end": "2000-02-10"}
        ),
        val_time=Om4TimeConfig.model_validate(
            {"start": "2000-02-15", "end": "2000-03-20"}
        ),
        data_location=UnresolvedLocation(path="data.zarr"),
        data_means_location=UnresolvedLocation(path="means.zarr"),
        data_stds_location=UnresolvedLocation(path="stds.zarr"),
        prognostic_vars_key="thetao_1",
        boundary_vars_key="hfds",
    )
    source_cfg.require_increment_rms()
    source = source_cfg.build(
        LocalLocation(path=tmp_path),
        is_primary=True,
        include_inference=False,
        source_backend=RustDataLoadingConfig().build_source_backend(),
    ).train

    assert isinstance(source.reader, NativeOm4Reader)
    statistics = source.statistics(("thetao_0", "hfds"))
    np.testing.assert_allclose(
        statistics.normalized_increment_rms(),
        np.array([tau["thetao_0"], tau["hfds"]]) / statistics.std,
    )
