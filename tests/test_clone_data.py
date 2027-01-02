# SPDX-FileCopyrightText: 2026 Samudra Authors
#
# SPDX-License-Identifier: Apache-2.0

"""Tests for the script that copies the OM4 datasets."""

import argparse
import shutil
import uuid

import fsspec
import numpy as np
import pytest
import xarray as xr
from fsspec.implementations.memory import MemoryFileSystem

from scripts import clone_data

STORES = ("OM4", "OM4_means", "OM4_stds", "OM4_increment_rms")
STEPS = 10


@pytest.fixture
def bucket():
    """The URL of an empty directory in memory, which zarr reads as it reads https."""
    url = f"memory://{uuid.uuid4().hex}"
    yield url
    fs, path = fsspec.url_to_fs(url)
    if fs.exists(path):
        fs.rm(path, recursive=True)


@pytest.fixture
def source(bucket):
    """A small release: one chunk per time step, and a mask without a fill value."""
    field = np.arange(STEPS * 6, dtype="float32").reshape(STEPS, 2, 3)
    om4 = xr.Dataset(
        {
            "zos": (("time", "lat", "lon"), field),
            "mask_0": (("lat", "lon"), np.array([[0, 1, 1], [1, 0, 1]], dtype="int8")),
        },
        coords={"lev": [2.5, 10.0]},
    )
    om4.chunk(time=1).to_zarr(f"{bucket}/source/OM4.zarr", zarr_format=2)
    for name in STORES[1:]:
        xr.Dataset({"zos": 1.5}).to_zarr(f"{bucket}/source/{name}.zarr", zarr_format=2)
    return f"{bucket}/source"


@pytest.fixture
def reads(monkeypatch):
    """The paths read so far.

    The first ``reads.timeouts`` reads of a path that ends with an entry of ``reads.failing`` time out.
    """

    class Reads(list):
        failing: tuple[str, ...] = ()
        timeouts: float = float("inf")

    seen = Reads()
    cat_file = MemoryFileSystem.cat_file

    def read(self, path, *args, **kwargs):
        seen.append(path)
        if path.endswith(seen.failing) and seen.count(path) <= seen.timeouts:
            raise TimeoutError(path)
        return cat_file(self, path, *args, **kwargs)

    monkeypatch.setattr(MemoryFileSystem, "cat_file", read)
    retrying = clone_data.robust_load.retry  # type: ignore[attr-defined]
    monkeypatch.setattr(retrying, "sleep", lambda seconds: None)
    return seen


def clone(source, dest, **changes):
    """Run the script's ``main`` with its defaults and ``changes``."""
    defaults = dict(
        time_start=0,
        time_end=None,
        write_time_chunks=1,
        compact_variables=False,
        local_cluster=False,
    )
    arguments = {**defaults, **changes}
    clone_data.main(argparse.Namespace(source=source, dest=str(dest), **arguments))


def assert_complete(source, dest, steps=slice(None)):
    for name in STORES:
        expected = xr.open_dataset(f"{source}/{name}.zarr", engine="zarr")
        if name == "OM4":
            expected = expected.isel(time=steps)
        actual = xr.open_dataset(f"{dest}/{name}.zarr", engine="zarr")
        xr.testing.assert_identical(actual.load(), expected.load())


@pytest.mark.parametrize(
    "chunk", ["OM4.zarr/zos/3.0.0", "OM4.zarr/mask_0/0.0", "OM4_stds.zarr/zos/0"]
)
@pytest.mark.parametrize("scheme", ["", "file://"])
def test_a_read_that_times_out_stops_the_copy(source, reads, tmp_path, scheme, chunk):
    dest = f"{scheme}{tmp_path}"
    reads.failing = (chunk,)
    with pytest.raises(TimeoutError):
        clone(source, dest)
    assert not (tmp_path / chunk.split("/")[0]).exists()

    reads.failing = ()
    for store in tmp_path.iterdir():
        shutil.rmtree(store)
    clone(source, dest)
    assert_complete(source, tmp_path)
    assert not list(tmp_path.glob("*.partial"))


def test_a_read_that_times_out_three_times_is_tried_again(source, reads, tmp_path):
    reads.failing = ("OM4.zarr/zos/3.0.0", "OM4.zarr/mask_0/0.0", "OM4_stds.zarr/zos/0")
    reads.timeouts = 3
    clone(source, tmp_path)
    assert [sum(p.endswith(chunk) for p in reads) for chunk in reads.failing] == [4] * 3
    assert_complete(source, tmp_path)


def test_only_the_chunks_of_the_slice_are_read(source, reads, tmp_path):
    clone(source, tmp_path, time_start=4, time_end=6)
    chunks = {path.rsplit("/", 1)[1] for path in reads if "/OM4.zarr/zos/" in path}
    assert {c for c in chunks if c[0] != "."} == {"4.0.0", "5.0.0"}
    assert_complete(source, tmp_path, slice(4, 6))


def test_a_chunk_that_was_never_written_is_filled(source, tmp_path):
    fs, path = fsspec.url_to_fs(f"{source}/OM4.zarr")
    fs.rm_file(f"{path}/zos/2.0.0")
    clone(source, tmp_path)
    zos = xr.open_dataset(tmp_path / "OM4.zarr", engine="zarr").zos
    assert np.isnan(zos.values).all(axis=(1, 2)).tolist() == [
        step == 2 for step in range(STEPS)
    ]


def test_a_remote_copy_is_written_under_its_own_name(source, bucket, reads):
    fs, dest = fsspec.url_to_fs(f"{bucket}/dest")
    reads.failing = ("source/OM4.zarr/zos/3.0.0",)
    with pytest.raises(TimeoutError):
        clone(source, f"{bucket}/dest")
    assert fs.glob(f"{dest}/*") == [f"{dest}/OM4.zarr"]

    reads.failing = ()
    fs.rm(dest, recursive=True)
    clone(source, f"{bucket}/dest")
    assert not fs.glob(f"{dest}/*.partial")
    assert_complete(source, f"{bucket}/dest")


@pytest.mark.parametrize("name", ["OM4.zarr", "OM4_stds.zarr", "OM4.zarr.partial"])
def test_an_existing_copy_is_refused_before_anything_is_read(
    source, reads, tmp_path, name
):
    (tmp_path / name).mkdir()
    with pytest.raises(FileExistsError, match=name):
        clone(source, tmp_path)
    assert not reads
    assert [path.name for path in tmp_path.iterdir()] == [name]


def test_two_runs_never_write_the_same_partial_copy(source, tmp_path, monkeypatch):
    other = tmp_path / "OM4.zarr.partial"
    # The other run starts to write after this one has looked at the destination.
    monkeypatch.setattr(
        clone_data, "robust_load", lambda variable: other.mkdir(exist_ok=True)
    )
    with pytest.raises(FileExistsError, match="OM4.zarr.partial"):
        clone(source, tmp_path)
    assert other.is_dir()
    assert not list(other.iterdir())
