# SPDX-FileCopyrightText: 2026 Samudra Authors
#
# SPDX-License-Identifier: Apache-2.0

"""Script to clone remote Oceans Emulator data locally."""
# /// script
# requires-python = ">=3.12"
# dependencies = [
#   "xarray[io]",
#   "zarr<3",
#   "dask",
#   "requests",
#   "aiohttp",
#   "gcsfs",
#   "numcodecs>=0.15",
#   "distributed",
#   "tenacity",
#   "samudra",
# ]
#
# [tool.uv.sources]
# samudra = { path = "../" }
# ///

import argparse
import os
import pathlib

import fsspec
import xarray as xr
from dask.distributed import Client, LocalCluster, progress
from fsspec.implementations.local import LocalFileSystem
from tenacity import retry, stop_after_attempt, wait_exponential
from zarr.storage import FSStore  # type: ignore[import-untyped]

from samudra.utils.data import compact_dataset

DEFAULT_DATA_ROOT = (
    "https://nyu1.osn.mghpcc.org/m2lines-pubs/Samudra/v2026-09/om4_onedeg/"
)


def source_store(root: str, name: str) -> str:
    """Return the Zarr store URL for a named dataset under ``root``."""
    return f"{root.rstrip('/')}/{name}.zarr"


def is_remote(path: str) -> bool:
    """Return whether ``path`` is a URL rather than a local path."""
    return "://" in path


robust = retry(stop=stop_after_attempt(5), wait=wait_exponential(max=30), reraise=True)


@robust
def robust_open_dataset(target: str, **kwargs) -> xr.Dataset:
    """Open ``target``, retrying transient failures; raise the last error after five tries."""
    if is_remote(target):
        # By default zarr takes any OSError, a timeout included, for a chunk that
        # was never written, and fills it in. Only a missing object is one.
        store = FSStore(target, mode="r", exceptions=(KeyError,))
        return xr.open_dataset(store, **kwargs)
    return xr.open_dataset(target, **kwargs)


@robust
def robust_load(variable: xr.Variable) -> None:
    """Read ``variable`` into memory, retrying as ``robust_open_dataset`` does."""
    variable.load()


def write_store(data: xr.Dataset, target: str, client: Client) -> None:
    """Write ``data`` to ``target``, trying each failed chunk up to three more times.

    On the local file system the copy is called ``<target>.partial`` until it is complete.
    """
    fs, path = fsspec.url_to_fs(target)
    is_local = isinstance(fs, LocalFileSystem)
    if is_local:
        target = f"{path}.partial"
        # Fails when another run has made it, so that two runs never share one.
        os.makedirs(target)
    delayed = data.to_zarr(target, zarr_format=2, compute=False)
    write = client.compute(delayed, retries=3)
    progress(write, notebook=False)
    write.result()
    if is_local:
        os.rename(target, path)


def main(args: argparse.Namespace) -> None:
    """Clones slice of Samudra data at the `dest_root` directory."""
    # Only the distributed scheduler retries; dask's own ignores ``retries``.
    with (
        LocalCluster(processes=args.local_cluster) as cluster,
        cluster.get_client() as client,
    ):
        clone(args, client)


def clone(args: argparse.Namespace, client: Client) -> None:
    """Copy each dataset with ``client``."""
    # Ensure the path/to/dest exists
    if not is_remote(args.dest):
        pathlib.Path(args.dest).mkdir(parents=True, exist_ok=True)

    names = ("OM4", "OM4_means", "OM4_stds", "OM4_increment_rms")
    for name in names:
        fs, target = fsspec.url_to_fs(os.path.join(args.dest, f"{name}.zarr"))
        for path in (target, f"{target}.partial"):
            if fs.exists(path):
                raise FileExistsError(
                    f"{path} already exists: delete it to copy it again"
                )

    time_slice = slice(args.time_start, args.time_end)
    output_chunks = dict(time=args.write_time_chunks, lev=19)

    # Open every store before writing any, so a source that lacks one (e.g. a
    # release from before the increment RMS existed) fails before copying.
    sources = {}
    for name in names:
        source = source_store(args.source or DEFAULT_DATA_ROOT, name)
        # The store's own chunks, so that only those inside the slice are read.
        data = robust_open_dataset(source, engine="zarr", chunks={})
        # Scalars have no dask task that could be retried: writing would read them.
        for variable in data.variables.values():
            if variable.ndim == 0:
                robust_load(variable)
        sources[name] = data.isel(time=time_slice) if name == "OM4" else data

    for name, data in sources.items():
        if args.compact_variables:
            data = compact_dataset(data)
        if name == "OM4":
            data = data.chunk(output_chunks)

        write_store(data, os.path.join(args.dest, f"{name}.zarr"), client)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        "clone_data",
        description="Make a copy of the OM4 dataset (~100 GiBs - ~2 TiBs).",
    )
    parser.add_argument(
        "dest", type=str, help="Root directory for the copy of datasets."
    )
    parser.add_argument(
        "--source",
        type=str,
        default=DEFAULT_DATA_ROOT,
        help="Alternative source root directory to copy data from. Defaults to 1° OM4 without Gaussian filtering.",
    )
    parser.add_argument(
        "--time_start",
        type=int,
        default=0,
        help="start index for data.isel() along time dimension.",
    )
    parser.add_argument(
        "--time_end",
        type=int,
        default=None,
        help="end index for data.isel() along time dimension.",
    )
    parser.add_argument(
        "--write_time_chunks",
        type=int,
        default=1,
        help="The number of chunks to write in each time dimension. Default=1.",
    )
    parser.add_argument(
        "--compact_variables",
        action="store_true",
        help="Turn on a 'compact' data representation. This is now Zarr is more traditionally stored, but is sub-optimal in our data loader.",
    )
    parser.add_argument(
        "--local_cluster",
        action="store_true",
        help="Run pipeline on a local dask cluster. This should be faster due to multi-processing.",
    )

    main(parser.parse_args())
