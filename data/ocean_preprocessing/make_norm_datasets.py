#!/usr/bin/env python3

# SPDX-FileCopyrightText: 2026 Samudra Authors
#
# SPDX-License-Identifier: Apache-2.0

"""Create *_means.zarr, *_stds.zarr and *_increment_rms.zarr from a dataset.

The increment RMS is each field's root-mean-square one-step change over wet
cells: the typical size of a five-day increment, which the scaled residual
head measures increments in.
"""

from __future__ import annotations

import argparse
import datetime
import os
import sys
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING

import xarray as xr

from ocean_preprocessing.utils import get_git_url_hash, zstd_encoding

if TYPE_CHECKING:
    from dask.distributed import Client


def write_zarrs_with_retries(
    stores: Mapping[str, xr.Dataset],
    client: Client,
    write_retries: int,
) -> None:
    """Write derived datasets in one computation, retrying failed Dask tasks.

    Computing the stores together lets Dask share the tasks they have in
    common, so a source they are all derived from is read once.
    """
    delayed = [
        ds.to_zarr(
            path,
            mode="w",
            zarr_format=2,
            consolidated=True,
            encoding=zstd_encoding(ds),
            compute=False,
        )
        for path, ds in stores.items()
    ]
    client.compute(delayed, retries=write_retries, sync=True)


def normalization_fields(ds: xr.Dataset) -> xr.Dataset:
    """Mask flat or depth-stacked ocean fields without reducing their depth axis."""
    fields: dict[str, xr.DataArray] = {}
    for name, field in ds.data_vars.items():
        if "time" not in field.dims:
            continue
        if "lev" in field.dims:
            mask = ds["wetmask"]
        else:
            _, _, suffix = str(name).rpartition("_")
            level = int(suffix) if suffix.isdigit() else 0
            if "wetmask" in ds:
                mask = ds.wetmask.isel(lev=level, drop=True)
            else:
                mask = ds[f"mask_{level}"]
        # Selecting a mask depth also slices auxiliary coordinates such as
        # ocean_fraction. Those slices conflict with the full-depth coordinates
        # on 3-D fields or with slices for other flattened levels. Mask only
        # with its values and dimension coordinates, retaining field metadata.
        fields[name] = field.where(mask.reset_coords(drop=True) > 0)
    return xr.Dataset(fields, attrs=ds.attrs)


def increment_rms(fields: xr.Dataset) -> xr.Dataset:
    """RMS of one-step changes over finite wet samples, retaining depth.

    ``fields`` are masked as by :func:`normalization_fields`, so land (NaN)
    is excluded from both the sum and the count.
    """
    if fields.sizes.get("time", 0) < 2:
        raise ValueError("Increment RMS needs at least two timestamps")
    dims = [dim for dim in ("time", "y", "x") if dim in fields.dims]
    change = fields.diff("time")
    return ((change**2).mean(dims, skipna=True)) ** 0.5


STATISTICS = ("means", "stds", "increment_rms")


def kept_interval(
    paths: Sequence[str], start: str | None, end: str | None
) -> tuple[str, str] | None:
    """The interval that stores at ``paths``, which are not rewritten, fix.

    None when none of them exist, or when they record no interval and
    ``start`` and ``end`` are given (stores written before intervals were
    recorded). Raises when they record different intervals, or when any
    records none and the interval is not given: the recorded interval can't
    vouch for a store that doesn't record one.
    """
    recorded: dict[tuple[str, str], list[str]] = {}
    unrecorded: list[str] = []
    for path in paths:
        try:
            attrs = xr.open_zarr(path).attrs
        except FileNotFoundError:
            continue
        if "normalization_start" in attrs:
            interval = (attrs["normalization_start"], attrs["normalization_end"])
            recorded.setdefault(interval, []).append(path)
        else:
            unrecorded.append(path)
    if len(recorded) > 1:
        raise ValueError(
            f"The existing stores record different intervals, {recorded}: "
            "rewrite every statistic together"
        )
    if unrecorded and (start is None or end is None):
        raise ValueError(
            f"{', '.join(unrecorded)} record no normalization interval: pass "
            "--start and --end matching the interval they were computed over, "
            "or rewrite every statistic together"
        )
    return next(iter(recorded), None)


def main(
    src: str,
    write_retries: int = 5,
    *,
    start: str | None = None,
    end: str | None = None,
    statistics: Sequence[str] = STATISTICS,
) -> None:
    """Calculate and write normalization statistics for ``src``.

    ``statistics`` selects the stores to write, so one can be added beside
    existing ones without rewriting them. Every store must cover the same
    interval, so the existing stores that are not rewritten fix it: it
    defaults to the interval they record, must be given when any records
    none, and can change only when every statistic is rewritten together.
    """
    from dask.distributed import LocalCluster

    if write_retries < 0:
        raise ValueError("write_retries must be non-negative")
    unknown = set(statistics).difference(STATISTICS)
    if unknown or not statistics:
        raise ValueError(f"statistics must be some of {STATISTICS}, got {statistics}")

    path, base = os.path.dirname(src), os.path.basename(src)
    ds_name, ds_ext = os.path.splitext(base)

    def store_path(statistic: str) -> str:
        return os.path.join(path, f"{ds_name}_{statistic}{ds_ext}")

    kept = [store_path(s) for s in STATISTICS if s not in statistics]
    recorded = kept_interval(kept, start, end)
    if recorded is not None and start is None and end is None:
        start, end = recorded

    client = LocalCluster().get_client()
    # This could be the OSN pod, it just has to be set via environment variable like so:
    # ```
    # export FSSPEC_S3_ENDPOINT_URL=https://nyu1.osn.mghpcc.org/
    # export AWS_ACCESS_KEY_ID=...
    # export AWS_SECRET_ACCESS_KEY=...
    # ```
    print(f"Reading Zarr dataset at {src=}.")
    ds = xr.open_zarr(src, chunks={})

    if start is not None or end is not None:
        ds = ds.sel(time=slice(start, end))
    if not ds.sizes.get("time", 0):
        raise ValueError("Normalization interval selects no timestamps")
    interval = (str(ds.time.values[0]), str(ds.time.values[-1]))
    if recorded is not None and interval != recorded:
        raise ValueError(
            f"--start/--end select {interval}, but {', '.join(kept)} were "
            f"computed over {recorded}: omit them to use that interval, or "
            "rewrite every statistic together"
        )
    ds = normalization_fields(ds)
    dims = [dim for dim in ("time", "y", "x") if dim in ds.dims]
    git_hash = get_git_url_hash()
    attrs = {
        # Provenance, as the pipeline records it on the data stores.
        "m2lines/ocean_emulators_git_hash": git_hash,
        "m2lines/samudra_git_hash": git_hash,
        "m2lines/date_created": datetime.datetime.now().isoformat(),
        "m2lines/cli_args": " ".join(sys.argv),
        "normalization_source": src,
        "normalization_start": interval[0],
        "normalization_end": interval[1],
        "normalization_steps": ds.sizes["time"],
        "normalization_method": "population mean/std over finite wet-ocean samples",
    }
    computed: dict[str, xr.Dataset] = {}
    if "means" in statistics:
        computed["means"] = ds.mean(dims, skipna=True)
    if "stds" in statistics:
        computed["stds"] = ds.std(dims, skipna=True)
    if "increment_rms" in statistics:
        computed["increment_rms"] = increment_rms(ds)
    for stats in computed.values():
        stats.attrs.update(attrs)
    if "increment_rms" in computed:
        computed["increment_rms"].attrs.update(
            normalization_method="root-mean-square one-step change over finite "
            "wet-ocean samples",
            # The RMS averages the increments between the steps, one fewer.
            normalization_steps=ds.sizes["time"] - 1,
            # Read by samudra, which rejects increment statistics averaged any
            # other way (e.g. over the full grid with land counted as zero).
            over="wet",
        )

    stores = {store_path(statistic): stats for statistic, stats in computed.items()}
    print(f"Computing and writing {', '.join(map(repr, stores))}.")
    # These stores are derived entirely from ``src``. Replace a partial store
    # left by an interrupted/requeued attempt so that restarting is safe.
    write_zarrs_with_retries(stores, client, write_retries)

    print("done.")


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("src", help="local or s3:// path to the source Zarr dataset")
    parser.add_argument(
        "--write-retries",
        "--write_retries",
        type=int,
        default=5,
        help="number of Dask retries for each failed write task (default: 5)",
    )
    parser.add_argument(
        "--start", help="First training date to include (source calendar)"
    )
    parser.add_argument("--end", help="Last training date to include (source calendar)")
    parser.add_argument(
        "--statistics",
        nargs="+",
        choices=STATISTICS,
        default=list(STATISTICS),
        help="stores to write (default: all). The interval defaults to the one "
        "the existing stores that are not rewritten record, and must match it",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    main(
        args.src,
        args.write_retries,
        start=args.start,
        end=args.end,
        statistics=args.statistics,
    )
