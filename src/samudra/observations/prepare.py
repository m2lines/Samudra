# SPDX-FileCopyrightText: 2026 Samudra Authors
#
# SPDX-License-Identifier: Apache-2.0

"""Conservative observation coarsening, with explicit support and atomic shards.

This module deliberately imports no training machinery so it also runs on Grace CPU.
Daily surface/atmosphere shards retain enough timing information to assemble exact
five-day intervals around arbitrary monthly forecast origins.
"""

import argparse
import hashlib
import importlib
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
from numpy.typing import ArrayLike, NDArray

from samudra.observations.constants import OBSERVED_DEPTHS

FORCING = (
    "10m_u_component_of_wind",
    "10m_v_component_of_wind",
    "2m_temperature",
    "2m_dewpoint_temperature",
    "surface_pressure",
    "surface_solar_radiation_downwards",
    "surface_thermal_radiation_downwards",
    "total_precipitation",
)


def interpolate_depth(
    values: NDArray, source_depth: ArrayLike, target_depth: ArrayLike
) -> NDArray[np.float32]:
    """Linear center interpolation; require both bracketing levels, never bridge gaps."""
    source_depth = np.asarray(source_depth)
    target_depth = np.asarray(target_depth)
    if not np.all(np.diff(source_depth) > 0):
        raise ValueError("Depth must increase")
    result = []
    for depth in target_depth:
        j = np.searchsorted(source_depth, depth)
        if j < len(source_depth) and source_depth[j] == depth:
            result.append(values[..., j, :, :])
        elif j == 0 or j == len(source_depth):
            result.append(np.full(values.shape[:-3] + values.shape[-2:], np.nan))
        else:
            weight = (depth - source_depth[j - 1]) / (
                source_depth[j] - source_depth[j - 1]
            )
            result.append(
                (1 - weight) * values[..., j - 1, :, :] + weight * values[..., j, :, :]
            )
    return np.stack(result, axis=-3).astype(np.float32)


def save_atomic(path: Path, **arrays: ArrayLike) -> None:
    temp = path.with_name(path.name + f".{os.getpid()}.tmp")
    with temp.open("wb") as stream:
        np.savez_compressed(stream, allow_pickle=False, **arrays)
    temp.replace(path)


def require_daily(times: pd.DatetimeIndex, product: str) -> None:
    """Daily shards need one analysis per consecutive day, not five-day means."""
    steps = np.diff(times.values)
    if len(steps) and (steps != np.timedelta64(1, "D")).any():
        raise ValueError(
            f"{product} needs a gap-free daily store; found steps of "
            f"{sorted({str(pd.Timedelta(step)) for step in steps})}. The aligned "
            "oisst.zarr and duacs.zarr from obs_preprocessing hold five-day means."
        )


def prepare(args: argparse.Namespace) -> None:
    from importlib.metadata import version

    # The separate data environment supplies this preprocessing package.
    from ocean_preprocessing import (  # type: ignore[import-not-found]
        regridding,
        vertical_grid,
    )
    from ocean_preprocessing.obs_preprocessing.quality_control import (  # type: ignore[import-not-found]
        DESCRIPTION,
        QUALITY_CONTROL_ATTR,
    )

    target_depth = vertical_grid.OM4_DEPTH_LEVELS[:OBSERVED_DEPTHS]

    grid = np.load(args.grid)
    names = {
        "sst": ("oisst", ["sst"]),
        "adt": ("duacs", ["adt", "ugos", "vgos"]),
        "era5": ("era5-surface", list(FORCING)),
        "iap": ("argo-iap", ["temp", "salt"]),
    }
    product, variables = names[args.product]
    source = Path(args.source) / (product + ".zarr")
    ds = xr.open_zarr(source, chunks=None)
    if args.product == "iap" and ds.attrs.get(QUALITY_CONTROL_ATTR) != DESCRIPTION:
        raise ValueError(
            f"{source} wasn't built with the current mask on physically impossible "
            "IAP values (https://github.com/m2lines/Samudra/issues/1053). It records "
            f"{ds.attrs.get(QUALITY_CONTROL_ATTR)!r}. Rebuild it with "
            "`python -m ocean_preprocessing.obs_preprocessing prepare argo_iap "
            "--raw_root=<raw> --output_root=<dir>`."
        )
    source_geometry = ds
    source_grid_path = getattr(args, "source_grid", None)
    if source_grid_path is not None:
        source_geometry = xr.open_dataset(source_grid_path)
        np.testing.assert_allclose(source_geometry.lat.values, ds.lat.values)
        np.testing.assert_allclose(source_geometry.lon.values, ds.lon.values)
    if not all(name in source_geometry for name in ("lat_b", "lon_b")):
        raise ValueError(
            "Product lacks cell bounds; pass --source-grid with its grid geometry"
        )
    source_grid = regridding.rectilinear_grid(
        ds.lat.values,
        ds.lon.values,
        source_geometry.lat_b.values,
        source_geometry.lon_b.values,
    )
    target_grid = regridding.rectilinear_grid(
        grid["lat"], grid["lon"], grid["lat_b"], grid["lon_b"]
    )
    remap = regridding.FiniteCoverageRemap(source_grid, target_grid)
    if source_grid_path is not None:
        source_geometry.close()
    out = Path(args.output) / args.product / str(args.year)
    out.mkdir(parents=True, exist_ok=True)
    times = pd.DatetimeIndex(ds.time.values)
    start = pd.Timestamp(f"{args.year}-01-01")
    end = pd.Timestamp(f"{args.year + 1}-01-01")
    selected = np.flatnonzero((times >= start) & (times < end))
    if args.limit:
        selected = selected[: args.limit * (24 if args.product == "era5" else 1)]
    if not len(selected):
        raise ValueError("Empty source period")
    if args.product in ("sst", "adt"):
        require_daily(times[selected], args.product)
    meta_hash = hashlib.sha256((source / ".zmetadata").read_bytes()).hexdigest()
    signature = {
        "product": product,
        "variables": variables,
        "metadata_sha256": meta_hash,
        "year": args.year,
        "grid_sha256": hashlib.sha256(Path(args.grid).read_bytes()).hexdigest(),
        "min_coverage": 0.9,
        "source_grid_sha256": hashlib.sha256(
            Path(source_grid_path).read_bytes()
        ).hexdigest()
        if source_grid_path is not None
        else None,
        "source": str(source),
        "limit": args.limit,
        "code_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "horizontal_backend": "ESMF conservative spherical-cell weights",
        "xesmf_version": version("xesmf"),
        "esmpy_version": version("esmpy"),
        "regridding_code_sha256": hashlib.sha256(
            Path(regridding.__file__).read_bytes()
        ).hexdigest(),
        "coverage_definition": "finite source area / full target cell area",
        "era5_accumulations": "hour ending at validity time; daily bins (00:00, next 00:00]",
    }
    manifest = out / "manifest.json"
    if manifest.exists() and json.loads(manifest.read_text()) != signature:
        raise ValueError("Existing shard preparation signature differs")
    manifest.write_text(json.dumps(signature, indent=2) + "\n")
    started = time.monotonic()
    if args.product == "iap":
        # Absolute-to-practical salinity conversion uses the pinned GSW package.
        gsw = importlib.import_module("gsw")

        depth_name = next(n for n in ds.temp.dims if n not in ("time", "lat", "lon"))
        z = ds[depth_name].values
        pressure = gsw.p_from_z(-z[:, None, None], ds.lat.values[None, :, None])
        for index in selected.tolist():
            stamp = times[index].strftime("%Y-%m")
            path = out / (stamp + ".npz")
            if path.exists():
                continue
            fields = []
            ohc = None
            for name in variables:
                raw = (
                    ds[name]
                    .isel(time=int(index))
                    .transpose(depth_name, "lat", "lon")
                    .values
                )
                if name == "temp":
                    edges = np.r_[
                        0.0, (z[:-1] + z[1:]) / 2, z[-1] + (z[-1] - z[-2]) / 2
                    ]
                    heat = []
                    for low, high in [(0, 700), (700, 2000)]:
                        dz = np.maximum(
                            0, np.minimum(edges[1:], high) - np.maximum(edges[:-1], low)
                        )
                        keep = dz > 0
                        complete = np.isfinite(raw[keep]).all(0)
                        integral = (
                            np.nansum(raw[keep] * dz[keep, None, None], axis=0)
                            * 1035
                            * 3850
                        )
                        integral[~complete] = np.nan
                        heat.append(remap(integral)[0])
                    ohc = np.stack(heat)
                if name == "salt":
                    raw = gsw.SP_from_SA(
                        raw,
                        pressure,
                        ds.lon.values[None, None, :],
                        ds.lat.values[None, :, None],
                    )
                # Interpolate before horizontal averaging: missing depth brackets stay missing.
                raw = interpolate_depth(raw, z, target_depth)
                field, coverage = remap(raw)
                fields.append(field)
            assert ohc is not None
            save_atomic(
                path,
                values=np.stack(fields),
                time=np.array(stamp),
                depth=target_depth,
                ohc=ohc,
            )
            print(
                json.dumps(
                    {
                        "event": "prepared",
                        "path": str(path),
                        "seconds": time.monotonic() - started,
                    }
                ),
                flush=True,
            )
    else:
        dates = pd.DatetimeIndex(times[selected].normalize().unique())
        for day in dates:
            path = out / (day.strftime("%Y-%m-%d") + ".npz")
            if path.exists():
                continue
            fields, fractions = [], []
            for name in variables:
                if args.product == "era5":
                    # State fields at 00..23h; accumulations end at 01..24h.
                    accumulation = name in FORCING[-3:]
                    expected = pd.date_range(
                        day + pd.Timedelta(hours=int(accumulation)),
                        periods=24,
                        freq="h",
                    )
                    indices = times.get_indexer(expected)
                    if np.any(indices < 0):
                        raise ValueError(f"Missing hourly support for {name} {day}")
                    raw = (
                        ds[name]
                        .isel(time=indices)
                        .transpose("time", "lat", "lon")
                        .values
                    )
                    valid = np.isfinite(raw).all(0)
                    raw = raw.mean(0)
                    raw[~valid] = np.nan
                    if accumulation:
                        raw = raw / 3600
                        if name == "total_precipitation":
                            raw = raw * 1000  # m water/hour -> kg m-2 s-1
                else:
                    indices = np.flatnonzero(times.normalize() == day)
                    if len(indices) != 1:
                        raise ValueError("Expected one analysis per day")
                    raw = (
                        ds[name]
                        .isel(time=int(indices[0]))
                        .transpose("lat", "lon")
                        .values
                    )
                field, coverage = remap(raw)
                fields.append(field)
                fractions.append(coverage)
            save_atomic(
                path,
                values=np.stack(fields),
                coverage=np.stack(fractions),
                time=np.array(day.isoformat()),
            )
            print(
                json.dumps(
                    {
                        "event": "prepared",
                        "path": str(path),
                        "seconds": time.monotonic() - started,
                    }
                ),
                flush=True,
            )
    (out / "COMPLETE.json").write_text(
        json.dumps(
            {
                "signature": signature,
                "shards": len(list(out.glob("*.npz"))),
                "seconds": time.monotonic() - started,
            },
            indent=2,
        )
        + "\n"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True)
    parser.add_argument("--grid", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--source-grid", type=Path)
    parser.add_argument(
        "--product", choices=["sst", "adt", "era5", "iap"], required=True
    )
    parser.add_argument("--year", type=int, required=True)
    parser.add_argument("--limit", type=int, default=0)
    prepare(parser.parse_args())


if __name__ == "__main__":
    main()
