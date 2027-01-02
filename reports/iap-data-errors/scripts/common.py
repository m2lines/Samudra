# SPDX-FileCopyrightText: 2026 Samudra Authors
#
# SPDX-License-Identifier: Apache-2.0
# mypy: disable-error-code="import-untyped,import-not-found,attr-defined"

"""Shared helpers for the IAP data-error analysis.

The default store is the public copy of IAP's CZ16_v0 0.5° product that Samudra's
observation pipeline reads (`src/samudra/configs/data/obs.yaml`). Pass a local
path to read a faster copy.
"""

import argparse

import gsw
import numpy as np
import pandas as pd
import xarray as xr

PUBLIC_STORE = "s3://m2lines-pubs/Samudra/v2026-07/obs/argo-iap.zarr"
OSN = {"anon": True, "endpoint_url": "https://nyu1.osn.mghpcc.org"}


def parser(description: str) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--store", default=PUBLIC_STORE, help="argo-iap.zarr path or URL")
    p.add_argument("--start", default="1993-01", help="first month, YYYY-MM")
    p.add_argument("--end", default="2014-12", help="last month, YYYY-MM")
    return p


def open_iap(store: str) -> xr.Dataset:
    options = OSN if store.startswith("s3://") else None
    return xr.open_zarr(store, storage_options=options)


def months(start: str, end: str) -> list[str]:
    return [p.strftime("%Y-%m") for p in pd.period_range(start, end, freq="M")]


def pressure(iap: xr.Dataset) -> np.ndarray:
    """Sea pressure (dbar) on IAP's (depth, lat, 1) grid."""
    depth = iap.depth_std.values
    return gsw.p_from_z(-depth[:, None, None], iap.lat.values[None, :, None])


def month_fields(iap: xr.Dataset, stamp: str, p: np.ndarray):
    """Temperature, absolute salinity and temperature minus the TEOS-10 freezing point.

    IAP labels its salinity "Absolute Salinity (g/kg)". The freezing point is for
    air-free seawater at each cell's salinity and pressure.
    """
    m = iap.sel(time=stamp).isel(time=0)
    t = m.temp.transpose("depth_std", "lat", "lon").values
    s = m.salt.transpose("depth_std", "lat", "lon").values
    return t, s, t - gsw.t_freezing(s, p, 0)
