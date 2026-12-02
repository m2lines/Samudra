# SPDX-FileCopyrightText: 2026 Samudra Authors
#
# SPDX-License-Identifier: Apache-2.0

"""Mask physically impossible values in IAP's gridded temperature and salinity.

IAP's CZ16 0.5° product holds some values that seawater can't have (#1053):
water several degrees below its freezing point, and salinities far above any
sea's at the mouths of the Amazon, Nile, Lena and Ob. They come from IAP's
mapping near coasts, river mouths and sea ice, not from our processing. The
store builder removes them, so anything built from a masked store (training
targets, normalization statistics, the ocean heat content reference) never sees
them. Stores record the rule in `QUALITY_CONTROL_ATTR`.

A cell fails if any of these holds:

1. Its temperature is more than `FREEZING_MARGIN` below the TEOS-10 freezing
   point of air-free seawater at the cell's absolute salinity and pressure.
   Real seawater supercools by at most a few hundredths of a degree (Skogseth,
   Nilsen & Smedsrud 2009, J. Glaciology 55(189)), so a 1 °C margin flags only
   gross errors. Mismatches of 0.1-1 °C, which may be mapping noise, are kept.
   Where salinity is missing, the check uses the freezing point at
   `GLOBAL_SALINITY_LIMIT`, the lowest that any checked salinity allows outside
   the Persian Gulf, whose water is never near freezing.
2. Its practical salinity is above Argo's real-time range limit (Argo Quality
   Control Manual for CTD and Trajectory Data v3.9, tests 6 and 7,
   doi:10.13155/33951): 41 globally and 40 in the Mediterranean, inside
   Argo's polygon. Argo's Red Sea limit is also 41. The Persian Gulf has no upper
   limit: its real coastal water exceeds 45 (ESSD 16, 1703, 2024), and Argo's
   floats don't sample it.
3. Its salinity is negative.

A failing cell loses both its temperature and its salinity. Both come from the
same mapping, and the freezing check depends on the salinity. Masking keeps the
downstream missing-data rules: nothing is invented to replace the values.
"""

from __future__ import annotations

import gsw
import numpy as np
import xarray as xr

QUALITY_CONTROL_ATTR = "m2lines/quality_control"

FREEZING_MARGIN = 1.0  # °C below the freezing point
GLOBAL_SALINITY_LIMIT = 41.0  # practical salinity, Argo test 6
MEDITERRANEAN_SALINITY_LIMIT = 40.0  # practical salinity, Argo test 7
# Argo test 7's Mediterranean polygon, as (longitude east, latitude north).
MEDITERRANEAN = [(-6, 30), (40, 30), (35, 40), (20, 42), (15, 50), (-5, 40)]
# Ends at the Strait of Hormuz (56.5E), leaving the Gulf of Oman at the global limit.
PERSIAN_GULF = {"lat": (23.0, 31.0), "lon": (47.0, 56.5)}

DESCRIPTION = (
    "IAP cells set to missing in both temperature and salinity where the "
    f"temperature is more than {FREEZING_MARGIN} degC below the TEOS-10 freezing "
    "point at the cell's absolute salinity and pressure (at practical salinity "
    f"{GLOBAL_SALINITY_LIMIT} where salinity is missing), the practical "
    f"salinity exceeds {GLOBAL_SALINITY_LIMIT} ({MEDITERRANEAN_SALINITY_LIMIT} in "
    "Argo's Mediterranean polygon; no limit in the Persian Gulf, "
    f"lat {PERSIAN_GULF['lat']}, lon {PERSIAN_GULF['lon']}), or the salinity "
    "is negative. "
    "See https://github.com/m2lines/Samudra/issues/1053."
)


def _inside(polygon: list[tuple[float, float]], lon: np.ndarray, lat: np.ndarray):
    """Even-odd rule point-in-polygon test; `lon` in degrees east, [-180, 180)."""
    inside = np.zeros(np.broadcast(lon, lat).shape, dtype=bool)
    for (x0, y0), (x1, y1) in zip(polygon, polygon[1:] + polygon[:1]):
        crosses = (y0 > lat) != (y1 > lat)
        with np.errstate(divide="ignore", invalid="ignore"):
            x = x0 + (lat - y0) * (x1 - x0) / (y1 - y0)
        inside ^= crosses & (lon < x)
    return inside


def salinity_limit(lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    """The largest acceptable practical salinity on a (lat, lon) grid."""
    lat2, lon2 = np.meshgrid(lat, lon, indexing="ij")
    east = (lon2 + 180) % 360 - 180
    limit = np.full(lat2.shape, GLOBAL_SALINITY_LIMIT)
    limit[_inside(MEDITERRANEAN, east, lat2)] = MEDITERRANEAN_SALINITY_LIMIT
    (south, north), (west, east_edge) = PERSIAN_GULF["lat"], PERSIAN_GULF["lon"]
    gulf = (lat2 >= south) & (lat2 <= north) & (east >= west) & (east <= east_edge)
    limit[gulf] = np.inf
    return limit


def unphysical(
    temp: np.ndarray,
    salt: np.ndarray,
    depth: np.ndarray,
    lat: np.ndarray,
    lon: np.ndarray,
) -> np.ndarray:
    """Which cells fail any check.

    Args:
        temp: Temperature (°C), shape (..., depth, lat, lon).
        salt: Absolute salinity (g/kg), as IAP labels it, same shape.
        depth: Depth of each level (m, positive down).
        lat: Latitude of each row (degrees north).
        lon: Longitude of each column (degrees east).

    Returns:
        A boolean array shaped like `temp`. A missing value never fails a check
        by itself.
    """
    pressure = gsw.p_from_z(-depth[:, None, None], lat[None, :, None])
    lon3, lat3 = lon[None, None, :], lat[None, :, None]
    practical = gsw.SP_from_SA(salt, pressure, lon3, lat3)
    saltiest = gsw.SA_from_SP(GLOBAL_SALINITY_LIMIT, pressure, lon3, lat3)
    freezing = np.where(
        np.isnan(salt),
        gsw.t_freezing(saltiest, pressure, 0),
        gsw.t_freezing(salt, pressure, 0),
    )
    with np.errstate(invalid="ignore"):
        too_cold = temp < freezing - FREEZING_MARGIN
        too_salty = practical > salinity_limit(lat, lon)
        negative = salt < 0
    return too_cold | too_salty | negative


def mask_unphysical(ds: xr.Dataset, depth_name: str) -> xr.Dataset:
    """Set failing cells of `temp` and `salt` to missing, and record the rule.

    Works lazily on dask-backed variables, one month at a time.
    """
    depth = ds[depth_name]
    if depth_name not in ds.coords or not (np.diff(depth.values) > 0).all():
        raise ValueError(
            f"IAP depth {depth_name!r} needs a coordinate in metres, increasing "
            "downward, to compute pressure"
        )
    core = [depth_name, "lat", "lon"]
    # `Dataset.chunks` raises when temp and salt are chunked differently, as
    # they may be: each comes from its own files.
    if any(ds[name].chunks for name in ("temp", "salt")):
        ds = ds.chunk({name: -1 for name in core}).unify_chunks()
    bad = xr.apply_ufunc(
        unphysical,
        ds["temp"],
        ds["salt"],
        kwargs={
            "depth": depth.values,
            "lat": ds["lat"].values,
            "lon": ds["lon"].values,
        },
        input_core_dims=[core, core],
        output_core_dims=[core],
        dask="parallelized",
        output_dtypes=[bool],
    )
    ds = ds.assign(temp=ds["temp"].where(~bad), salt=ds["salt"].where(~bad))
    ds.attrs[QUALITY_CONTROL_ATTR] = DESCRIPTION
    return ds
