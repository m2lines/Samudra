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


def _inside(
    polygon: list[tuple[float, float]], lon: xr.DataArray, lat: xr.DataArray
) -> xr.DataArray:
    """Even-odd rule point-in-polygon test; `lon` in degrees east, [-180, 180)."""
    inside = xr.zeros_like(lat, dtype=bool)
    for (x0, y0), (x1, y1) in zip(polygon, polygon[1:] + polygon[:1]):
        crosses = (y0 > lat) != (y1 > lat)
        with np.errstate(divide="ignore", invalid="ignore"):
            x = x0 + (lat - y0) * (x1 - x0) / (y1 - y0)
        inside = inside ^ (crosses & (lon < x))
    return inside


def salinity_limit(lat: xr.DataArray, lon: xr.DataArray) -> xr.DataArray:
    """The largest acceptable practical salinity at each (lat, lon)."""
    lat, lon = xr.broadcast(lat, lon)
    east = (lon + 180) % 360 - 180
    mediterranean = _inside(MEDITERRANEAN, east, lat)
    (south, north), (west, east_edge) = PERSIAN_GULF["lat"], PERSIAN_GULF["lon"]
    gulf = (lat >= south) & (lat <= north) & (east >= west) & (east <= east_edge)
    limit = xr.where(mediterranean, MEDITERRANEAN_SALINITY_LIMIT, GLOBAL_SALINITY_LIMIT)
    return limit.where(~gulf, np.inf)


def unphysical(
    temp: xr.DataArray,
    salt: xr.DataArray,
    depth: xr.DataArray,
    lat: xr.DataArray,
    lon: xr.DataArray,
) -> xr.DataArray:
    """Which cells fail any check.

    The arguments broadcast against one another by dimension name. gsw's
    functions are NumPy ufuncs, so they act on DataArrays directly and stay
    lazy on dask-backed ones.

    Args:
        temp: Temperature (°C).
        salt: Absolute salinity (g/kg), as IAP labels it.
        depth: Depth of each level (m, positive down).
        lat: Latitude (degrees north).
        lon: Longitude (degrees east).

    Returns:
        A boolean DataArray over all the inputs' dimensions. A missing value
        never fails a check by itself.
    """
    pressure = gsw.p_from_z(-depth, lat)
    practical = gsw.SP_from_SA(salt, pressure, lon, lat)
    saltiest = gsw.SA_from_SP(GLOBAL_SALINITY_LIMIT, pressure, lon, lat)
    freezing = xr.where(
        salt.isnull(),
        gsw.t_freezing(saltiest, pressure, 0),
        gsw.t_freezing(salt, pressure, 0),
    )
    too_cold = temp < freezing - FREEZING_MARGIN
    too_salty = practical > salinity_limit(lat, lon)
    return too_cold | too_salty | (salt < 0)


def mask_unphysical(ds: xr.Dataset, depth_name: str) -> xr.Dataset:
    """Set failing cells of `temp` and `salt` to missing, and record the rule.

    Works lazily, chunk by chunk, on dask-backed variables.
    """
    depth = ds[depth_name]
    if depth_name not in ds.coords or not (np.diff(depth.values) > 0).all():
        raise ValueError(
            f"IAP depth {depth_name!r} needs a coordinate in metres, increasing "
            "downward, to compute pressure"
        )
    bad = unphysical(ds["temp"], ds["salt"], depth, ds["lat"], ds["lon"])
    ds = ds.assign(temp=ds["temp"].where(~bad), salt=ds["salt"].where(~bad))
    ds.attrs[QUALITY_CONTROL_ATTR] = DESCRIPTION
    return ds
