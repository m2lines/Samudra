# SPDX-FileCopyrightText: 2026 Samudra Authors
#
# SPDX-License-Identifier: Apache-2.0

"""The mask on physically impossible IAP values, and the store that applies it."""

import dask
import gsw
import numpy as np
import pandas as pd
import pytest
import xarray as xr
from ocean_preprocessing.obs_preprocessing import prepare, quality_control

DEPTH = xr.DataArray([1.0, 1500.0], dims="depth")


def _point(lat, lon):
    return xr.DataArray([lat], dims="lat"), xr.DataArray([lon], dims="lon")


def _flags(bad):
    """Flags as (case, depth) at the single grid point."""
    return bad.transpose("case", "depth", ...).squeeze(["lat", "lon"]).values


def test_temperature_fails_only_beyond_the_margin_below_freezing():
    lat, lon = _point(75.0, 120.0)
    salt = xr.full_like(DEPTH, 34.0)
    freezing = gsw.t_freezing(salt, gsw.p_from_z(-DEPTH, lat), 0)
    temp = xr.concat([freezing - 0.99, freezing - 1.01], dim="case")

    bad = quality_control.unphysical(temp, salt, DEPTH, lat, lon)

    np.testing.assert_array_equal(_flags(bad), [[False, False], [True, True]])


def test_temperature_without_salinity_fails_beyond_the_margin_below_the_saltiest_freezing_point():
    lat, lon = _point(75.0, 120.0)
    pressure = gsw.p_from_z(-DEPTH, lat)
    saltiest = gsw.SA_from_SP(quality_control.GLOBAL_SALINITY_LIMIT, pressure, lon, lat)
    freezing = gsw.t_freezing(saltiest, pressure, 0)
    temp = xr.concat([freezing - 0.99, freezing - 1.01], dim="case")

    bad = quality_control.unphysical(temp, xr.full_like(temp, np.nan), DEPTH, lat, lon)

    np.testing.assert_array_equal(_flags(bad), [[False, False], [True, True]])


def test_negative_salinity_fails():
    salt = xr.DataArray([0.0, -0.01], dims="case")

    bad = quality_control.unphysical(
        xr.full_like(salt, 5.0), salt, DEPTH, *_point(10.0, 120.0)
    )

    np.testing.assert_array_equal(_flags(bad), [[False, False], [True, True]])


@pytest.mark.parametrize(
    ("lat", "lon", "limit"),
    [
        (35.0, 330.0, 41.0),  # North Atlantic
        (32.0, 31.0, 40.0),  # off the Nile delta, inside Argo's Mediterranean
        (36.0, 356.0, 40.0),  # Alboran Sea, west of the prime meridian
        (43.0, 34.0, 41.0),  # Black Sea, outside Argo's Mediterranean
        (27.0, 51.0, np.inf),  # Persian Gulf
    ],
)
def test_practical_salinity_limit_by_region(lat, lon, limit):
    lat, lon = _point(lat, lon)
    above = limit + 0.01 if np.isfinite(limit) else 60.0
    practical = xr.DataArray([limit - 0.01, above], dims="case")
    salt = gsw.SA_from_SP(practical, gsw.p_from_z(-DEPTH, lat), lon, lat)

    bad = quality_control.unphysical(xr.full_like(salt, 20.0), salt, DEPTH, lat, lon)

    expected = np.isfinite(limit)
    np.testing.assert_array_equal(_flags(bad), [[False, False], [expected, expected]])


def _refuse_to_compute(*args, **kwargs):
    raise AssertionError("the mask computed dask arrays while building the graph")


def test_mask_is_lazy_and_accepts_temperature_and_salinity_chunked_differently():
    lat, lon = np.array([10.0, 75.0]), np.array([120.0, 330.0])
    temp = np.full((2, DEPTH.size, 2, 2), 4.0)
    temp[1, 0, 1, 0] = -11.0
    ds = xr.Dataset(
        {
            "temp": (("time", "depth", "lat", "lon"), temp),
            "salt": (("time", "depth", "lat", "lon"), np.full_like(temp, 35.0)),
        },
        coords={"depth": DEPTH.values, "lat": lat, "lon": lon},
    )
    chunked = ds.assign(
        temp=ds.temp.chunk({"time": 1, "lat": 1}), salt=ds.salt.chunk({"lon": 1})
    )

    with dask.config.set(scheduler=_refuse_to_compute):
        masked = quality_control.mask_unphysical(chunked, "depth")

    xr.testing.assert_identical(
        masked.compute(), quality_control.mask_unphysical(ds, "depth")
    )


def test_store_masks_both_fields_of_a_failing_cell_and_keeps_the_rest(tmp_path):
    lat, lon = np.array([10.0, 75.0]), np.array([120.0, 330.0])
    shape = (DEPTH.size, lat.size, lon.size)
    for month in (1, 2):
        temp = np.full(shape, 4.0, dtype=np.float32)
        salt = np.full(shape, 35.0, dtype=np.float32)
        temp[:, 0, 1] = np.nan  # land, already missing
        if month == 2:
            temp[0, 1, 0] = -11.0  # James Bay-like surface value
        for field, name, values in (
            ("temperature", "temp", temp),
            ("salinity", "salinity", salt),
        ):
            (tmp_path / "raw" / field).mkdir(parents=True, exist_ok=True)
            xr.Dataset(
                {name: (("depth_std", "lat", "lon"), values)},
                coords={"depth_std": DEPTH.values, "lat": lat, "lon": lon},
            ).to_netcdf(
                tmp_path / "raw" / field / f"IAP_{field}_year_2000_month_{month:02d}.nc"
            )

    prepare.argo_iap(str(tmp_path / "raw"), str(tmp_path / "argo-iap.zarr"))

    store = xr.open_zarr(tmp_path / "argo-iap.zarr")
    assert quality_control.QUALITY_CONTROL_ATTR in store.attrs
    failing = dict(time=pd.Timestamp("2000-02-01"), depth_std=1.0, lat=75.0, lon=120.0)
    assert np.isnan(store.temp.sel(failing)) and np.isnan(store.salt.sel(failing))
    others = ~(
        (store.time == failing["time"])
        & (store.depth_std == 1.0)
        & (store.lat == 75.0)
        & (store.lon == 120.0)
    )
    np.testing.assert_array_equal(store.salt.where(others).count(), others.sum().item())
    np.testing.assert_array_equal(
        store.temp.where(others).count(), others.sum().item() - 2 * DEPTH.size
    )
