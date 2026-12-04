# SPDX-FileCopyrightText: 2026 Samudra Authors
#
# SPDX-License-Identifier: Apache-2.0

"""Check that argo-iap.zarr holds exactly the values in IAP's NetCDF files for one month.

python check_store_matches_source.py --store /path/to/argo-iap.zarr \
        --netcdf IAP_05_2000m_temperature_year_1994_month_06.nc --variable temp --month 1994-06
"""

import numpy as np
import xarray as xr
from common import open_iap, parser


def main():
    p = parser(__doc__)
    p.add_argument(
        "--netcdf", required=True, help="one of IAP's monthly CZ16_v0 0.5° files"
    )
    p.add_argument("--variable", required=True, choices=["temp", "salt"])
    p.add_argument("--month", required=True, help="YYYY-MM")
    args = p.parse_args()
    raw = xr.open_dataset(args.netcdf, decode_times=False)
    name = next(v for v in raw.data_vars if raw[v].ndim == 3)
    source = raw[name]
    store = open_iap(args.store)[args.variable].sel(time=args.month).isel(time=0).load()
    print("source attributes:", dict(source.attrs))
    print(
        "source lat",
        float(raw.lat[0]),
        "..",
        float(raw.lat[-1]),
        "lon",
        float(raw.lon[0]),
        "..",
        float(raw.lon[-1]),
    )
    same_coords = np.array_equal(raw.lat, store.lat) and np.array_equal(
        raw.lon, store.lon
    )
    depth = next(d for d in source.dims if d not in ("lat", "lon"))
    values = source.rename({depth: "depth_std"}).transpose(*store.dims).values
    same = np.array_equal(values, store.values, equal_nan=True)
    print(f"coordinates identical: {same_coords}; values identical: {same}")
    if not (same and same_coords):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
