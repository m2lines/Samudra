# SPDX-FileCopyrightText: 2026 Samudra Authors
#
# SPDX-License-Identifier: Apache-2.0
# mypy: disable-error-code="import-untyped,import-not-found,attr-defined"

"""Figure 2 and a table: do IAP's newer products have the same gross errors as CZ16_v0 0.5°?

Takes one monthly NetCDF file per product, downloaded from http://www.ocean.iap.ac.cn/ftp/cheng/
(see the report's README for the exact folders and names):

    python compare_versions.py \
        --temperature "CZ16_v0 0.5° (ours)=IAP_05_2000m_temperature_year_1994_month_06.nc" \
        --temperature "IAPv3 1°=CZ16_1_2000m_Temp_year_1994_month_06.nc" \
        --temperature "IAPv4.2 1°=IAPv4_Temp_monthly_1_6000m_year_1994_month_06.nc" \
        --salinity "CZ16_v0 0.5° (ours)=IAP_05_2000m_salinity_year_2000_month_03.nc" \
        --salinity "IAP salinity v2.2 1°=IAPv2_Salinity_monthly_1_6000m_year_2000_month_03.nc" \
        --out iap_versions.png
"""

import argparse

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import matplotlib
import numpy as np
import xarray as xr

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm  # noqa: E402

PC = ccrs.PlateCarree()
JAMES_BAY = dict(lat=(50.5, 56), lon=(276, 284))
LAPTEV = dict(lat=(70.5, 77.5), lon=(116, 136))
DIVERGING = LinearSegmentedColormap.from_list(
    "div",
    [
        "#7c2d12",
        "#c2410c",
        "#f47230",
        "#fbd3bd",
        "#e6e6e6",
        "#b6d5f8",
        "#338ced",
        "#0f4a96",
    ],
)
BLUES = LinearSegmentedColormap.from_list(
    "blues", ["#cce3fd", "#6aabf1", "#257de0", "#1757ac", "#0e3d7e"]
)


def load(path):
    ds = xr.open_dataset(path, decode_times=False)
    name = max((v for v in ds.data_vars if ds[v].ndim >= 3), key=lambda v: ds[v].size)
    a = ds[name].squeeze()
    # IAP marks missing values with 999. Salinity v2.2 (absolute) stores its
    # _FillValue as the bytes b"999", which xarray doesn't decode, so mask it here.
    a = a.where(a != 999)
    lat = next(d for d in a.dims if "lat" in str(d).lower())
    lon = next(d for d in a.dims if "lon" in str(d).lower())
    depth = next(d for d in a.dims if d not in (lat, lon))
    return a.rename({lat: "lat", lon: "lon", depth: "depth"}).transpose(
        "depth", "lat", "lon"
    )


def box(a, region):
    (y0, y1), (x0, x1) = region["lat"], region["lon"]
    return a.where(
        (a.lat >= y0) & (a.lat <= y1) & (a.lon >= x0) & (a.lon <= x1), drop=True
    )


def labelled(pairs):
    return [tuple(p.split("=", 1)) for p in pairs]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--temperature", action="append", default=[], help="label=path, June 1994"
    )
    p.add_argument(
        "--salinity", action="append", default=[], help="label=path, March 2000"
    )
    p.add_argument("--out", default="iap_versions.png")
    args = p.parse_args()
    temps, salts = labelled(args.temperature), labelled(args.salinity)

    print("June 1994 temperature:")
    for label, path in temps:
        a = load(path)
        b = box(a, JAMES_BAY)
        print(
            f"  {label}: {dict(a.sizes)}, lat {float(a.lat[0])}..{float(a.lat[-1])}, "
            f"lon {float(a.lon[0])}..{float(a.lon[-1])}; James Bay min {float(b.min()):.2f} °C; "
            f"values below -2.5 °C globally {int((a < -2.5).sum())}, coldest {float(a.min()):.2f} °C"
        )
    print("March 2000 salinity:")
    for label, path in salts:
        a = load(path)
        b = box(a, LAPTEV)
        print(
            f"  {label}: {dict(a.sizes)}, units {a.attrs.get('units')!r}; Laptev max "
            f"{float(b.max()):.2f}; values above 42.5 globally {int((a > 42.5).sum())}, "
            f"saltiest {float(a.max()):.2f}"
        )

    columns = max(len(temps), len(salts))
    rows = [r for r in (temps, salts) if r]
    plt.rcParams.update(
        {
            "font.size": 9,
            "axes.titlesize": 10,
            "axes.titleweight": "bold",
            "text.color": "#191919",
        }
    )
    fig = plt.figure(
        figsize=(4 * columns + 1.6, 3.6 * len(rows)), constrained_layout=True
    )
    subfigs = np.atleast_1d(fig.subfigures(len(rows), 1))
    land = cfeature.NaturalEarthFeature(
        "physical",
        "land",
        "50m",
        facecolor="#d9d9d9",
        edgecolor="#666666",
        linewidth=0.4,
    )
    for r, row in enumerate(rows):
        is_temp = row is temps
        region = JAMES_BAY if is_temp else LAPTEV
        axes = []
        for c, (label, path) in enumerate(row):
            a = load(path)
            field = (
                box(a, region).isel(depth=0) if is_temp else box(a, region).max("depth")
            )
            ax = subfigs[r].add_subplot(1, columns, c + 1, projection=PC)
            if is_temp:
                mesh = ax.pcolormesh(
                    field.lon,
                    field.lat,
                    field,
                    transform=PC,
                    cmap=DIVERGING,
                    norm=TwoSlopeNorm(-1.8, -12, 8),
                    shading="nearest",
                )
                extreme = float(field.min())
            else:
                mesh = ax.pcolormesh(
                    field.lon,
                    field.lat,
                    field,
                    transform=PC,
                    cmap=BLUES,
                    vmin=25,
                    vmax=55,
                    shading="nearest",
                )
                extreme = float(field.max())
            ax.add_feature(land)
            ax.set_extent([*region["lon"], *region["lat"]], crs=PC)
            unit = "°C" if is_temp else "g/kg"
            word = "coldest at the surface" if is_temp else "saltiest in any column"
            ax.set_title(f"{label}\n{word}: {extreme:.1f} {unit}")
            axes.append(ax)
        if is_temp:
            text = (
                "June 1994 surface temperature (°C)\n"
                "orange: below −1.8 °C, where 33 g/kg seawater freezes"
            )
        else:
            text = "March 2000 column maximum\nabsolute salinity (g/kg)"
        subfigs[r].colorbar(mesh, ax=axes, shrink=0.9, label=text)
    fig.savefig(args.out, dpi=130)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
