# SPDX-FileCopyrightText: 2026 Samudra Authors
#
# SPDX-License-Identifier: Apache-2.0
# mypy: disable-error-code="import-untyped,import-not-found,attr-defined"

"""Figure 1: where IAP temperature falls below freezing, plus two zoomed examples.

Reads the per-column counts written by scan_freezing.py.

    python plot_errors.py --store /path/to/argo-iap.zarr --maps freezing_maps.npz --out iap_errors.png
"""

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import matplotlib
import numpy as np
import xarray as xr
from common import month_fields, open_iap, parser, pressure

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import (  # noqa: E402
    LinearSegmentedColormap,
    LogNorm,
    TwoSlopeNorm,
)

BLUES = LinearSegmentedColormap.from_list(
    "blues", ["#cce3fd", "#6aabf1", "#257de0", "#1757ac", "#0e3d7e"]
)
ORANGES = LinearSegmentedColormap.from_list(
    "oranges", ["#fde0cf", "#f9a77a", "#f47230", "#c2410c", "#7c2d12"]
)
DIVERGING = LinearSegmentedColormap.from_list(
    "div", ["#c2410c", "#f47230", "#fbd3bd", "#e6e6e6", "#b6d5f8", "#338ced", "#0f4a96"]
)
PC = ccrs.PlateCarree()


def land():
    return cfeature.NaturalEarthFeature(
        "physical",
        "land",
        "50m",
        facecolor="#d9d9d9",
        edgecolor="#666666",
        linewidth=0.4,
    )


def annotate(ax, text, point, where):
    transform = PC._as_mpl_transform(ax)
    ax.annotate(
        text,
        point,
        xytext=where,
        xycoords=transform,
        textcoords=transform,
        arrowprops=dict(arrowstyle="-", color="#191919", lw=0.8),
        fontweight="bold",
    )


def main():
    p = parser(__doc__)
    p.add_argument("--maps", default="freezing_maps.npz")
    p.add_argument("--out", default="iap_errors.png")
    args = p.parse_args()
    iap = open_iap(args.store)
    lat, lon = iap.lat.values, iap.lon.values
    pres = pressure(iap)
    maps = np.load(args.maps)
    n = int(maps["months"])

    def field(values, box):
        return xr.DataArray(
            values, coords=dict(lat=lat, lon=lon), dims=("lat", "lon")
        ).sel(**box)

    plt.rcParams.update(
        {
            "font.size": 9,
            "axes.titlesize": 10,
            "axes.titleweight": "bold",
            "text.color": "#191919",
        }
    )
    fig = plt.figure(figsize=(12, 7.8), constrained_layout=True)
    grid = fig.add_gridspec(2, 2)

    for slot, counts, cmap, title, mark in [
        (
            grid[0, 0],
            maps["gross"],
            ORANGES,
            "A. Gross errors: more than 1 °C below freezing",
            True,
        ),
        (
            grid[0, 1],
            maps["small"],
            BLUES,
            "B. Small mismatches only: 0.1–1 °C below freezing",
            False,
        ),
    ]:
        ax = fig.add_subplot(slot, projection=ccrs.Robinson(central_longitude=200))
        mesh = ax.pcolormesh(
            lon,
            lat,
            np.where(counts > 0, counts, np.nan),
            transform=PC,
            cmap=cmap,
            norm=LogNorm(1, n),
            shading="nearest",
            rasterized=True,
        )
        ax.add_feature(land())
        ax.set_global()
        if mark:
            for y, x, label in [(53, 280, "C"), (73, 128, "D")]:
                ax.plot(
                    x,
                    y,
                    marker="s",
                    markersize=9,
                    markerfacecolor="none",
                    markeredgecolor="#191919",
                    markeredgewidth=1.2,
                    transform=PC,
                )
                ax.text(x + 4, y + 3, label, transform=PC, fontweight="bold")
        fig.colorbar(
            mesh,
            ax=ax,
            orientation="horizontal",
            shrink=0.7,
            pad=0.02,
            label=f"months with such a value in the column, of {n} (log scale)",
        )
        ax.set_title(title)

    t, _, d = month_fields(iap, "1994-06", pres)
    ax = fig.add_subplot(grid[1, 0], projection=PC)
    box = dict(lon=slice(276, 284), lat=slice(50.5, 56))
    sub = field(d[0], box)
    mesh = ax.pcolormesh(
        sub.lon,
        sub.lat,
        sub,
        transform=PC,
        cmap=DIVERGING,
        norm=TwoSlopeNorm(0, -10, 10),
        shading="nearest",
    )
    ax.add_feature(land())
    ax.set_extent([276, 284, 50.5, 56], crs=PC)
    temp = field(t[0], box)
    i, j = np.unravel_index(np.nanargmin(temp.values), temp.shape)
    annotate(
        ax,
        f"{float(temp.values[i, j]):.1f} °C",
        (float(temp.lon[j]), float(temp.lat[i])),
        (280.6, 51.2),
    )
    fig.colorbar(
        mesh,
        ax=ax,
        shrink=0.85,
        label="surface temperature minus freezing point (°C)\n"
        "orange: colder than seawater can be",
    )
    ax.set_title("C. James Bay surface, June 1994")

    _, s, _ = month_fields(iap, "2000-03", pres)
    ax = fig.add_subplot(grid[1, 1], projection=PC)
    box = dict(lon=slice(116, 136), lat=slice(70.5, 77.5))
    sal = field(np.nanmax(s, 0), box)
    mesh = ax.pcolormesh(
        sal.lon,
        sal.lat,
        sal,
        transform=PC,
        cmap=BLUES,
        vmin=25,
        vmax=55,
        shading="nearest",
    )
    ax.contour(
        sal.lon,
        sal.lat,
        sal,
        levels=[42.5],
        colors="#c2410c",
        linewidths=1.6,
        transform=PC,
    )
    ax.add_feature(land())
    ax.set_extent([116, 136, 70.5, 77.5], crs=PC)
    i, j = np.unravel_index(np.nanargmax(sal.values), sal.shape)
    annotate(
        ax,
        f"{float(sal.values[i, j]):.1f} g/kg",
        (float(sal.lon[j]), float(sal.lat[i])),
        (117, 77.0),
    )
    fig.colorbar(
        mesh,
        ax=ax,
        shrink=0.85,
        label="column maximum absolute salinity (g/kg)\n"
        "orange line: 42.5, above any open sea",
    )
    ax.set_title("D. Laptev Sea by the Lena delta, March 2000")
    fig.savefig(args.out, dpi=130)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
