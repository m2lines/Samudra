# SPDX-FileCopyrightText: 2026 Samudra Authors
#
# SPDX-License-Identifier: Apache-2.0

"""Where does IAP absolute salinity exceed 41, 42.5 and 45 g/kg? Counts by region.

python scan_salinity.py --store /path/to/argo-iap.zarr
"""

import numpy as np
from common import months, open_iap, parser

THRESHOLDS = [41, 42.5, 45]


def main():
    args = parser(__doc__).parse_args()
    iap = open_iap(args.store)
    lat, lon = iap.lat.values, iap.lon.values
    LAT, LON = np.meshgrid(lat, lon, indexing="ij")
    regions = {
        "Persian Gulf": (LAT > 23) & (LAT < 31) & (LON > 47) & (LON < 57),
        "Red Sea": (LAT > 12) & (LAT < 30) & (LON > 32) & (LON < 44),
        "Mediterranean": (LAT > 30) & (LAT < 46) & ((LON > 354) | (LON < 37)),
        "Arctic (>65N)": LAT > 65,
    }
    regions["elsewhere"] = ~np.any(list(regions.values()), axis=0)
    counts = {r: [0] * len(THRESHOLDS) for r in regions}
    maxima = {r: -np.inf for r in regions}
    worst = []
    for stamp in months(args.start, args.end):
        s = (
            iap.salt.sel(time=stamp)
            .isel(time=0)
            .transpose("depth_std", "lat", "lon")
            .values
        )
        for r, mask in regions.items():
            values = s[:, mask]
            for k, t in enumerate(THRESHOLDS):
                counts[r][k] += int((values > t).sum())
            if np.isfinite(values).any():
                maxima[r] = max(maxima[r], float(np.nanmax(values)))
        column_max = np.nanmax(s, 0)
        if np.nanmax(column_max) > 42.5:
            i, j = np.unravel_index(np.nanargmax(column_max), column_max.shape)
            worst.append(
                (stamp, round(float(column_max[i, j]), 1), float(lat[i]), float(lon[j]))
            )
    print("region           " + "  ".join(f">{t:<5}" for t in THRESHOLDS) + "  max")
    for r in regions:
        print(
            f"{r:<16} " + "  ".join(f"{n:>6}" for n in counts[r]) + f"  {maxima[r]:.1f}"
        )
    print(f"months with a value above 42.5: {len(worst)}; saltiest cell in each:")
    for stamp, value, y, x in worst:
        print(f"  {stamp}  {value:5.1f} g/kg at {y:+.1f} N, {x:.1f} E")


if __name__ == "__main__":
    main()
