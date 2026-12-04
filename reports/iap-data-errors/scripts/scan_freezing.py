# SPDX-FileCopyrightText: 2026 Samudra Authors
#
# SPDX-License-Identifier: Apache-2.0

"""Count IAP temperatures below the seawater freezing point, by size and depth.

Writes per-column month counts to --maps for plot_errors.py.

    python scan_freezing.py --store /path/to/argo-iap.zarr --maps freezing_maps.npz
"""

import numpy as np
from common import month_fields, months, open_iap, parser, pressure

EDGES = [-np.inf, -3, -1, -0.3, -0.1]
LABELS = ["more than 3", "1 to 3", "0.3 to 1", "0.1 to 0.3"]


def main():
    p = parser(__doc__)
    p.add_argument("--maps", default="freezing_maps.npz")
    args = p.parse_args()
    iap = open_iap(args.store)
    depth, lat, lon = iap.depth_std.values, iap.lat.values, iap.lon.values
    pres = pressure(iap)
    stamps = months(args.start, args.end)

    counts = np.zeros(len(LABELS), int)
    by_depth = np.zeros((len(LABELS), depth.size), int)
    gross = np.zeros(
        (lat.size, lon.size), int
    )  # months with a value > 1 degC below freezing
    small = np.zeros((lat.size, lon.size), int)  # months with only 0.1-1 degC below
    total = 0
    for stamp in stamps:
        _, _, d = month_fields(iap, stamp, pres)
        total += int(np.isfinite(d).sum())
        for k in range(len(LABELS)):
            hit = (d >= EDGES[k]) & (d < EDGES[k + 1])
            counts[k] += int(hit.sum())
            by_depth[k] += hit.sum((1, 2))
        has_gross = (d < -1).any(0)
        gross += has_gross
        small += ((d < -0.1) & (d >= -1)).any(0) & ~has_gross

    print(f"{len(stamps)} months, {total} values with both temperature and salinity")
    for k, label in enumerate(LABELS):
        print(
            f"{label:>12} degC below freezing: {counts[k]:>10} ({100 * counts[k] / total:.3f}%)"
        )
    print("more than 1 degC below freezing, by depth (m):")
    for z, n in zip(depth, by_depth[0] + by_depth[1]):
        if n:
            print(f"  {z:6.0f} {n:8d}")
    ocean = int(np.isfinite(iap.temp.isel(time=0, depth_std=0)).sum().values)
    print(
        f"columns with a gross error in some month: {int((gross > 0).sum())} of {ocean}"
    )
    print(f"columns with only small mismatches in some month: {int((small > 0).sum())}")
    np.savez(args.maps, gross=gross, small=small, lat=lat, lon=lon, months=len(stamps))


if __name__ == "__main__":
    main()
