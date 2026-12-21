# SPDX-FileCopyrightText: 2026 Samudra Authors
#
# SPDX-License-Identifier: Apache-2.0

"""OHC trends (ZJ/yr) by depth band for rollouts and OM4, as samudra.viz reports them.

    python ohc_trends.py OM4.zarr OUT.json NAME=EVAL_RUN_DIR [...]

Slope per 5-day step x 73, with samudra.viz's constants (c_p 3850, rho 1025).
Each level's thickness is clipped to the band; cells are OM4's wet cells.
"""

import json
import sys

import numpy as np
import xarray as xr

RHO, CP, BANDS = (
    1025.0,
    3850.0,
    {
        "full": (0, 1e9),
        "0-700": (0, 700),
        "700-2000": (700, 2000),
        "2000-6000": (2000, 1e9),
    },
)
truth = xr.open_zarr(sys.argv[1])
dz = truth.dz.values.astype("f8")
top = np.concatenate([[0], np.cumsum(dz)[:-1]])
bot = top + dz
area = truth.areacello.values.astype("f8")


def heat(get, n):  # J per band per time, given get(k) -> (time, y, x)
    out = {b: np.zeros(n) for b in BANDS}
    for k in range(len(dz)):
        wet = truth[f"mask_{k}"].values.astype(bool)
        col = np.nansum(
            np.where(wet, get(k).astype("f8"), 0.0) * np.where(wet, area, 0.0),
            axis=(1, 2),
        )
        for b, (lo, hi) in BANDS.items():
            out[b] += RHO * CP * col * max(0.0, min(bot[k], hi) - max(top[k], lo))
    return out


def slope(h):
    return [
        round(float(x) / 1e21, 1)
        for x in (h[: len(h) // 73 * 73].reshape(-1, 73).mean(1) - h[:73].mean())
    ]


def _old(h):
    return float(np.polyfit(np.arange(len(h)), h, 1)[0] * 73 / 1e21)


res = {}
for arg in sys.argv[3:]:
    name, run = arg.split("=", 1)
    z = xr.open_zarr(run + "/predictions.zarr")
    times = z.time
    n = len(times)
    res[name] = {
        b: slope(h)
        for b, h in heat(
            lambda k: (
                z.thetao.isel(lev=k) if "thetao" in z else z[f"thetao_{k}"]
            ).values,
            n,
        ).items()
    }
    if "om4" not in res:
        res["om4"] = {
            b: slope(h)
            for b, h in heat(
                lambda k: truth[f"thetao_{k}"].sel(time=times).values, n
            ).items()
        }
    print(name, res[name], "om4", res["om4"], flush=True)
json.dump(res, open(sys.argv[2], "w"), indent=1)
