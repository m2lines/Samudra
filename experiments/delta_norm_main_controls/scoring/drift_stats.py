# SPDX-FileCopyrightText: 2026 Samudra Authors
#
# SPDX-License-Identifier: Apache-2.0

"""Year-1 and last-year means of global SST/SSS bias and the hottest SST, per rollout (same as report_figures.rollout)."""

import json
import sys

import numpy as np
import xarray as xr

YEAR = 73
truth = xr.open_zarr(sys.argv[1])
out = {}
for arg in sys.argv[3:]:
    k, p = arg.split("=", 1)
    z = xr.open_zarr(p + "/predictions.zarr")
    times = z.time
    area = (z.areacello if "areacello" in z else truth.areacello).values
    sst = (z.thetao.isel(lev=0) if "thetao" in z else z.thetao_0).values.astype("f8")
    sss = (z.so.isel(lev=0) if "so" in z else z.so_0).values.astype("f8")
    tsst = truth.thetao_0.sel(time=times).values.astype("f8")
    tsss = truth.so_0.sel(time=times).values.astype("f8")
    w = np.where(np.isfinite(tsst[0]), area, 0)
    wet = w > 0

    def g(a, w=w):
        return np.nansum(a * w, axis=(1, 2)) / w.sum()

    sb, ssb = g(sst) - g(tsst), g(sss) - g(tsss)
    mx = np.nanmax(np.where(wet, sst, np.nan), axis=(1, 2))
    tmx = np.nanmax(np.where(wet, tsst, np.nan), axis=(1, 2))

    def f(s):
        return [float(s[:YEAR].mean()), float(s[-YEAR:].mean())]

    out[k] = {
        "sst_bias": f(sb),
        "sss_bias": f(ssb),
        "sst_max": f(mx),
        "sst_max_peak": float(mx.max()),
        "truth_max": f(tmx),
        "n": len(times),
    }
    print(k, out[k], flush=True)
json.dump(out, open(sys.argv[2], "w"), indent=1)
