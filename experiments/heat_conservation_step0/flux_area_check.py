# SPDX-FileCopyrightText: 2026 Samudra Authors
#
# SPDX-License-Identifier: Apache-2.0

"""Is the earlier diagnostic's -10 ZJ/yr OM4 budget residual its flux area? Integrate hfds over
areacello * wet_0 (as budget_resid.py did) and over areacello * ocean_fraction_0 (as step 0a does), 2014-2022
and over the whole record, in ZJ/yr.
"""

import json
import sys

import numpy as np
import xarray as xr

s = xr.open_zarr(sys.argv[1], decode_times=False)
area = s.areacello.values.astype("f8")
wet = s.mask_0.values.astype(bool)
frac = np.nan_to_num(s.ocean_fraction.isel(lev=0).values.astype("f8"))
h = np.nan_to_num(s.hfds.values.astype("f8"))
t = s.time.values.astype("f8")
yr = 1958 + t / 365.25
ZJYR = 365.25 * 86400 / 1e21
out = {}
for name, sel in {
    "all": np.ones_like(yr, bool),
    "2014-2022": (yr >= 2014) & (yr < 2023),
}.items():
    hw = h[sel].mean(0)
    out[name] = {
        "wet_area": float((hw * area * wet).sum() * ZJYR),
        "ocean_fraction_area": float((hw * area * frac * wet).sum() * ZJYR),
        "partial_cells_only": float((hw * area * (1 - frac) * wet).sum() * ZJYR),
        "n_partial_cells": int(((frac < 1) & wet).sum()),
    }
print(json.dumps(out, indent=1))
