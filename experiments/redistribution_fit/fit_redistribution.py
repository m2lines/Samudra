# SPDX-FileCopyrightText: 2026 Samudra Authors
#
# SPDX-License-Identifier: Apache-2.0

"""Gate 3 of the heat-conservation plan: how well can the conserving redistribution
operator (samudra.redistribution) reproduce OM4's own 5-day temperature steps, with
no network at all?

    python fit_redistribution.py OM4.zarr GEOMETRY.npz OUT.json

For a few OM4 step pairs (theta_t -> theta_{t+1}, surface flux hfds_t), the 26
neighbour proposals of every cell and the surface gate are fitted directly by Adam
to minimise the volume-weighted squared error against theta_{t+1}. That is the best
one-step temperature any level C head could produce with this stencil, iteration
count and substep count. Reported per configuration and pair, against persistence
(theta_t, plus the surface heat added uniformly over each column's top 50 m):

  - volume-weighted RMSE (degC), whole ocean and by depth band (0-700, 700-2000, 2000+ m)
  - the fraction of persistence's mean squared error the fit removes
  - imbalance after fitting (how far from the maximum principle the fitted plan is)
  - global heat error of the fitted step vs OM4's (should be the store's own budget residual)
"""

import json
import sys
import time

import numpy as np
import torch
import xarray as xr

from samudra.redistribution import NUM_OFFSETS, Redistribution, surface_input

STEP = 5 * 86400.0
STORE, GEOM, OUT = sys.argv[1:4]
import os
dev = torch.device(os.environ.get("DEVICE", "cuda"))
ds = xr.open_zarr(STORE, decode_times=False)
geo = np.load(GEOM)
V = torch.from_numpy(geo["volume"]).to(dev)
A = torch.from_numpy(geo["surface_area"]).to(dev)
n_lev = V.shape[0]
dz = ds.dz.values.astype("f8")
top = np.concatenate([[0], np.cumsum(dz)[:-1]])
mid = top + dz / 2
bands = {"0-700": mid < 700, "700-2000": (mid >= 700) & (mid < 2000), "2000+": mid >= 2000}
n_gate = int((top < 50).sum())
t_days = ds.time.values
yr = 1958 + t_days / 365.25
# Four seasons of 2010 (training years) and one of 1990.
picks_all = [int(np.argmin(abs(yr - y))) for y in (2010.05, 2010.30, 2010.55, 2010.80, 1990.55)]
picks = picks_all[: int(os.environ.get("PAIRS", len(picks_all)))]
if "ONLY_PAIR" in os.environ:
    picks = [picks_all[int(os.environ["ONLY_PAIR"])]]


def load(i):
    th = np.stack([ds[f"thetao_{k}"].isel(time=i).values for k in range(n_lev)])
    return torch.from_numpy(np.nan_to_num(th.astype("f8")))[None].to(dev)


def rmse(x, y, mask=None):
    w = V if mask is None else V * torch.as_tensor(mask, device=dev)[:, None, None]
    return float(torch.sqrt(((x - y) ** 2 * w).sum() / w.sum()))


def heat(x):
    return float((x * V).sum() * 1035.0 * 3992.0)


configs_all = [dict(iterations=8, substeps=1), dict(iterations=8, substeps=4), dict(iterations=16, substeps=4)]
configs = configs_all[: int(os.environ.get("CONFIGS", len(configs_all)))]
steps = int(os.environ.get("FIT_STEPS", "300"))
res = {"_note": __doc__, "n_gate_levels": n_gate, "fit_steps": steps, "pairs": {}}
for i in picks:
    th0, th1 = load(i), load(i + 1)
    flux = torch.from_numpy(np.nan_to_num(ds.hfds.isel(time=i).values.astype("f8")))[None].to(dev)
    pers = surface_input(th0, flux, torch.zeros(1, n_gate, *A.shape, device=dev, dtype=torch.float64),
                         volume=V, surface_area=A, step_seconds=STEP)
    key = f"{yr[i]:.2f}"
    entry = {"persistence": {"rmse": rmse(pers, th1), **{b: rmse(pers, th1, m) for b, m in bands.items()}},
             "om4_minus_flux_heat_ZJ": (heat(th1) - heat(pers)) / 1e21}
    for cfg in configs:
        op = Redistribution(V, **cfg).to(dev)
        logits = torch.full((1, NUM_OFFSETS, *V.shape), -8.0, device=dev, requires_grad=True)
        gate = torch.zeros(1, n_gate, *A.shape, device=dev, requires_grad=True)
        opt = torch.optim.Adam([logits, gate], lr=0.1)
        t = time.time()
        for s in range(steps):
            opt.zero_grad()
            x = surface_input(op(th0, logits), flux, gate, volume=V, surface_area=A, step_seconds=STEP)
            loss = (((x - th1) ** 2) * V).sum() / V.sum()
            loss.backward()
            opt.step()
        with torch.no_grad():
            x = surface_input(op(th0, logits), flux, gate, volume=V, surface_area=A, step_seconds=STEP)
            name = f"it{cfg['iterations']}_sub{cfg['substeps']}"
            entry[name] = {
                "rmse": rmse(x, th1),
                **{b: rmse(x, th1, m) for b, m in bands.items()},
                "mse_removed_vs_persistence": 1 - rmse(x, th1) ** 2 / entry["persistence"]["rmse"] ** 2,
                "imbalance_max": float(op.imbalance(logits)),
                "heat_error_vs_om4_ZJ": (heat(x) - heat(th1)) / 1e21,
                "heat_change_minus_flux_ZJ": (heat(x) - heat(pers)) / 1e21,
                "seconds": round(time.time() - t, 1),
            }
        print(key, name, json.dumps(entry[name]), flush=True)
    res["pairs"][key] = entry
    json.dump(res, open(OUT, "w"), indent=1)
print("persistence", {k: v["persistence"] for k, v in res["pairs"].items()})
