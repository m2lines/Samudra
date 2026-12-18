# SPDX-FileCopyrightText: 2026 Samudra Authors
#
# SPDX-License-Identifier: Apache-2.0

"""Gate 3, second pass: does the no-network fit's skill survive a balanced plan?

The first pass (fit_redistribution.py) removed 75-96% of persistence's error, but
its fitted plans were far from balanced (cells receiving up to 1.6x their volume),
which is what lets the operator create new extremes. Here, per OM4 step pair:

  free8      : 8 iterations, 4 substeps, no penalty (the first pass's best)
  free8@128  : free8's fitted logits re-scored with 128 iterations (balanced)
  pen{lam}   : 8 iterations, 4 substeps, loss + lam * volume-mean (received/V - 1)^2
  it32       : 32 iterations, 4 substeps, no penalty

and for each: RMSE (whole, by band), share of persistence MSE removed, imbalance
(max, 99th percentile, volume-mean |received/V - 1|), and new extremes: the share of
wet cells whose temperature leaves the range of the previous step's wet cells
within 4 cells / 4 levels (the reach of 4 substeps), and the largest excursion, set
against OM4's own next step on the same test. The surface input is added after the
redistribution, so the extremes test is applied to the redistribution alone (before
surface input) and, for OM4, to theta_{t+1} minus the column heat added uniformly.

    python fit_redistribution_v2.py OM4.zarr GEOMETRY.npz OUT.json   (env ONLY_PAIR)
"""

import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
import xarray as xr

from samudra.redistribution import NUM_OFFSETS, OFFSETS, Redistribution, _unshift, surface_input

STEP = 5 * 86400.0
REACH = 4
STORE, GEOM, OUT = sys.argv[1:4]
dev = torch.device(os.environ.get("DEVICE", "cuda"))
steps = int(os.environ.get("FIT_STEPS", "300"))
ds = xr.open_zarr(STORE, decode_times=False)
geo = np.load(GEOM)
V = torch.from_numpy(geo["volume"]).to(dev)
A = torch.from_numpy(geo["surface_area"]).to(dev)
wet = V > 0
n_lev = V.shape[0]
dz = ds.dz.values.astype("f8")
top = np.concatenate([[0], np.cumsum(dz)[:-1]])
mid = top + dz / 2
bands = {"0-700": mid < 700, "700-2000": (mid >= 700) & (mid < 2000), "2000+": mid >= 2000}
n_gate = int((top < 50).sum())
yr = 1958 + ds.time.values / 365.25
picks = [int(np.argmin(abs(yr - y))) for y in (2010.05, 2010.30, 2010.55, 2010.80, 1990.55)]
if "ONLY_PAIR" in os.environ:
    picks = [picks[int(os.environ["ONLY_PAIR"])]]


def load(i):
    th = np.stack([ds[f"thetao_{k}"].isel(time=i).values for k in range(n_lev)])
    return torch.from_numpy(np.nan_to_num(th.astype("f8")))[None].to(dev)


def rmse(x, y, mask=None):
    w = V if mask is None else V * torch.as_tensor(mask, device=dev)[:, None, None]
    return float(torch.sqrt(((x - y) ** 2 * w).sum() / w.sum()))


def neighbourhood(th):
    """Min and max of wet theta within REACH cells/levels (longitude wraps)."""
    big = 1e9
    hi = torch.where(wet, th, -big)[:, None]
    lo = torch.where(wet, -th, -big)[:, None]
    out = []
    for x in (hi, lo):
        x = F.pad(x, (REACH, REACH, 0, 0, 0, 0), mode="circular")
        x = F.pad(x, (0, 0, REACH, REACH, REACH, REACH), value=-big)
        out.append(F.max_pool3d(x, 2 * REACH + 1, stride=1)[:, 0])
    return -out[1], out[0]


def extremes(prev, new):
    lo, hi = neighbourhood(prev)
    over = torch.clamp(new - hi, min=0) + torch.clamp(lo - new, min=0)
    over = torch.where(wet, over, 0.0)
    return {"share_new_extreme": float((over > 1e-6).sum() / wet.sum()),
            "max_excursion_C": float(over.max())}


def received_ratio(op, logits):
    t_move, t_stay = op.transport(logits)
    rec = t_stay
    for o, offset in enumerate(OFFSETS):
        rec = rec + _unshift(t_move[:, o], offset, 0.0)
    return torch.where(wet, rec / V.clamp_min(1e-300), 1.0)


def imbalance(op, logits):
    r = (received_ratio(op, logits) - 1).abs()[:, wet]
    return {"imb_max": float(r.max()), "imb_p99": float(torch.quantile(r.float()[0], 0.99)),
            "imb_vmean": float(((received_ratio(op, logits) - 1).abs() * V).sum() / V.sum())}


res = {"_note": __doc__, "fit_steps": steps, "reach": REACH, "pairs": {}}
for i in picks:
    th0, th1 = load(i), load(i + 1)
    flux = torch.from_numpy(np.nan_to_num(ds.hfds.isel(time=i).values.astype("f8")))[None].to(dev)
    zero_gate = torch.zeros(1, n_gate, *A.shape, device=dev, dtype=torch.float64)
    pers = surface_input(th0, flux, zero_gate, volume=V, surface_area=A, step_seconds=STEP)
    key = f"{yr[i]:.2f}"
    p_rmse = rmse(pers, th1)
    # OM4's own step, with the surface heat removed the same uniform way.
    om4_interior = th1 - (pers - th0)
    entry = {"persistence": {"rmse": p_rmse, **{b: rmse(pers, th1, m) for b, m in bands.items()}},
             "om4_extremes": extremes(th0, om4_interior)}

    def fit(iters, lam):
        op = Redistribution(V, iterations=iters, substeps=4).to(dev)
        logits = torch.full((1, NUM_OFFSETS, *V.shape), -8.0, device=dev, requires_grad=True)
        gate = torch.zeros(1, n_gate, *A.shape, device=dev, requires_grad=True)
        opt = torch.optim.Adam([logits, gate], lr=0.1)
        for _ in range(steps):
            opt.zero_grad()
            x = surface_input(op(th0, logits), flux, gate, volume=V, surface_area=A, step_seconds=STEP)
            loss = (((x - th1) ** 2) * V).sum() / V.sum()
            if lam:
                r = received_ratio(op, logits)
                loss = loss + lam * (((r - 1) ** 2) * V).sum() / V.sum()
            loss.backward()
            opt.step()
        return logits.detach(), gate.detach()

    def score(name, iters, logits, gate, t):
        op = Redistribution(V, iterations=iters, substeps=4).to(dev)
        with torch.no_grad():
            inner = op(th0, logits)
            x = surface_input(inner, flux, gate, volume=V, surface_area=A, step_seconds=STEP)
            r = rmse(x, th1)
            entry[name] = {"rmse": r, **{b: rmse(x, th1, m) for b, m in bands.items()},
                           "mse_removed_vs_persistence": 1 - r**2 / p_rmse**2,
                           **imbalance(op, logits), **extremes(th0, inner),
                           "seconds": round(time.time() - t, 1)}
        print(key, name, json.dumps(entry[name]), flush=True)

    t = time.time()
    lg, gt = fit(8, 0.0)
    score("free8", 8, lg, gt, t)
    score("free8@128", 128, lg, gt, t)
    for lam in (0.03, 1.0):
        t = time.time()
        lg, gt = fit(8, lam)
        score(f"pen{lam}", 8, lg, gt, t)
    t = time.time()
    lg, gt = fit(32, 0.0)
    score("it32", 32, lg, gt, t)
    print(key, "om4", json.dumps(entry["om4_extremes"]), "persistence", json.dumps(entry["persistence"]), flush=True)
    res["pairs"][key] = entry
    json.dump(res, open(OUT, "w"), indent=1)
