# SPDX-FileCopyrightText: 2026 Samudra Authors
#
# SPDX-License-Identifier: Apache-2.0

"""Step 0 of the heat-conservation direction: what the stored OM4 data allow, before any training.

    python conservation_step0.py budget  OM4.zarr VOL.npz OUT.json
    python conservation_step0.py maxprin OM4.zarr VOL.npz OUT.json OUT_FLAGS.npz [STRIDE]

budget (0a). The stored data's own global heat budget, per 5-day step:
    r_t = [H(t) - H(t-1)] - F_t dt,     F_t = sum(hfds * areacello * ocean_fraction_0) (+ geothermal)
for three volume weightings of H (the store's areacello x ocean_fraction x dz, the true partial-cell volumes
from VOL.npz, and the earlier diagnostic's areacello x dz on wet cells) and three flux alignments (the flux
stored at t, at t-1, and their mean). Then r_t is split as c + telescoping part + spikes + rest:
    c                   the mean, ZJ/yr (also per decade)
    lag1                lag-1 autocorrelation of r - c (a pure telescoping term gives about -0.5)
    vr[k]               var(S_{t+k} - S_t) / (k var r), S the cumulative sum of r - c: 1 for a random walk,
                        near 0 when the residual telescopes (cancels over time)
    drift8y_zj          the largest |S_{t+584} - S_t|, the heat the residual could add over an 8-year rollout
    spikes              steps whose deseasonalised residual has a robust z-score above 5, and the mean residual
                        on the 6-day steps across leap years against the 5-day steps
Salt is checked the same way, with no flux (total salt should not change).

maxprin (0b). How often OM4's own next temperature falls outside the range of its neighbours' current
temperatures, the discrete maximum principle that a conserving redistribution head would impose. For stencils
of horizontal radius rh and vertical radius rv (cells), per level: the share of wet cells outside the range by
more than 1e-3 degC, the mean and 99th-percentile exceedance, and the same after a generous surface allowance
(all of a step's surface heat flux put into the top level, applied to the top 100 m). OUT_FLAGS.npz holds the
per-cell violation frequency for two stencils: the candidate flagged cells for a Huber term.

Heat uses MOM6's rho0 c_p = 1035 x 3992.
"""

import json
import sys
import time as _time

import numpy as np
import xarray as xr
from scipy import ndimage

RHO_CP = 1035.0 * 3992.0
ZJ = 1e21
STEPS_PER_YEAR = 73
BANDS = {
    "full": (0.0, 1e9),
    "0-700": (0.0, 700.0),
    "700-2000": (700.0, 2000.0),
    "2000+": (2000.0, 1e9),
}

mode, store, volp = sys.argv[1], sys.argv[2], sys.argv[3]
ds = xr.open_zarr(store, decode_times=False)
nlev = ds.sizes["lev"]
vol = np.load(volp)
dz = ds.dz.values.astype("f8")
top = np.concatenate([[0.0], np.cumsum(dz)[:-1]])
area = ds.areacello.values.astype("f8")
frac = np.nan_to_num(ds.ocean_fraction.values.astype("f8"))
mask = np.stack([ds[f"mask_{k}"].values.astype(bool) for k in range(nlev)])
v_store = np.where(mask, area[None] * frac * dz[:, None, None], 0.0)
assert np.allclose(v_store, vol["vol_store"]), "VOL.npz was built for a different store"
v_true = vol["vol_true"]
v_old = np.where(
    mask, area[None] * dz[:, None, None], 0.0
)  # the 2026-12-17 diagnostic's weights
tdays = ds.time.values.astype("f8")
nt = int(__import__("os").environ.get("STEPS", len(tdays)))
tdays = tdays[:nt]
dt = np.diff(tdays) * 86400.0
log = lambda *a: print(f"[{_time.strftime('%H:%M:%S')}]", *a, flush=True)


def band_weights(v):
    """Per band, level weights x volume: the share of each cell's water column inside the band."""
    eff = np.where(
        v_store > 0, dz[:, None, None] * v / np.where(v_store > 0, v_store, 1.0), 0.0
    )
    out = {}
    for b, (lo, hi) in BANDS.items():
        ov = np.clip(
            np.minimum(top[:, None, None] + eff, hi)
            - np.maximum(top[:, None, None], lo),
            0.0,
            None,
        )
        out[b] = np.where(eff > 0, v * ov / np.where(eff > 0, eff, 1.0), 0.0)
    return out


def stats(r, unit=ZJ):
    """Split a per-step residual series (J or kg) into constant, telescoping part, spikes and rest."""
    c = float(r.mean())
    x = r - c
    S = np.concatenate([[0.0], np.cumsum(x)])
    var = float(x.var())
    vr = {}
    for k in (k for k in (1, 8, 73, 292, 584) if k < len(r)):
        d = S[k:] - S[:-k]
        vr[str(k)] = round(float(d.var() / (k * var)), 4)
    soy = np.arange(len(r)) % STEPS_PER_YEAR
    clim = np.array([x[soy == j].mean() for j in range(STEPS_PER_YEAR)])
    de = x - clim[soy]
    med = np.median(de)
    mad = 1.4826 * np.median(np.abs(de - med))
    z = (de - med) / mad
    yr = STEPS_PER_YEAR
    w8 = S[584:] - S[:-584] if len(r) > 584 else S[-1:] - S[:1]
    decade = {}
    for y0 in range(1958, 2023, 10):
        i0, i1 = (y0 - 1958) * STEPS_PER_YEAR, min((y0 - 1948) * STEPS_PER_YEAR, len(r))
        if i1 - i0 > STEPS_PER_YEAR:
            decade[str(y0)] = round(float(r[i0:i1].mean()) * yr / unit, 3)
    return {
        "c_per_year": round(c * yr / unit, 3),
        "std_per_step_annualised": round(float(x.std()) * yr / unit, 3),
        "c_by_decade": decade,
        "seasonal_peak_to_peak_annualised": round(
            float(clim.max() - clim.min()) * yr / unit, 3
        ),
        "lag1": round(float(np.corrcoef(x[:-1], x[1:])[0, 1]), 4),
        "variance_ratio": vr,
        "cumsum_range": round(float(S.max() - S.min()) / unit, 3),
        "drift8y_max_abs": round(float(np.abs(w8).max()) / unit, 3),
        "drift8y_std": round(float(w8.std()) / unit, 3),
        "random_walk_8y_std": round(float(np.sqrt(584) * x.std()) / unit, 3),
        "n_spikes_z5": int((np.abs(z) > 5).sum()),
        "top_spikes": [
            [int(i), round(float(z[i]), 1), round(float(r[i]) / unit, 3)]
            for i in np.argsort(-np.abs(z))[:8]
        ],
    }


if mode == "budget":
    out_path = sys.argv[4]
    weights = {
        "true": band_weights(v_true),
        "store": band_weights(v_store),
        "old": {"full": v_old},
    }
    H = {w: {b: np.zeros(nt) for b in weights[w]} for w in weights}
    salt = {w: np.zeros(nt) for w in ("true", "store")}
    F = np.zeros(nt)
    a0 = np.where(mask[0], area * frac[0], 0.0)
    CH = 73
    for i0 in range(0, nt, CH):
        sl = slice(i0, min(i0 + CH, nt))
        hf = ds.hfds.isel(time=sl).values.astype("f8")
        F[sl] = np.nansum(np.where(mask[0], hf, 0.0) * a0, axis=(1, 2))
        for k in range(nlev):
            th = np.nan_to_num(
                np.where(
                    mask[k], ds[f"thetao_{k}"].isel(time=sl).values.astype("f8"), 0.0
                )
            )
            so = np.nan_to_num(
                np.where(mask[k], ds[f"so_{k}"].isel(time=sl).values.astype("f8"), 0.0)
            )
            for w, bw in weights.items():
                for b, wk in bw.items():
                    H[w][b][sl] += RHO_CP * np.einsum("tyx,yx->t", th, wk[k])
            salt["true"][sl] += np.einsum("tyx,yx->t", so, v_true[k])
            salt["store"][sl] += np.einsum("tyx,yx->t", so, v_store[k])
        log("steps", sl.stop, "of", nt)
    geo = float(vol["hfgeou_global_W"])
    fl = {"t": F[1:] * dt, "t-1": F[:-1] * dt, "mid": 0.5 * (F[1:] + F[:-1]) * dt}
    res = {
        "_note": __doc__.split("maxprin (0b)")[0].strip(),
        "n_steps": nt - 1,
        "volume_m3": {
            "true": float(v_true.sum()),
            "store": float(v_store.sum()),
            "old": float(v_old.sum()),
        },
        "flux_mean_ZJ_per_year": round(
            float(fl["mid"].mean()) * STEPS_PER_YEAR / ZJ, 3
        ),
        "geothermal_ZJ_per_year": round(geo * 365.25 * 86400 / ZJ, 3),
        "heat": {},
        "salt": {},
    }
    leap = np.isclose(dt, 6 * 86400.0)
    for w in H:
        for b in H[w]:
            dH = np.diff(H[w][b])
            res["heat"].setdefault(w, {})[b] = {
                "dH_per_year": round(float(dH.mean()) * STEPS_PER_YEAR / ZJ, 3)
            }
        dH = np.diff(H[w]["full"])
        for a, Fa in fl.items():
            for g in ("", "+geo"):
                r = dH - Fa - (geo * dt if g else 0.0)
                s = stats(r)
                s["slope_dH_on_F"] = round(float(np.polyfit(Fa, dH, 1)[0]), 4)
                s["corr_dH_F"] = round(float(np.corrcoef(Fa, dH)[0, 1]), 4)
                s["leap_minus_other_per_step"] = round(
                    float(r[leap].mean() - r[~leap].mean()) / ZJ, 4
                )
                res["heat"][w][f"r[{a}{g}]"] = s
        log(
            "heat",
            w,
            json.dumps(
                {
                    k: v["c_per_year"]
                    for k, v in res["heat"][w].items()
                    if k.startswith("r[")
                }
            ),
        )
    full_vol = {"true": v_true.sum(), "store": v_store.sum()}
    for w in salt:
        dS = np.diff(salt[w])
        s = stats(
            dS / salt[w].mean(), unit=1e-9
        )  # relative change of total salt, parts per billion
        s["mean_salinity_trend_psu_per_year"] = float(
            dS.mean() * STEPS_PER_YEAR / full_vol[w]
        )
        s["relative_total_salt_trend_per_year"] = float(
            dS.mean() * STEPS_PER_YEAR / salt[w].mean()
        )
        res["salt"][w] = s
    res["series"] = {
        "F_mid_J": fl["mid"].tolist(),
        "dt_s": dt.tolist(),
        **{f"H_{w}_{b}": H[w][b].tolist() for w in H for b in H[w]},
    }
    json.dump(res, open(out_path, "w"), indent=1)
    log("wrote", out_path)

elif mode == "maxprin":
    out_path, flags_path = sys.argv[4], sys.argv[5]
    stride = int(sys.argv[6]) if len(sys.argv) > 6 else 7
    configs = [(1, 1), (2, 1), (3, 1), (5, 1), (2, 2), (3, 2), (5, 2), (8, 2)]
    flag_cfgs = [(2, 1), (5, 2)]
    a0 = np.where(mask[0], area * frac[0], 0.0)
    shallow = top < 100.0
    acc = {
        cfg: {
            "n": np.zeros(nlev),
            "viol": np.zeros(nlev),
            "viol_allow": np.zeros(nlev),
            "exc_sum": np.zeros(nlev),
            "exc": [[] for _ in range(nlev)],
        }
        for cfg in configs
    }
    freq = {cfg: np.zeros((nlev,) + area.shape) for cfg in flag_cfgs}
    pairs = list(range(1, nt, stride))

    def load(i):
        return np.stack(
            [
                np.where(
                    mask[k], ds[f"thetao_{k}"].isel(time=i).values.astype("f8"), np.nan
                )
                for k in range(nlev)
            ]
        )

    for n, i in enumerate(pairs):
        a, b = load(i - 1), load(i)
        hf = np.nan_to_num(ds.hfds.isel(time=i).values.astype("f8"))
        allow_up = np.maximum(hf, 0.0) * dt[i - 1] / (RHO_CP * dz[0])
        allow_dn = np.maximum(-hf, 0.0) * dt[i - 1] / (RHO_CP * dz[0])
        hi_src = np.where(np.isnan(a), -np.inf, a)
        lo_src = np.where(np.isnan(a), np.inf, a)
        for cfg in configs:
            rh, rv = cfg
            size = (2 * rv + 1, 2 * rh + 1, 2 * rh + 1)
            mx = ndimage.maximum_filter(
                hi_src, size=size, mode=("nearest", "nearest", "wrap")
            )
            mn = ndimage.minimum_filter(
                lo_src, size=size, mode=("nearest", "nearest", "wrap")
            )
            up = np.where(np.isnan(b), 0.0, b - mx)
            dn = np.where(np.isnan(b), 0.0, mn - b)
            exc = np.maximum(np.maximum(up, dn), 0.0)
            bad = exc > 1e-3
            up_a = np.where(shallow[:, None, None], up - allow_up[None], up)
            dn_a = np.where(shallow[:, None, None], dn - allow_dn[None], dn)
            bad_a = np.maximum(up_a, dn_a) > 1e-3
            wet = ~np.isnan(b)
            s = acc[cfg]
            s["n"] += wet.sum(axis=(1, 2))
            s["viol"] += bad.sum(axis=(1, 2))
            s["viol_allow"] += (bad_a & wet).sum(axis=(1, 2))
            s["exc_sum"] += np.where(bad, exc, 0.0).sum(axis=(1, 2))
            if n % 4 == 0:
                for k in range(nlev):
                    e = exc[k][bad[k]]
                    if e.size:
                        s["exc"][k].append(e)
            if cfg in freq:
                freq[cfg] += bad
        if n % 50 == 0:
            log("pair", n, "of", len(pairs))
    res = {
        "_note": __doc__.split("maxprin (0b).")[1].split("Heat uses")[0].strip(),
        "n_pairs": len(pairs),
        "stride": stride,
        "levels_top_m": top.tolist(),
        "configs": {},
    }
    for cfg, s in acc.items():
        per = []
        for k in range(nlev):
            e = np.concatenate(s["exc"][k]) if s["exc"][k] else np.zeros(1)
            per.append(
                {
                    "share_outside": round(float(s["viol"][k] / s["n"][k]), 5),
                    "share_outside_after_surface_allowance": round(
                        float(s["viol_allow"][k] / s["n"][k]), 5
                    ),
                    "mean_exceedance_degC": round(
                        float(s["exc_sum"][k] / max(s["viol"][k], 1)), 4
                    ),
                    "p99_exceedance_degC": round(float(np.percentile(e, 99)), 4),
                }
            )
        tot = float(s["viol"].sum() / s["n"].sum())
        res["configs"][f"rh{cfg[0]}_rv{cfg[1]}"] = {
            "share_outside_all_levels": round(tot, 5),
            "by_level": per,
        }
        log(
            cfg,
            "share outside",
            round(tot, 4),
            "below 100 m",
            round(float(s["viol"][~shallow].sum() / s["n"][~shallow].sum()), 4),
        )
    json.dump(res, open(out_path, "w"), indent=1)
    np.savez_compressed(
        flags_path,
        **{
            f"freq_rh{c[0]}_rv{c[1]}": (freq[c] / len(pairs)).astype("f4") for c in freq
        },
    )
    log("wrote", out_path, flags_path)
else:
    raise SystemExit(f"unknown mode {mode!r}")
