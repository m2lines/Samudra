# SPDX-FileCopyrightText: 2026 Samudra Authors
#
# SPDX-License-Identifier: Apache-2.0

"""Held-out scorecard for pure-JEPA checkpoints (deterministic free runs).

* ``long``: one free run over the holdout from two true frames.
  - SST mean-map MAE [C] over all holdout frames (1 degree, unweighted over wet
    cells, truth = raw OM4 ``thetao_0``) and per full year (73 frames);
  - within-year variance ratios model/truth per field group and region, on
    4x4-pooled means and at 1 degree;
  - heat (ZJ) and salt (psu 1e15 m3) content trends per depth band and latitude
    band, their placement error vs truth, and the total heat trend including the
    seasonal climatology;
  - stability: largest |thetao error| of any cell, cells ever over 5 K.
* ``short``: forecasts from ``short_lead_starts``; 4-degree pooled RMSE of SST
  [C], zos, upper uv and all 77 anomaly fields, and 1-degree SST RMSE [C], per lead.
* ``selection``: the training selection score of the checkpoint.
* ``response`` (optional): free run with hfds + w_m2 on every wet cell minus the
  control; decoded total heat response vs the heat put in through the surface.
"""

import datetime
import json
import logging
from collections.abc import Sequence
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from samudra.backend import init_eval_backend
from samudra.jepa.config import PureJEPAEvalConfig, ResponseEvalConfig
from samudra.jepa.data import (
    HFDS,
    LEVELS,
    N_FIELDS,
    PENTADS,
    SO,
    SST,
    STEP_SECONDS,
    THETAO,
    VARIABLES,
    Cache,
    open_om4,
)
from samudra.jepa.model import Forcing, PureJEPA, State, autocast, load_checkpoint
from samudra.jepa.train import free_selection
from samudra.utils.atomic import atomic_path

logger = logging.getLogger(__name__)

BOXES = dict(
    gulf_stream=((30, 45), (-80, -40)),
    kuroshio=((28, 42), (130, 170)),
    equator=((-5, 5), (-180, 180)),
)
LAT_BANDS = dict(
    south_90_30S=(-90, -30), tropics_30S_30N=(-30, 30), north_30_90N=(30, 90)
)
DEPTH_BANDS = dict(
    upper_0_650m=range(0, 10),
    mid_650_2000m=range(10, 14),
    deep_2000m_plus=range(14, 19),
)


def field_groups() -> dict[str, list[int]]:
    """Channel indices of the field groups the variance ratios are reported for."""
    g: dict[str, list[int]] = dict(
        uv_upper=[], uv_deep=[], t_upper=[], t_deep=[], s_all=[], zos=[], sst=[SST]
    )
    for i, n in enumerate(VARIABLES):
        v, _, k = n.partition("_")
        if n == "zos":
            g["zos"].append(i)
        elif v in ("uo", "vo"):
            g["uv_upper" if int(k) < 7 else "uv_deep"].append(i)
        elif v == "thetao":
            g["t_upper" if int(k) < 7 else "t_deep"].append(i)
        else:
            g["s_all"].append(i)
    return g


def trend(series: Sequence[float] | np.ndarray, times: Sequence[str]) -> float:
    """OLS slope per year of ``series`` at ISO dates ``times``."""
    d = [datetime.date.fromisoformat(t) for t in times]
    return float(
        np.polyfit(np.array([(u - d[0]).days for u in d]) / 365.25, series, 1)[0]
    )


def box(
    lat: torch.Tensor,
    lon: torch.Tensor,
    lat0: float,
    lat1: float,
    lon0: float,
    lon1: float,
) -> torch.Tensor:
    """(H, W) indicator of a lat/lon box (lon in -180..180)."""
    return (
        ((lat >= lat0) & (lat <= lat1))[:, None] & ((lon >= lon0) & (lon <= lon1))[None]
    ).float()


class Scorer:
    """Free runs of one model against the cache, and the metrics computed from them."""

    def __init__(self, cfg: PureJEPAEvalConfig, cache: Cache, device: torch.device):
        self.cfg, self.cache, self.dev = cfg, cache, device
        geo = cache.geometry
        T = self.tensor
        self.std = T(cache.std)
        self.mask = T(geo["mask"])
        self.w1 = self.mask * T(geo["area"])  # (77, H, W)
        self.w4 = F.avg_pool2d(self.w1[None], 4)[0] * 16
        clim = np.load(cache.root / "climatology.npy", mmap_mode="r")
        self.clim_sst = T(clim[SST].astype(np.float32))
        heat_coef = cache.heat_coefficients()
        self.heat_coef = T(heat_coef, torch.float64)
        self.salt_coef = T(cache.salt_coefficients(), torch.float64)
        # total heat content [ZJ] of the seasonal climatology at each pentad;
        # the climatology is in physical units, so undo the anomaly scaling
        per_kelvin = heat_coef / cache.std[THETAO, None, None]
        self.clim_heat = np.array(
            [
                float((clim[THETAO, p].astype(np.float64) * per_kelvin).sum())
                for p in range(PENTADS)
            ]
        )
        lat = T(geo["lat"])
        lon = (T(geo["lon"]) + 180) % 360 - 180
        H, W = lat.numel(), lon.numel()
        if H % 4 or W % 4:
            raise ValueError("The scorecard pools 4x4 cells: H and W must divide by 4")
        lat4, lon4 = lat.reshape(H // 4, 4).mean(1), lon.reshape(W // 4, 4).mean(1)
        self.box1 = {k: box(lat, lon, *la, *lo) for k, (la, lo) in BOXES.items()}
        self.box4 = {k: box(lat4, lon4, *la, *lo) for k, (la, lo) in BOXES.items()}
        self.band = {
            k: ((lat >= a) & (lat < b)).double()[:, None]
            for k, (a, b) in LAT_BANDS.items()
        }
        self.lat = geo["lat"]
        self.groups = field_groups()
        self.thetao0 = open_om4(cache.cfg)[VARIABLES[SST]]

    def tensor(self, x: Any, dtype: torch.dtype = torch.float32) -> torch.Tensor:
        """``x`` as a tensor on the scoring device."""
        return torch.tensor(np.asarray(x), device=self.dev, dtype=dtype)

    def truth(self, t: int) -> torch.Tensor:
        """(77, H, W) true anomaly fields of frame ``t``."""
        return self.tensor(self.cache.anchors[t].astype(np.float32))

    def forcing(self, t: int, extra_w_m2: float = 0.0) -> torch.Tensor:
        """(3, H, W) forcing of frame ``t``, with hfds raised by ``extra_w_m2`` on wet cells."""
        f = self.tensor(self.cache.forcing[t])
        if extra_w_m2:
            f = f.clone()
            f[HFDS] = f[HFDS] + extra_w_m2 / self.cache.hfds_std * (self.mask[0] > 0)
        return f

    def step(
        self,
        model: PureJEPA,
        state: State,
        ts: Sequence[int] | np.ndarray,
        extra_w_m2: float = 0.0,
    ) -> tuple[torch.Tensor, State]:
        """Advance a batch of free runs to target frames ``ts``."""

        def stacked(offset: int) -> torch.Tensor:
            return torch.stack([self.forcing(int(u) + offset, extra_w_m2) for u in ts])

        forcing: Forcing = (stacked(-2), stacked(-1), stacked(0))
        phase = self.tensor([self.cache.phase[int(u)] for u in ts])
        with autocast(self.dev):
            fields, state = model.step(state, forcing, phase)
        return fields.float(), state

    def init(self, model: PureJEPA, ts: Sequence[int] | np.ndarray) -> State:
        """Latent states for free runs whose first target frames are ``ts``."""
        return model.initialize(
            torch.stack([self.truth(int(t) - 2) for t in ts]),
            torch.stack([self.truth(int(t) - 1) for t in ts]),
        )

    def pool4(self, x: torch.Tensor) -> torch.Tensor:
        """Wet-area-weighted 4x4 means of (..., 77, H, W) fields."""
        return F.avg_pool2d(x * self.w1, 4) * 16 / self.w4.clamp_min(1e-12)

    def truth_sst(self, t: int) -> np.ndarray:
        """(H, W) raw OM4 surface temperature [C] of frame ``t``; land 0."""
        source = int(self.cache.geometry["source_indices"][t])
        x = self.thetao0.isel(time=source).values.astype(np.float64)
        return np.where(self.cache.geometry["mask"][SST] > 0, np.nan_to_num(x), 0)

    def content(self, a: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Per-level heat and salt content anomaly (19, H, W) of (77, H, W) anchors."""
        return a[THETAO].double() * self.heat_coef, a[SO].double() * self.salt_coef

    def ratios(
        self,
        P: torch.Tensor,
        Tr: torch.Tensor,
        w: torch.Tensor,
        boxes: dict[str, torch.Tensor],
    ) -> dict[str, float]:
        """Variance ratio model/truth over time of (T, 77, h, w) fields, per region and field group."""
        out = {}
        for r, m in dict(globe=torch.ones_like(w[0]), **boxes).items():
            for g, ch in self.groups.items():
                vp, vt = (
                    P[:, ch].var(0, unbiased=False),
                    Tr[:, ch].var(0, unbiased=False),
                )
                ww = (w * m)[ch]
                out[f"{r}/{g}"] = float(
                    (vp * ww).sum() / (vt * ww).sum().clamp_min(1e-12)
                )
        return out

    @torch.no_grad()
    def long_run(self, model: PureJEPA) -> dict[str, Any]:
        """One free run over the holdout: SST maps, variability, heat and salt trends, stability."""
        c = self.cache
        ids = np.flatnonzero(
            (c.times >= self.cfg.holdout_start) & (c.times <= self.cfg.holdout_end)
        )
        if not len(ids) or np.any(np.diff(ids) != 1):
            raise ValueError(
                "Holdout must be a non-empty contiguous range of cache frames"
            )
        wet = c.geometry["mask"][SST] > 0
        H, W = wet.shape
        state = self.init(model, ids[:1])
        sum_p, sum_t = np.zeros((H, W)), np.zeros((H, W))
        ysum_p, ysum_t = np.zeros((H, W)), np.zeros((H, W))
        yearly, years, P1, T1 = [], [], [], []
        heat_m, heat_t, salt_m, salt_t, total = [], [], [], [], []
        worst, where = 0.0, None
        hot = torch.zeros(LEVELS, H, W, dtype=torch.bool, device=self.dev)

        def split(x):
            return x.sum((-2, -1)), {
                b: (x * m).sum((-2, -1)) for b, m in self.band.items()
            }

        for t in ids.tolist():
            fields, state = self.step(model, state, [t])
            p, tr = fields[0], self.truth(t)
            ph = int(c.phase[t])
            sst = (
                ((self.clim_sst[ph] + p[SST] * self.std[SST]) * self.mask[SST])
                .double()
                .cpu()
                .numpy()
            )
            ts = self.truth_sst(t)
            sum_p += sst
            sum_t += ts
            ysum_p += sst
            ysum_t += ts
            err = (
                (p[THETAO] - tr[THETAO]).abs()
                * self.mask[THETAO]
                * self.std[THETAO, None, None]
            )
            hot |= err > 5
            if float(err.max()) > worst:
                k, iy, ix = np.unravel_index(int(err.argmax()), err.shape)
                worst = float(err.max())
                where = dict(
                    level=int(k),
                    lat=float(self.lat[iy]),
                    lon=float(c.geometry["lon"][ix]),
                    date=str(c.times[t]),
                )
            h, s = self.content(p)
            ht, st = self.content(tr)
            heat_m.append(split(h))
            salt_m.append(split(s))
            heat_t.append(split(ht))
            salt_t.append(split(st))
            total.append(float(h.sum()) + self.clim_heat[ph])
            P1.append(p)
            T1.append(tr)
            if len(P1) == PENTADS:
                P, Tr = torch.stack(P1), torch.stack(T1)
                years.append(
                    dict(
                        pooled4=self.ratios(
                            self.pool4(P), self.pool4(Tr), self.w4, self.box4
                        ),
                        native1=self.ratios(P, Tr, self.w1, self.box1),
                    )
                )
                yearly.append(
                    float(np.abs(ysum_p / PENTADS - ysum_t / PENTADS)[wet].mean())
                )
                ysum_p[:], ysum_t[:], P1, T1 = 0, 0, [], []
        n = len(ids)
        tl = list(c.times[ids])

        def placement(series):
            lev = torch.stack([x[0] for x in series]).cpu().numpy()
            out = dict(
                level_trend=[trend(lev[:, k], tl) for k in range(LEVELS)],
                total=trend(lev.sum(1), tl),
            )
            for d, ks in DEPTH_BANDS.items():
                out[d] = trend(lev[:, list(ks)].sum(1), tl)
                for b in LAT_BANDS:
                    bl = torch.stack([x[1][b] for x in series]).cpu().numpy()
                    out[f"{b}/{d}"] = trend(bl[:, list(ks)].sum(1), tl)
            return out

        heat, heat_truth, salt, salt_truth = (
            placement(heat_m),
            placement(heat_t),
            placement(salt_m),
            placement(salt_t),
        )

        def perr(m, t):
            return float(sum(abs(m[d] - t[d]) for d in DEPTH_BANDS))

        return dict(
            sst_mean_map_mae=float(np.abs(sum_p / n - sum_t / n)[wet].mean()),
            yearly_sst_map_mae=yearly,
            variability_years=years,
            heat_trend_ZJ_yr=trend(total, tl),
            heat=heat,
            heat_truth=heat_truth,
            heat_placement_error=perr(heat, heat_truth),
            salt=salt,
            salt_truth=salt_truth,
            salt_placement_error=perr(salt, salt_truth),
            worst_cell_theta_error_K=worst,
            worst_cell=where,
            cells_ever_over_5K=int(hot.any(0).sum()),
        )

    @torch.no_grad()
    def short(self, model: PureJEPA) -> dict[str, dict[str, float]]:
        """Mean forecast errors at ``short_lead_days`` over ``short_lead_starts``."""
        c = self.cache
        starts = np.array([c.index(d) + 2 for d in self.cfg.short_lead_starts])
        leads = self.cfg.short_lead_days
        rows: dict[int, list[dict]] = {L: [] for L in leads}
        zos, g = VARIABLES.index("zos"), self.groups
        for chunk in np.array_split(starts, max(1, len(starts) // 7)):
            state = self.init(model, chunk)
            for j in range(max(leads) // 5):
                ts = chunk + j
                fields, state = self.step(model, state, ts)
                if 5 * (j + 1) not in leads:
                    continue
                tr = torch.stack([self.truth(int(u)) for u in ts])
                p4, t4 = self.pool4(fields), self.pool4(tr)
                for i in range(len(ts)):
                    sq = (p4[i] - t4[i]).square()

                    def rm(ch):
                        return float(
                            ((sq[ch] * self.w4[ch]).sum() / self.w4[ch].sum()).sqrt()
                        )

                    e1 = (
                        (fields[i, SST] - tr[i, SST]) * self.std[SST]
                    ).square() * self.w1[SST]
                    rows[5 * (j + 1)].append(
                        dict(
                            sst4_C=rm([SST]) * float(self.std[SST]),
                            zos4=rm([zos]),
                            uv_upper4=rm(g["uv_upper"]),
                            all4=rm(list(range(N_FIELDS))),
                            sst1_C=float((e1.sum() / self.w1[SST].sum()).sqrt()),
                        )
                    )
        return {
            f"{L}d": {k: float(np.mean([r[k] for r in rows[L]])) for k in rows[L][0]}
            for L in leads
        }

    @torch.no_grad()
    def response(self, model: PureJEPA, rc: ResponseEvalConfig) -> dict[str, Any]:
        """Decoded heat gained by a free run with extra surface heat flux, against the heat put in."""
        c = self.cache
        ids = np.arange(c.index(rc.start), c.index(rc.end) + 1)
        per_step = (
            float(model.surface_area.double().sum()) * rc.w_m2 * STEP_SECONDS * 1e-21
        )
        heat = {}
        for name, extra in (("control", 0.0), ("perturbed", rc.w_m2)):
            state = self.init(model, ids[:1])
            series = []
            for t in ids.tolist():
                fields, state = self.step(model, state, [t], extra)
                series.append(float(self.content(fields[0])[0].sum()))
            heat[name] = np.array(series)
        response = heat["perturbed"] - heat["control"]
        expected = per_step * np.arange(1, len(ids) + 1)
        yearly = [
            float(response[k - 1] / expected[k - 1])
            for k in range(PENTADS, len(ids) + 1, PENTADS)
        ]
        return dict(
            w_m2=rc.w_m2,
            start=rc.start,
            end=rc.end,
            response_ZJ=float(response[-1]),
            expected_ZJ=float(expected[-1]),
            gain=float(response[-1] / expected[-1]),
            yearly_gain=yearly,
        )


def evaluate(cfg: PureJEPAEvalConfig) -> dict[str, Any]:
    """Score every checkpoint of ``cfg`` and merge the results into ``cfg.output``."""
    if not cfg.checkpoints:
        raise ValueError("No checkpoints to score; pass --checkpoints")
    device = init_eval_backend(cfg.backend)
    cache = Cache(cfg.data)
    scorer = Scorer(cfg, cache, device)
    path = cfg.output
    results = json.loads(path.read_text()) if path.exists() else {}
    for name, ck in cfg.checkpoints.items():
        model, meta = load_checkpoint(ck, cache, device)
        lead_steps = meta["config"].get("selection_lead_steps", [8, 18, 36, 72])
        x = dict(
            checkpoint=str(ck),
            epoch=meta["epoch"],
            **scorer.long_run(model),
            short=scorer.short(model),
        )
        x["selection"] = free_selection(
            model, cache, cache.selection_indices, lead_steps, device
        )
        if cfg.response:
            x["response"] = scorer.response(model, cfg.response)
        results[name] = x
        logger.info(
            "%s epoch %s: SST map %.3f, 1-yr SST %s, heat trend %.2f ZJ/yr, placement %.2f, salt %.3f, cells>5K %d",
            name,
            x["epoch"],
            x["sst_mean_map_mae"],
            {k: round(v["sst4_C"], 3) for k, v in x["short"].items()},
            x["heat_trend_ZJ_yr"],
            x["heat_placement_error"],
            x["salt_placement_error"],
            x["cells_ever_over_5K"],
        )
        with atomic_path(path) as temporary:
            temporary.write_text(json.dumps(results, indent=1))
    return results
