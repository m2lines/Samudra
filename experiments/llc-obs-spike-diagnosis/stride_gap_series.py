# SPDX-FileCopyrightText: 2026 Samudra Authors
# SPDX-License-Identifier: Apache-2.0
"""Extract the series behind the stride-4 supervision figure.

The OBS loss compares the model with observations only at every fourth six-hour
step (midnight). This writes, for one OBS case of #1037's 30-day exports, the
six-hourly SSH and SST forecasts of the OBS-only and mixed models at one ocean
cell next to the daily observations, plus two wet-area means per forecast day:
the RMSE against observations at midnight (what the loss sees) and the
within-day range (max minus min of the four states, which it cannot see).
"""

import argparse
import json
from pathlib import Path

import numpy as np

from samudra.observations.snapshot import LLC_STATE_NAMES

VARIABLES = {"sst": "thetao_0", "ssh": "zos"}


def load(case_dir: Path) -> tuple[dict, np.ndarray, np.ndarray, dict]:
    receipt = json.loads((case_dir / "COMPLETE.json").read_text())
    base = case_dir.parent
    case = receipt["case"]
    prediction = np.load(base / case["prediction"]["surface"])
    observed = np.load(base / case["observed_surface"])
    grid = dict(np.load(case_dir / "grid.npz"))
    return case, prediction, observed, grid


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--case", default="obs-20131109T0000")
    parser.add_argument("--update", default="update-10000")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    models = {}
    for model in ("obs-only", "mixed"):
        models[model] = load(args.bundle / model / args.update / args.case)
    case, _, observed, grid = models["obs-only"]
    print("grid keys", sorted(grid), "observed", observed.shape)
    finite = np.isfinite(observed).reshape(len(observed), -1).any(1)
    times = case["times"]
    midnight = [t.endswith("00:00:00") for t in times]
    print("observed steps", int(finite.sum()), "midnight steps", sum(midnight))
    lat = np.asarray(grid["lat"]).reshape(-1)
    lon = np.asarray(grid["lon"]).reshape(-1) if "lon" in grid else np.arange(360) + 0.5
    out = dict(case=case["id"], update=args.update, times=times, midnight=midnight)
    ssh = LLC_STATE_NAMES.index("zos")
    wet = grid["wet_area"][ssh] > 0
    # One cell: the 90th percentile of the OBS-only model's late within-day SSH range.
    late = models["obs-only"][1][80:, 1].reshape(10, 4, *wet.shape)
    spread = (late.max(1) - late.min(1)).mean(0)
    spread[~wet] = np.nan
    target = np.nanpercentile(spread, 90)
    y, x = np.unravel_index(np.nanargmin(np.abs(spread - target)), spread.shape)
    out["cell"] = dict(lat=float(lat[y]), lon=float(lon[x]), y=int(y), x=int(x))
    for j, (short, name) in enumerate(VARIABLES.items()):
        area = grid["wet_area"][LLC_STATE_NAMES.index(name)]
        w = area * (area > 0)
        obs_cell = observed[:, j, y, x]
        out[f"observed_{short}"] = [None if not np.isfinite(v) else float(v) for v in obs_cell]
        for model, (_, prediction, _, _) in models.items():
            series = prediction[:, j]
            out[f"{model}_{short}"] = [float(v) for v in series[:, y, x]]
            days = series.reshape(-1, 4, *series.shape[1:])
            ranges = days.max(1) - days.min(1)
            out[f"{model}_{short}_day_range"] = [
                float(np.nansum(r * w) / w.sum()) for r in ranges
            ]
            rmse = []
            for k in range(3, len(series), 4):
                error = (series[k] - observed[k, j]) ** 2
                ok = np.isfinite(error) & (w > 0)
                rmse.append(float(np.sqrt((error * w)[ok].sum() / w[ok].sum())))
            out[f"{model}_{short}_midnight_rmse"] = rmse
    args.output.write_text(json.dumps(out))
    print("cell", out["cell"])


if __name__ == "__main__":
    main()
