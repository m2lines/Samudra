# SPDX-FileCopyrightText: 2026 Samudra Authors
# SPDX-License-Identifier: Apache-2.0
"""Score LLC validation against baselines that see no more than the model does.

The in-training LLC baseline is persistence of the true 205-field initial state,
but the model only sees surface history (SST and SSH) and must infer everything
below. Persistence is therefore fair only for surface channels. For subsurface
channels this adds two baselines that never see the initial subsurface state:

* annual mean: the per-cell mean of the LLC training year (every 49 h);
* same season last year: the per-cell mean of the training data within 15 days
  of the origin's calendar date one year earlier (every 25 h). The training year
  ends where validation starts, so this is the closest thing to a climatology a
  14-month record allows.

The validation cohort, masks, weights and per-channel MSE follow
``SnapshotSources.validate`` exactly; recomputed persistence must match the
logged values. Model errors are read from each run's ``metrics.jsonl``, so no
checkpoint is re-evaluated. Scores are the channel mean over the 24, 48 and
72 h leads of normalized RMSE, as in the logged ``channel_mean``.
"""

import argparse
import json
from functools import cache
from pathlib import Path

import numpy as np
import torch
import yaml

from samudra.observations.config import ObservationTrainConfig
from samudra.observations.model_data import normalize_physical_fields
from samudra.observations.snapshot import LLC_STATE_NAMES
from samudra.observations.snapshot_data import SnapshotSources
from samudra.utils.data import CanonicalReadRequest

LEADS = (4, 8, 12)
SURFACE = tuple(n for n in LLC_STATE_NAMES if n.endswith("_0") or n == "zos")
GROUPS = {
    "surface": SURFACE,
    "subsurface": tuple(n for n in LLC_STATE_NAMES if n not in SURFACE),
    **{
        f"subsurface/{v}": tuple(
            n for n in LLC_STATE_NAMES if n.startswith(f"{v}_") and n not in SURFACE
        )
        for v in ("thetao", "so", "uo", "vo")
    },
}


def score(mse: dict[tuple[int, str], float], names: tuple[str, ...]) -> float:
    return float(np.mean([mse[lead, n] ** 0.5 for lead in LEADS for n in names]))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--runs", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    cfg = ObservationTrainConfig.model_validate(yaml.safe_load(args.config.read_text()))
    sources = SnapshotSources(cfg, torch.device("cpu"))
    grid = sources.obs.grid
    wet = grid["wet_area"] > 0

    @cache
    def state(index: int) -> np.ndarray:
        values = sources.reader.read(
            CanonicalReadRequest(np.array([index]), LLC_STATE_NAMES)
        )
        return normalize_physical_fields(values, wet, grid["mean"], grid["std"])[0]

    def mean_state(start: np.datetime64, end: np.datetime64, hours: int) -> np.ndarray:
        wanted = np.arange(start, end, np.timedelta64(hours, "h"))
        indices = sources.llc_times.get_indexer(wanted)
        indices = indices[indices >= 0]
        if len(indices) < 10:
            raise ValueError(f"Too few LLC states in [{start}, {end})")
        total = np.zeros(state(int(indices[0])).shape, np.float64)
        for i in indices:
            total += state(int(i))
        print(f"mean of {len(indices)} states in [{start}, {end})", flush=True)
        return (total / len(indices)).astype(np.float32)

    train_start, train_end = map(np.datetime64, sources.proof["splits"]["llc"]["train"])
    annual = torch.as_tensor(mean_state(train_start, train_end, 49))
    candidates = sources.origins["llc", "validation"]
    chosen = candidates[
        np.unique(
            np.linspace(0, len(candidates) - 1, cfg.validation_examples, dtype=int)
        )
    ]
    area = sources.obs.area
    mask = sources.obs.mask
    errors: dict[str, dict[tuple[int, str], list[float]]] = {}
    windows = []
    for origin in chosen:
        t = sources.times[int(origin)]
        center = t - np.timedelta64(
            366, "D"
        )  # Same calendar date; 2012 is a leap year.
        start = max(center - np.timedelta64(15, "D"), train_start)
        end = min(center + np.timedelta64(15, "D"), train_end)
        windows.append([str(t), str(start), str(end)])
        seasonal = torch.as_tensor(mean_state(start, end, 25))
        sample = sources.load("llc", int(origin))
        target = sample["target_fields"][0]
        for lead in LEADS:
            weights = area * mask
            denominator = weights.sum((-2, -1))
            for method, estimate in (
                ("persistence", sample["initial_fields"][0, -1]),
                ("annual_mean", annual),
                ("same_season_last_year", seasonal),
            ):
                error = (
                    torch.where(mask, estimate - target[lead - 1], 0).float().square()
                )
                mse = (error * weights).sum((-2, -1)) / denominator
                for j, name in enumerate(LLC_STATE_NAMES):
                    errors.setdefault(method, {}).setdefault((lead, name), []).append(
                        float(mse[j])
                    )
    baselines = {
        method: {key: float(np.mean(v)) for key, v in values.items()}
        for method, values in errors.items()
    }

    runs = {}
    for run in args.runs:
        rows = [
            json.loads(line)
            for line in (run / "metrics.jsonl").read_text().splitlines()
        ]
        key = "snapshot_val/llc/{method}/{hours}h/{name}/mse_normalized"
        logged = [
            r for r in rows if key.format(method="model", hours=24, name="zos") in r
        ]
        if not logged:
            raise ValueError(f"No per-channel LLC validation in {run}")
        for lead in LEADS:  # The recomputed cohort must be the logged cohort.
            for name in LLC_STATE_NAMES:
                ours = baselines["persistence"][lead, name]
                theirs = logged[-1][
                    key.format(method="persistence", hours=lead * 6, name=name)
                ]
                if abs(ours - theirs) > 1e-3 * max(abs(theirs), 1e-6):
                    raise ValueError(
                        f"Persistence differs for {run} {lead} {name}: {ours} vs {theirs}"
                    )
        runs[run.name] = [
            dict(
                update=r["updates"],
                **{
                    group: score(
                        {
                            (lead, n): r[
                                key.format(method="model", hours=lead * 6, name=n)
                            ]
                            for lead in LEADS
                            for n in names
                        },
                        names,
                    )
                    for group, names in GROUPS.items()
                },
            )
            for r in logged
        ]
    out = dict(
        windows=windows,
        baselines={
            method: {group: score(mse, names) for group, names in GROUPS.items()}
            for method, mse in baselines.items()
        },
        baselines_by_lead={
            method: {
                f"{lead * 6}h/{group}": float(
                    np.mean([mse[lead, n] ** 0.5 for n in names])
                )
                for lead in LEADS
                for group, names in GROUPS.items()
            }
            for method, mse in baselines.items()
        },
        runs=runs,
    )
    args.output.write_text(json.dumps(out, indent=1))
    print(json.dumps(out["baselines"], indent=1))
    for name, series in runs.items():
        print(name, "first", series[0], "last", series[-1])


if __name__ == "__main__":
    main()
