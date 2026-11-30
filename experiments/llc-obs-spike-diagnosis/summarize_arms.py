# SPDX-FileCopyrightText: 2026 Samudra Authors
# SPDX-License-Identifier: Apache-2.0
"""Summarize replay arms against the pre-registered fix criterion.

An intervention *fixes* a window if no OBS update's forecast loss exceeds 10x
its trailing 50-OBS-update median, and the validation score at the window's end
is no worse than the control's last score before the spike. Prints one JSON line
per arm directory given.
"""

import argparse
import json
import statistics
from pathlib import Path

SCORE = "snapshot_val/obs/normalized_rmse/channel_mean"


def summarize(path: Path) -> dict:
    rows = [
        json.loads(line) for line in (path / "metrics.jsonl").read_text().splitlines()
    ]
    train = [r for r in rows if "train/gradient_norm" in r]
    scores = [(r["updates"], r[SCORE]) for r in rows if SCORE in r]
    forecast = [
        (r["updates"], r["train/obs/forecast"])
        for r in train
        if "train/obs/forecast" in r
    ]
    violations = [
        update
        for i, (update, value) in enumerate(forecast)
        if i >= 50
        and value > 10 * statistics.median(v for _, v in forecast[i - 50 : i])
    ]
    worst = max(train, key=lambda r: r["train/gradient_norm"])
    return dict(
        arm=f"{path.parent.name}/{path.name}",
        last_update=train[-1]["updates"],
        max_gradient_norm=round(worst["train/gradient_norm"], 3),
        at=worst["updates"],
        updates_over_1=sum(r["train/gradient_norm"] > 1 for r in train),
        forecast_violations=len(violations),
        first_violation=violations[0] if violations else None,
        skipped=sum(r.get("train/skipped", 0) for r in train),
        scores=[(u, round(s, 4)) for u, s in scores],
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arms", type=Path, nargs="+")
    for arm in parser.parse_args().arms:
        print(json.dumps(summarize(arm)))


if __name__ == "__main__":
    main()
