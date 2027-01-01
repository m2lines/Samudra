# SPDX-FileCopyrightText: 2026 Samudra Authors
# SPDX-License-Identifier: Apache-2.0
"""Print the README's rollout tables from rollout_eval.py's score shards.

Usage: python summarize_rollouts.py <rollout dir> [<rollout dir> ...]

Reads each directory's scores-part-*.csv.gz (columns source, estimate, origin,
lead_hours, channel, mse_normalized, mse_physical) and prints, per source and
channel, the RMSE over origins (square root of the mean MSE) at days 1, 7, 14
and 30 in physical units. Baselines appear in every directory; each
(estimate, origin, lead, channel) is counted once. Needs only the standard
library, so it runs on the Beta login node.
"""

import collections
import csv
import gzip
import math
import sys
from pathlib import Path

CHANNELS = {
    ("obs", "thetao_0"): ("Observed SST", "°C", 1.0),
    ("obs", "zos"): ("Observed SSH", "cm", 100.0),
    ("llc", "thetao_0"): ("LLC surface temperature", "°C", 1.0),
    ("llc", "uo_0"): ("LLC surface eastward velocity", "m/s", 1.0),
}
LEAD_HOURS = (24, 168, 336, 720)


def main() -> None:
    totals: dict[tuple[str, str, str, int], list[float]] = collections.defaultdict(
        lambda: [0.0, 0]
    )
    seen: set[tuple[str, str, str, int, str]] = set()
    for directory in sys.argv[1:]:
        shards = sorted(Path(directory).glob("scores-part-*.csv.gz"))
        if not shards:
            raise FileNotFoundError(f"no score shards in {directory}")
        for shard in shards:
            with gzip.open(shard, "rt") as f:
                for row in csv.DictReader(f):
                    lead = int(float(row["lead_hours"]))
                    key = (
                        row["source"],
                        row["channel"],
                        row["estimate"],
                        lead,
                        row["origin"],
                    )
                    if (
                        (row["source"], row["channel"]) in CHANNELS
                        and lead in LEAD_HOURS
                        and key not in seen
                    ):
                        seen.add(key)
                        total = totals[
                            (row["source"], row["channel"], row["estimate"], lead)
                        ]
                        total[0] += float(row["mse_physical"])
                        total[1] += 1
    for (source, channel), (title, unit, scale) in CHANNELS.items():
        estimates = sorted({k[2] for k in totals if k[:2] == (source, channel)})
        print(f"\n{title} ({unit})\n")
        print(
            "| Estimate | "
            + " | ".join(f"Day {h // 24}" for h in LEAD_HOURS)
            + " | Origins |"
        )
        print("|---|" + "---:|" * (len(LEAD_HOURS) + 1))
        for estimate in estimates:
            cells, counts = [], set()
            for lead in LEAD_HOURS:
                mse, count = totals.get(
                    (source, channel, estimate, lead), (math.nan, 0)
                )
                cells.append(f"{scale * math.sqrt(mse / count):.3g}" if count else "–")
                counts.add(count)
            print(
                f"| {estimate} | "
                + " | ".join(cells)
                + f" | {'/'.join(map(str, sorted(counts)))} |"
            )


if __name__ == "__main__":
    main()
