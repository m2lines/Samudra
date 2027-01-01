# SPDX-FileCopyrightText: 2026 Samudra Authors
# SPDX-License-Identifier: Apache-2.0
"""Print the multi-step README's attribution table from rollout_daily.parquet files.

Usage: uv run --with duckdb python summarize_attribution.py <rollout_daily.parquet> [...]

Observation origins only (real-ocean surface inputs; the interior is the model's
own inference, so these measure behaviour, not accuracy). Each value is the
median over origins of the mean over a variable's channels:

* growth: RMS(perturbed - clean) / RMS(initial noise), noise of 1 q per channel;
* roughness ratio: day-30 roughness over day-1 roughness;
* interior structure: RMS of the normalized prediction over levels 10 and deeper
  on day 1 (0 means the model predicts the mean everywhere);
* largest |u|: the largest normalized eastward velocity at any level on day 30.
"""

import sys

import duckdb  # type: ignore[import-not-found]  # run with `uv run --with duckdb`


def main() -> None:
    files = ", ".join(f"'{path}'" for path in sys.argv[1:])
    c = duckdb.connect()
    c.execute(
        f"""CREATE VIEW a AS SELECT *, regexp_extract(channel, '^([a-z]+)', 1) var,
        coalesce(try_cast(regexp_extract(channel, '_(\\d+)$', 1) AS INT), 0) lev
        FROM read_parquet([{files}], union_by_name=true) WHERE source = 'obs'"""
    )
    rows = c.execute(
        """
        WITH per AS (
          SELECT estimate, origin, day,
            avg(noise_growth) FILTER (WHERE var IN ('thetao', 'so')) ts_growth,
            avg(noise_growth) FILTER (WHERE var IN ('uo', 'vo')) uv_growth,
            avg(roughness) FILTER (WHERE var IN ('thetao', 'so')) ts_rough,
            avg(roughness) FILTER (WHERE var IN ('uo', 'vo')) uv_rough,
            avg(roughness) FILTER (WHERE var = 'zos') ssh_rough,
            avg(rms) FILTER (WHERE var = 'thetao' AND lev >= 10) interior_t,
            max(max_abs) FILTER (WHERE var = 'uo') largest_u
          FROM a WHERE day IN (1, 30) GROUP BY ALL),
        med AS (
          SELECT estimate, day, median(ts_growth) tg, median(uv_growth) ug,
            median(ts_rough) tr, median(uv_rough) ur, median(ssh_rough) sr,
            median(interior_t) it, median(largest_u) lu
          FROM per GROUP BY ALL)
        SELECT estimate,
          max(tg) FILTER (WHERE day = 1), max(tg) FILTER (WHERE day = 30),
          max(ug) FILTER (WHERE day = 30),
          max(tr) FILTER (WHERE day = 30) / max(tr) FILTER (WHERE day = 1),
          max(ur) FILTER (WHERE day = 30) / max(ur) FILTER (WHERE day = 1),
          max(sr) FILTER (WHERE day = 30) / max(sr) FILTER (WHERE day = 1),
          max(it) FILTER (WHERE day = 1), max(lu) FILTER (WHERE day = 30)
        FROM med GROUP BY estimate ORDER BY estimate"""
    ).fetchall()
    print(
        "| Checkpoint | T/S growth, day 1 | T/S growth, day 30 | u/v growth, day 30 "
        "| T/S roughness ×, day 30 | u/v roughness ×, day 30 | SSH roughness ×, day 30 "
        "| Interior T structure | Largest \\|u\\| (σ), day 30 |"
    )
    print("|---|" + "---:|" * 8)
    for estimate, *values in rows:
        print(f"| {estimate} | " + " | ".join(f"{v:.3g}" for v in values) + " |")


if __name__ == "__main__":
    main()
