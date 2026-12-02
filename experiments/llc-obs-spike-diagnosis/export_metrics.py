# SPDX-FileCopyrightText: 2026 Samudra Authors
# SPDX-License-Identifier: Apache-2.0
"""Turn the long runs' metrics.jsonl files into tidy Parquet tables for OSN.

Input: an export folder holding ``raw/<run>/metrics.jsonl.zst`` (plus each run's
config, manifest and lineage, published unchanged) and ``fair-baselines.json``
from ``fair_llc_baselines.py``. Output, next to them:

* ``metrics.parquet``: one row per logged value, ``(run, updates, metric, value)``.
  Training rows and validation rows share the table; metric names are the keys
  of metrics.jsonl (``train/...``, ``snapshot_val/...``, ``exposure/...``).
* ``runs.parquet``: one row per run, describing it.
* ``fair_baselines.parquet``: ``(method, lead, channel_group, value)`` from
  fair-baselines.json, with ``lead = 'all'`` for the mean over the 24, 48 and 72 h
  leads.

Non-numeric values would be dropped silently by a numeric table, so they fail.

Run with: uv run --with duckdb --with pyarrow --with zstandard python
experiments/llc-obs-spike-diagnosis/export_metrics.py <export folder>
"""

import argparse
import io
import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import zstandard

RUNS = [
    dict(
        run="mixed-beta0.95",
        data_mix="llc-obs",
        adam_beta2=0.95,
        description="LLC + observations, from scratch, β₂ = 0.95 (#1056)",
        slurm_job="Beta 241328",
        code_commit="629e59a34",
    ),
    dict(
        run="obsonly-beta0.95",
        data_mix="obs",
        adam_beta2=0.95,
        description="Observations only, from scratch, β₂ = 0.95 (#1056)",
        slurm_job="Beta 242005",
        code_commit="629e59a34",
    ),
    dict(
        run="mixed-beta0.999",
        data_mix="llc-obs",
        adam_beta2=0.999,
        description="LLC + observations, β₂ = 0.999 (#1037 long run, "
        "forked at update 2,000; see lineage.json)",
        slurm_job="EAI (Jesse Rusak)",
        code_commit="3416705c5",
    ),
    dict(
        run="obsonly-beta0.999",
        data_mix="obs",
        adam_beta2=0.999,
        description="Observations only, β₂ = 0.999 (#1037 long run, "
        "forked at update 2,000; see lineage.json)",
        slurm_job="EAI (Jesse Rusak)",
        code_commit="3416705c5",
    ),
]


def tidy(run: str, path: Path) -> pa.Table:
    runs, updates, metrics, values = [], [], [], []
    with path.open("rb") as raw:
        text = io.TextIOWrapper(zstandard.ZstdDecompressor().stream_reader(raw))
        for line in text:
            row = json.loads(line)
            update = row.pop("updates")
            for key, value in row.items():
                if isinstance(value, bool) or not isinstance(value, (int, float)):
                    raise TypeError(f"{run} update {update}: {key} is {value!r}")
                runs.append(run)
                updates.append(update)
                metrics.append(key)
                values.append(float(value))
    return pa.table(
        dict(
            run=pa.array(runs, pa.string()),
            updates=pa.array(updates, pa.int32()),
            metric=pa.array(metrics, pa.string()),
            value=pa.array(values, pa.float64()),
        )
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    folder = parser.parse_args().folder
    tables = [
        tidy(r["run"], folder / "raw" / r["run"] / "metrics.jsonl.zst") for r in RUNS
    ]
    metrics = pa.concat_tables(tables).sort_by(
        [("run", "ascending"), ("metric", "ascending"), ("updates", "ascending")]
    )
    pq.write_table(metrics, folder / "metrics.parquet", compression="zstd")
    pq.write_table(pa.Table.from_pylist(RUNS), folder / "runs.parquet")
    fair = json.loads((folder / "fair-baselines.json").read_text())
    rows = [
        dict(method=method, lead="all", channel_group=group, value=value)
        for method, groups in fair["baselines"].items()
        for group, value in groups.items()
    ] + [
        dict(
            method=method,
            lead=key.split("/", 1)[0],
            channel_group=key.split("/", 1)[1],
            value=value,
        )
        for method, groups in fair["baselines_by_lead"].items()
        for key, value in groups.items()
    ]
    pq.write_table(pa.Table.from_pylist(rows), folder / "fair_baselines.parquet")
    print(metrics.num_rows, "metric rows;", len(rows), "baseline rows")


if __name__ == "__main__":
    main()
