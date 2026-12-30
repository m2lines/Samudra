# SPDX-FileCopyrightText: 2026 Samudra Authors
#
# SPDX-License-Identifier: Apache-2.0

"""Print #1157's acceptance-test pass/fail table from a job's runs.

beta.sbatch calls it at the end of a job; it can also run on its own:

    python summarize.py --manifest .../manifest.tsv --runs $SCR/runs [--json out.json]

It reads the job's manifest (one row per run: name, code, expected outcome,
exit code, start and end times), each run's ``steplog.jsonl`` (steplog.py) and
each run's log beside the manifest. Runs are grouped into arms by name,
``accept-batch[-preflight]-<arm>[-r<n>]-<tag>``, with arms ``base``,
``default``, ``tagged``, ``resume`` and ``badval``. The criteria are the ones
README.md states.
"""

import argparse
import csv
import datetime
import itertools
import json
import re
import statistics
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

WARMUP = 20  # batches skipped at the start of each epoch
N_LOSSES = 50  # leading batch losses compared across arms
TIMING_FLOOR = 0.01  # a step-time difference under 1% passes
LOSS_FACTOR = 2.0  # cross-code loss differences may be this times same-code ones
# The independent oracle for a batch's counts: batch 4 on each of 4 ranks,
# 1-step rollouts, 180 x 360 output cells, 77 prognostic channels.
WORLD_SIZE, LOCAL_BATCH, STEPS, LAT, LON, CHANNELS = 4, 4, 1, 180, 360, 77
EXPECTED_COUNTS = {
    "progress/batch_sample_windows": LOCAL_BATCH * WORLD_SIZE,
    "progress/batch_model_examples": LOCAL_BATCH * WORLD_SIZE * STEPS,
    "progress/batch_output_grid_cells": LOCAL_BATCH * WORLD_SIZE * STEPS * LAT * LON,
    "progress/batch_target_values": LOCAL_BATCH
    * WORLD_SIZE
    * STEPS
    * LAT
    * LON
    * CHANNELS,
}
# Each per-batch count and the running total it adds to.
SEEN = {
    "progress/batch_sample_windows": "progress/sample_windows_seen",
    "progress/batch_model_examples": "progress/model_examples_seen",
    "progress/batch_output_grid_cells": "progress/output_grid_cells_seen",
    "progress/batch_target_values": "progress/target_values_seen",
}
GRID_KEYS = [
    f"progress/{side}_grid_{axis}"
    for side in ("input", "output")
    for axis in ("lat", "lon")
]
EXIT_BOUND_S = 60.0  # Q4: from the logged error to the job's exit
FAIL_WALL_BOUND_S = 300.0  # Q4: the whole failing run, start to exit


def arm_of(name: str) -> tuple[str, str]:
    m = re.fullmatch(r"accept-batch(?:-preflight)?-(\w+?)(?:-(r\d+))?-\w+", name)
    if m is None:
        raise ValueError(f"Unrecognized run name {name!r}")
    return m.group(1), m.group(2) or "r1"


def read_steplog(path: Path) -> tuple[list[dict], list[dict]]:
    """The batch records, each tagged with its 1-based epoch and its position
    in the epoch, and the epoch records.
    """
    batches, epochs = [], []
    epoch, position = 1, 0
    for line in path.read_text().splitlines():
        record = json.loads(line)
        if record["kind"] == "batch":
            record["epoch"], record["position"] = epoch, position
            position += 1
            batches.append(record)
        else:
            epochs.append(record)
            epoch, position = epoch + 1, 0
    return batches, epochs


def rel(a: float, b: float) -> float:
    return abs(a - b) / max(abs(b), 1e-30)


def load_runs(manifest: Path, runs: Path) -> list[dict[str, Any]]:
    out = []
    with manifest.open() as f:
        for row in csv.DictReader(f, delimiter="\t"):
            arm, rep = arm_of(row["name"])
            run: dict[str, Any] = {
                **row,
                "arm": arm,
                "rep": rep,
                "rc": int(row["rc"]),
                "wall_s": float(row["end"]) - float(row["start"]),
                "dir": runs / row["name"],
                "log": manifest.parent / f"{row['name']}.log",
            }
            steplog = run["dir"] / "steplog.jsonl"
            run["batches"], run["epochs"] = (
                read_steplog(steplog) if steplog.exists() else ([], [])
            )
            times = [
                float(b["train/batch/iter_time"])
                for b in run["batches"]
                if b["position"] >= WARMUP
                and b.get("train/batch/iter_time") is not None
            ]
            run["median_ms"] = 1e3 * statistics.median(times) if times else None
            run["n_timed"] = len(times)
            out.append(run)
    return out


def by_arm(runs: list[dict], arm: str) -> list[dict]:
    return [r for r in runs if r["arm"] == arm and r["rc"] == 0]


def medians(runs: list[dict]) -> list[float]:
    return [r["median_ms"] for r in runs if r["median_ms"] is not None]


def spread(values: list[float]) -> float:
    return max(values) - min(values) if values else 0.0


def step_time(runs: list[dict], arm: str, reference: str, question: str) -> dict:
    """``arm``'s step time against ``reference``'s, one-sided."""
    t, r = medians(by_arm(runs, arm)), medians(by_arm(runs, reference))
    result: dict[str, Any] = {"question": question}
    if len(t) < 2 or len(r) < 2:
        result["pass"] = False
        return result
    delta = statistics.mean(t) - statistics.mean(r)
    noise = max(spread(t), spread(r))
    allowed = max(noise, TIMING_FLOOR * statistics.mean(r))
    result.update(
        {
            f"{reference}_ms": [round(x, 2) for x in r],
            f"{arm}_ms": [round(x, 2) for x in t],
            "delta_ms": round(delta, 3),
            "delta_pct": round(100 * delta / statistics.mean(r), 3),
            "allowed_slowdown_ms": round(allowed, 3),
            "pass": delta <= allowed,
        }
    )
    return result


def losses(run: dict) -> list[float]:
    return [b["train/batch/loss"] for b in run["batches"][:N_LOSSES]]


def max_rel(a: list[float], b: list[float]) -> float:
    n = min(len(a), len(b))
    return max(rel(x, y) for x, y in zip(a[:n], b[:n], strict=True)) if n else 0.0


def loss_parity(runs: list[dict], arm: str, reference: str, question: str) -> dict:
    """Batch 0 bit-identical, and ``arm`` vs ``reference`` over the first
    N_LOSSES batches within LOSS_FACTOR of the largest same-code difference.
    """
    timing_arms = ("base", "default", "tagged")
    same = [
        max_rel(losses(a), losses(b))
        for name in timing_arms
        for a, b in itertools.combinations(by_arm(runs, name), 2)
    ]
    cross = [
        max_rel(losses(a), losses(b))
        for a in by_arm(runs, arm)
        for b in by_arm(runs, reference)
    ]
    first = {
        losses(r)[0] for name in timing_arms for r in by_arm(runs, name) if losses(r)
    }
    result: dict[str, Any] = {"question": question}
    if not same or not cross:
        result["pass"] = False
        return result
    tolerance = LOSS_FACTOR * max(same)
    result.update(
        batch0_values=sorted(first),
        batch0_identical=len(first) == 1,
        same_code_max_rel=f"{max(same):.2e}",
        cross_max_rel=f"{max(cross):.2e}",
        tolerance=f"{tolerance:.2e}",
        **{"pass": len(first) == 1 and max(cross) <= tolerance},
    )
    return result


def q3(runs: list[dict]) -> dict[str, Any]:
    result: dict[str, Any] = {
        "question": "Q3 user-defined batch: counts, load stats, resume"
    }
    failures: list[str] = []
    tagged = by_arm(runs, "tagged")
    for run in tagged:
        name = run["name"]
        total: defaultdict[str, int] = defaultdict(int)
        if not run["batches"]:
            failures.append(f"{name}: no batches logged")
        for b in run["batches"]:
            for key, want in EXPECTED_COUNTS.items():
                if b.get(key) != want:
                    failures.append(f"{name} batch {b['index']}: {key} = {b.get(key)}")
                total[key] += b.get(key, 0)
                if b.get(SEEN[key]) != total[key]:
                    failures.append(
                        f"{name} batch {b['index']}: {SEEN[key]} = {b.get(SEEN[key])}, "
                        f"sum of counts {total[key]}"
                    )
            if present := [k for k in GRID_KEYS if k in b]:
                failures.append(f"{name} batch {b['index']}: logs {present}")
            has_load = "train/batch/data_load_time" in b
            if has_load != (b["position"] % 2 == 0):
                failures.append(
                    f"{name} batch {b['index']} (position {b['position']}): "
                    f"data_load_time {'logged' if has_load else 'missing'}"
                )
    # The default path logs what the merge-base logs: every progress/* count,
    # grid sizes and running total, on every batch (timings aside).
    compared = 0
    for base, default in zip(
        by_arm(runs, "base"), by_arm(runs, "default"), strict=False
    ):
        for b, d in zip(base["batches"], default["batches"], strict=True):
            pick = {
                k: v
                for k, v in b.items()
                if k.startswith("progress/") and k != "progress/gpu_seconds"
            }
            got = {
                k: v
                for k, v in d.items()
                if k.startswith("progress/") and k != "progress/gpu_seconds"
            }
            if pick != got:
                failures.append(
                    f"{default['name']} batch {d['index']}: progress differs"
                )
                break
            if "train/batch/data_load_time" not in d:
                failures.append(
                    f"{default['name']} batch {d['index']}: no data_load_time"
                )
                break
            compared += 1
    result["default_batches_matching_base_progress"] = compared
    # Resume: from tagged r1's epoch-1 checkpoint, the run picks up at epoch 2.
    resume = by_arm(runs, "resume")
    source = next((r for r in tagged if r["rep"] == "r1"), None)
    if resume and source and resume[0]["batches"]:
        epoch1 = sum(1 for b in source["batches"] if b["epoch"] == 1)
        original, resumed = source["batches"][epoch1], resume[0]["batches"][0]
        checks: dict[str, Any] = {
            "first loss vs original's epoch-2 first loss (rel)": rel(
                resumed["train/batch/loss"], original["train/batch/loss"]
            ),
            "optimizer_steps": (resumed.get("progress/optimizer_steps"), epoch1 + 1),
            "sample_windows_seen": (
                resumed.get("progress/sample_windows_seen"),
                original.get("progress/sample_windows_seen"),
            ),
            "lr": (resumed.get("train/batch/lr"), original.get("train/batch/lr")),
            "batches": (len(resume[0]["batches"]), len(source["batches"]) - epoch1),
            "epochs logged": [e["epoch"] for e in resume[0]["epochs"]],
        }
        result["resume"] = checks
        if checks["first loss vs original's epoch-2 first loss (rel)"] > 1e-6:
            failures.append(f"resume: first loss differs {checks}")
        for key in ("optimizer_steps", "sample_windows_seen", "lr", "batches"):
            if checks[key][0] != checks[key][1]:
                failures.append(f"resume: {key} {checks[key]}")
        if checks["epochs logged"] != [2.0]:
            failures.append(f"resume: epochs {checks['epochs logged']}")
    else:
        failures.append("resume: missing run or source")
    if not tagged:
        failures.append("no tagged runs")
    result["failures"] = failures[:20]
    result["n_failures"] = len(failures)
    result["pass"] = not failures
    return result


def q4(runs: list[dict]) -> dict[str, Any]:
    result: dict[str, Any] = {"question": "Q4 Validation with other data stops the fit"}
    bad = [r for r in runs if r["arm"] == "badval"]
    if not bad:
        result["pass"] = False
        return result
    run = bad[0]
    log = run["log"].read_text(errors="replace") if run["log"].exists() else ""
    ranks = sorted(
        {
            int(m.group(1))
            for m in re.finditer(
                r"\[rank(\d)\]: ValueError: Validation scores the trainer", log
            )
        }
    )
    failed = re.search(
        r"^(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d,\d{3}) - ERROR - \S+ - Training failed",
        log,
        re.MULTILINE,
    )
    seconds = None
    if failed:
        when = datetime.datetime.strptime(failed.group(1), "%Y-%m-%d %H:%M:%S,%f")
        seconds = float(run["end"]) - when.replace(tzinfo=datetime.UTC).timestamp()
    # torchrun's summary: a rank that raised exits 1; one it terminated, -15.
    exit_codes = re.findall(r"exitcode\s*:\s*(-?\d+)", log)
    result.update(
        rc=run["rc"],
        ranks_that_raised=ranks,
        rank_exit_codes=exit_codes,
        batches_logged=len(run["batches"]),
        seconds_from_error_to_exit=seconds,
        wall_s=round(run["wall_s"], 1),
        **{
            "pass": bool(
                run["rc"] != 0
                and run["rc"] < 124
                and ranks == list(range(WORLD_SIZE))
                and not run["batches"]
                and seconds is not None
                and seconds <= EXIT_BOUND_S
                and run["wall_s"] <= FAIL_WALL_BOUND_S
            )
        },
    )
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()
    runs = load_runs(args.manifest, args.runs)

    print("\nRuns:")
    for r in runs:
        med = "-" if r["median_ms"] is None else f"{r['median_ms']:.2f} ms"
        print(
            f"  {r['name']:<44} rc={r['rc']:<3} wall={r['wall_s']:7.1f}s "
            f"batches={len(r['batches']):4d} median iter_time={med} (n={r['n_timed']})"
        )
    arms = {r["arm"] for r in runs}
    preflight = all("preflight" in r["name"] for r in runs)
    results = []
    if not preflight and {"base", "default"} <= arms:
        results.append(step_time(runs, "default", "base", "Q1a default path step time"))
        results.append(loss_parity(runs, "default", "base", "Q1b default path losses"))
    if not preflight and {"default", "tagged"} <= arms:
        results.append(step_time(runs, "tagged", "default", "Q2a user batch step time"))
        results.append(loss_parity(runs, "tagged", "default", "Q2b user batch losses"))
    if "tagged" in arms:
        results.append(q3(runs))
    if "badval" in arms:
        results.append(q4(runs))
    print("\nResults:")
    for res in results:
        print(f"  [{'PASS' if res['pass'] else 'FAIL'}] {res['question']}")
        for key, value in res.items():
            if key not in ("question", "pass"):
                print(f"      {key}: {value}")
    if args.json is not None:
        args.json.write_text(json.dumps(results, indent=2, default=str))
    return 0 if all(r["pass"] for r in results) else 1


if __name__ == "__main__":
    sys.exit(main())
