# SPDX-FileCopyrightText: 2026 Samudra Authors
#
# SPDX-License-Identifier: Apache-2.0

"""Print the acceptance test's pass/fail table from a job's runs.

beta.sbatch calls it at the end of a job; it can also run on its own:

    python summarize.py --manifest .../manifest.tsv --runs $SCR/runs [--json out.json]

It reads the job's manifest (one row per run: name, code, expected outcome,
exit code, start and end times), each run's ``steplog.jsonl`` (steplog.py), its
log beside the manifest, and the best checkpoint of the metrics runs. Runs are
grouped into arms by name: ``accept-metrics[-preflight]-<arm>[-r<n>]-<tag>``,
with arms ``base``, ``default``, ``metrics`` and ``omit``. The criteria are
the ones README.md states.
"""

import argparse
import csv
import datetime
import json
import math
import re
import statistics
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

WARMUP = 20  # batches skipped at the start of each epoch
N_LOSSES = 50  # leading batch losses compared across arms
CONSTANT = 0.25
WORLD_SIZE = 4
EXIT_BOUND_S = 120.0  # Q4: the job must exit this soon after the omission
TIMING_FLOOR = 0.005  # Q1: a difference under 0.5% of the step passes
OVERHEAD_LIMIT = 0.01  # Q2: an overhead under 1% of the step passes


def arm_of(name: str) -> tuple[str, str]:
    m = re.fullmatch(r"accept-metrics(?:-preflight)?-(\w+?)(?:-(r\d+))?-\w+", name)
    if m is None:
        raise ValueError(f"Unrecognized run name {name!r}")
    return m.group(1), m.group(2) or "r1"


def read_steplog(path: Path) -> tuple[list[dict], list[dict]]:
    """The batch records, each tagged with its epoch (1-based), and the epoch records."""
    batches, epochs = [], []
    epoch = 1
    for line in path.read_text().splitlines():
        record = json.loads(line)
        if record["kind"] == "batch":
            record["epoch"] = epoch
            batches.append(record)
        else:
            epochs.append(record)
            epoch += 1
    return batches, epochs


def steady(batches: list[dict], key: str) -> list[float]:
    """``key`` for each batch after the first WARMUP of its epoch."""
    position: dict[int, int] = defaultdict(int)
    out = []
    for record in batches:
        index = position[record["epoch"]]
        position[record["epoch"]] += 1
        if index >= WARMUP and record.get(key) is not None:
            out.append(float(record[key]))
    return out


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
            for key in ("train/batch/iter_time", "since_last"):
                values = steady(run["batches"], key)
                run[f"median {key}"] = statistics.median(values) if values else None
                run[f"n {key}"] = len(values)
            out.append(run)
    return out


def by_arm(runs: list[dict], arm: str) -> list[dict]:
    return [r for r in runs if r["arm"] == arm and r["rc"] == 0]


def timing(runs: list[dict], key: str = "median train/batch/iter_time") -> list[float]:
    return [r[key] for r in runs if r.get(key) is not None]


def q1(runs: list[dict]) -> dict[str, Any]:
    base, default = by_arm(runs, "base"), by_arm(runs, "default")
    result: dict[str, Any] = {"question": "Q1 default path: no slowdown, same losses"}
    tb, td = timing(base), timing(default)
    if len(tb) >= 2 and td:
        b, d = statistics.mean(tb), statistics.mean(td)
        noise = max(tb) - min(tb)
        allowed = max(noise, TIMING_FLOOR * b)
        result.update(
            base_medians_ms=[1e3 * t for t in tb],
            default_medians_ms=[1e3 * t for t in td],
            delta_ms=1e3 * (d - b),
            delta_pct=100 * (d - b) / b,
            allowed_ms=1e3 * allowed,
            timing_pass=abs(d - b) <= allowed,
        )
    losses = {
        (r["arm"], r["rep"]): [x["train/batch/loss"] for x in r["batches"][:N_LOSSES]]
        for r in base + default
    }
    base_keys = [k for k in losses if k[0] == "base"]
    pr_keys = [k for k in losses if k[0] == "default"]

    def max_rel(a: list[float], b: list[float]) -> float:
        n = min(len(a), len(b))
        return (
            max(rel(x, y) for x, y in zip(a[:n], b[:n], strict=True)) if n else math.nan
        )

    if len(base_keys) >= 2 and pr_keys:
        bb = max_rel(losses[base_keys[0]], losses[base_keys[1]])
        pb = max(max_rel(losses[p], losses[b]) for p in pr_keys for b in base_keys)
        first = max(rel(losses[p][0], losses[b][0]) for p in pr_keys for b in base_keys)
        tolerance = 0.0 if bb == 0 else 2 * bb
        result.update(
            n_losses=min(len(v) for v in losses.values()),
            loss_base_vs_base_max_rel=bb,
            loss_pr_vs_base_max_rel=pb,
            loss_batch0_pr_vs_base_rel=first,
            loss_tolerance=tolerance,
            loss_pass=pb <= tolerance,
        )
    keys = [k for k in ("timing_pass", "loss_pass") if k in result]
    result["pass"] = bool(keys) and all(result[k] for k in keys)
    return result


def q2(
    runs: list[dict], arm: str = "metrics", baseline: str = "default"
) -> dict[str, Any]:
    default, metrics = by_arm(runs, baseline), by_arm(runs, arm)
    result: dict[str, Any] = {
        "question": f"Q2 feature cost per step ({arm} vs {baseline})"
    }
    td, tm = timing(default), timing(metrics)
    if not (td and tm):
        result["pass"] = False
        return result
    d, m = statistics.mean(td), statistics.mean(tm)
    noise = max(td) - min(td)
    sd = timing(default, "median since_last")
    sm = timing(metrics, "median since_last")
    val_d = [e["after_last_batch"] for r in default for e in r["epochs"]]
    val_m = [e["after_last_batch"] for r in metrics for e in r["epochs"]]
    result.update(
        default_medians_ms=[1e3 * t for t in td],
        metrics_medians_ms=[1e3 * t for t in tm],
        overhead_ms=1e3 * (m - d),
        overhead_pct=100 * (m - d) / d,
        default_spread_ms=1e3 * noise,
        since_last_overhead_ms=(
            1e3 * (statistics.mean(sm) - statistics.mean(sd)) if sd and sm else None
        ),
        epoch_tail_s_default=val_d,
        epoch_tail_s_metrics=val_m,
        pass_=(m - d) <= max(OVERHEAD_LIMIT * d, noise),
    )
    result["pass"] = result.pop("pass_")
    return result


def _best_checkpoint(run: dict) -> dict[str, Any] | None:
    path = run["dir"] / "saved_nets" / "best_validation_ckpt.pt"
    if not path.exists():
        return None
    import torch

    ckpt = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    return {
        "epoch": ckpt["epoch"],
        "best_validation_score": ckpt["best_validation_score"],
        "identity": ckpt["validation_checkpoint_identity"],
    }


def q3(runs: list[dict]) -> dict[str, Any]:
    result: dict[str, Any] = {"question": "Q3 metrics correct under DDP"}
    metrics = by_arm(runs, "metrics") + by_arm(runs, "metricsfill")
    if not metrics:
        result["pass"] = False
        return result
    failures: list[str] = []
    rank_mean = (WORLD_SIZE - 1) / 2
    for run in metrics:
        name = run["name"]
        batches, epochs = run["batches"], run["epochs"]
        if not batches:
            failures.append(f"{name}: no batches logged")
            continue
        for b in batches:
            if b.get("train/batch/const") != CONSTANT:
                failures.append(
                    f"{name} batch {b['index']}: const {b.get('train/batch/const')}"
                )
            if b.get("train/batch/rank") != rank_mean:
                failures.append(
                    f"{name} batch {b['index']}: rank {b.get('train/batch/rank')}"
                )
            skill, loss = b.get("train/batch/skill"), b["train/batch/loss"]
            if skill is None or rel(-skill, loss) > 1e-6:
                failures.append(
                    f"{name} batch {b['index']}: skill {skill} vs loss {loss}"
                )
            lpc = b.get("train/batch/lpc_max")
            if lpc is None or lpc < loss * (1 - 1e-6):
                failures.append(
                    f"{name} batch {b['index']}: lpc_max {lpc} < loss {loss}"
                )
        skill_vs_loss = []
        for e in epochs:
            for key, want in (
                ("train/mean/const", CONSTANT),
                ("train/mean/rank", rank_mean),
                ("val/const", CONSTANT),
                ("val/rank", rank_mean),
            ):
                if e.get(key) != want:
                    failures.append(f"{name} epoch {e['epoch']}: {key} = {e.get(key)}")
            for key in ("val/skill", "val/lpc_max", "train/mean/skill"):
                if key not in e:
                    failures.append(f"{name} epoch {e['epoch']}: {key} missing")
            if "val/skill" in e and "val/mean/loss" in e:
                skill_vs_loss.append(rel(-e["val/skill"], e["val/mean/loss"]))
        run["val_skill_vs_val_loss_rel"] = skill_vs_loss
        scored = [(e["val/skill"], e["epoch"]) for e in epochs if "val/skill" in e]
        ckpt = _best_checkpoint(run)
        run["best_checkpoint"] = ckpt
        if not scored or ckpt is None:
            failures.append(f"{name}: no val/skill or no best checkpoint")
            continue
        # Ties go to the later epoch: the checkpoint saves a score no worse than the best.
        best_skill = max(s for s, _ in scored)
        best_epoch = max(ep for s, ep in scored if s == best_skill)
        if ckpt["epoch"] != best_epoch or ckpt["best_validation_score"] != best_skill:
            failures.append(
                f"{name}: best checkpoint epoch {ckpt['epoch']} score "
                f"{ckpt['best_validation_score']}, expected epoch {best_epoch} "
                f"score {best_skill} (val/skill by epoch: {scored})"
            )
        if ckpt["identity"] != {"metric": "val/skill", "mode": "max"}:
            failures.append(f"{name}: checkpoint identity {ckpt['identity']}")
        result.setdefault("runs", []).append(
            {
                "name": name,
                "batches_checked": len(batches),
                "val_skill_by_epoch": scored,
                "best_checkpoint": ckpt,
                "val_skill_vs_val_loss_rel": skill_vs_loss,
            }
        )
    result["failures"] = failures[:20]
    result["n_failures"] = len(failures)
    result["pass"] = not failures
    return result


def q4(runs: list[dict]) -> dict[str, Any]:
    result: dict[str, Any] = {"question": "Q4 omitted metric on one rank fails fast"}
    omit = [r for r in runs if r["arm"] == "omit"]
    if not omit:
        result["pass"] = False
        return result
    run = omit[0]
    log = run["log"].read_text(errors="replace") if run["log"].exists() else ""
    m = re.search(r"ACCEPT_OMIT rank=(\d+) call=(\d+) wall=([\d.]+)", log)
    seconds = float(run["end"]) - float(m.group(3)) if m else None
    # The first rank's logged failure, in UTC, is a second clock.
    failed = re.search(
        r"^(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d,\d{3}) - ERROR - train - Training failed",
        log,
        re.MULTILINE,
    )
    seconds_from_error_log = None
    if failed:
        when = datetime.datetime.strptime(failed.group(1), "%Y-%m-%d %H:%M:%S,%f")
        when = when.replace(tzinfo=datetime.UTC)
        seconds_from_error_log = float(run["end"]) - when.timestamp()
    error = re.search(r"ValueError: (An objective must report[^\n]*)", log)
    result.update(
        rc=run["rc"],
        omitted=m.group(0) if m else None,
        seconds_to_exit=seconds,
        seconds_from_logged_error_to_exit=seconds_from_error_log,
        bound_s=EXIT_BOUND_S,
        error=error.group(1) if error else None,
        torchrun_failure="ChildFailedError" in log,
        pass_=bool(
            run["rc"] != 0
            and run["rc"] < 124
            and (elapsed := seconds if seconds is not None else seconds_from_error_log)
            is not None
            and elapsed <= EXIT_BOUND_S
            and error
        ),
    )
    result["pass"] = result.pop("pass_")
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
        it = r["median train/batch/iter_time"]
        sl = r["median since_last"]
        print(
            f"  {r['name']:<48} rc={r['rc']:<3} wall={r['wall_s']:7.1f}s "
            f"batches={len(r['batches']):4d} "
            f"median iter_time={'-' if it is None else f'{1e3 * it:.2f} ms'} "
            f"(n={r['n train/batch/iter_time']}) "
            f"median since_last={'-' if sl is None else f'{1e3 * sl:.2f} ms'}"
        )
    arms = {r["arm"] for r in runs}
    preflight = all("preflight" in r["name"] for r in runs)
    results = []
    if not preflight and {"base", "default"} <= arms:
        results.append(q1(runs))
    if not preflight and {"default", "metrics"} <= arms:
        results.append(q2(runs))
    if not preflight and {"default", "metricsfill"} <= arms:
        results.append(q2(runs, "metricsfill"))
    if not preflight and {"metricsfill", "metrics"} <= arms:
        results.append(q2(runs, "metrics", "metricsfill"))
    if arms & {"metrics", "metricsfill"}:
        results.append(q3(runs))
    if "omit" in arms:
        results.append(q4(runs))
    print("\nResults:")
    for res in results:
        verdict = "PASS" if res["pass"] else "FAIL"
        print(f"  [{verdict}] {res['question']}")
        for key, value in res.items():
            if key not in ("question", "pass"):
                print(f"      {key}: {value}")
    if args.json is not None:
        args.json.write_text(json.dumps(results, indent=2, default=str))
    return 0 if all(r["pass"] for r in results) else 1


if __name__ == "__main__":
    sys.exit(main())
