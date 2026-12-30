# SPDX-FileCopyrightText: 2026 Samudra Authors
#
# SPDX-License-Identifier: Apache-2.0

"""Human- and agent-readable reports for architecture searches."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

from samudra.utils.atomic import atomic_path
from samudra.utils.score import ScoreMode, TargetMode, rank_score

if TYPE_CHECKING:
    from samudra.search.successive_halving import SuccessiveHalving


def _code_line(provenance: dict[str, Any]) -> str:
    if provenance.get("source") == "package":
        version = _markdown(provenance.get("package_version"))
        return f"- Code: installed package `samudra=={version}`"
    return f"- Code commit: `{_markdown(provenance.get('commit'))}`"


def _markdown(value: Any) -> str:
    if value is None:
        return "—"
    if isinstance(value, float):
        return f"{value:.8g}"
    return str(value).replace("|", "\\|").replace("\n", " ")


def _describe(state: dict[str, Any], mode: ScoreMode) -> str:
    """The score's direction, and the metric it holds if the state records it."""
    direction = (
        f"nearest {_markdown(mode.target)}" if isinstance(mode, TargetMode) else mode
    )
    if (metric := state.get("score", {}).get("metric")) is None:
        return direction
    return f"{direction} of `{_markdown(metric)}`"


def _goal(mode: ScoreMode) -> str:
    match mode:
        case "min":
            return "minimizes"
        case "max":
            return "maximizes"
        case TargetMode(target=target):
            return f"keeps nearest {_markdown(target)}"
    raise ValueError(f"Unknown score mode {mode!r}")


def write_search_report(search: SuccessiveHalving, state: dict[str, Any]) -> Path:
    """Atomically write a compact account of outcomes and rung progression."""
    rows = search.result_rows(state)
    latest: dict[str, dict[str, Any]] = {}
    for row in rows:
        candidate = str(row["candidate"])
        if candidate not in latest or int(row["rung"]) > int(latest[candidate]["rung"]):
            latest[candidate] = row
    mode = search.score_mode(state)
    eligible = [row for row in latest.values() if row.get("eligible")]
    eligible.sort(key=lambda row: rank_score(float(row["best_validation_score"]), mode))
    failures = [row for row in latest.values() if not row.get("eligible")]
    final_rung = len(search.rungs) - 1
    finalists = [row for row in eligible if int(row["rung"]) == final_rung]
    outcome = (
        finalists[0]
        if state.get("status") in {"complete", "partial"} and finalists
        else None
    )

    lines = [
        f"# {search.config.name}",
        "",
        f"- Search run: `{search.run_id}`",
        f"- Status: **{_markdown(state.get('status'))}**",
        f"- Score: `best_validation_score` ({_describe(state, mode)})",
        _code_line(state.get("provenance", {})),
        f"- Created: {_markdown(state.get('created_at'))}",
        "",
    ]
    if failure := state.get("failure"):
        lines.extend(
            [
                "## Search failure",
                "",
                f"- Stage: `{_markdown(failure.get('stage'))}`",
                f"- Type: `{_markdown(failure.get('type'))}`",
                f"- Message: {_markdown(failure.get('message'))}",
                "",
            ]
        )
    if outcome is not None:
        label = (
            "Winner" if state.get("status") == "complete" else "Best completed finalist"
        )
        lines.extend(
            [
                "## Outcome",
                "",
                f"**{label}: `{_markdown(outcome['candidate'])}`** at "
                f"{_markdown(outcome.get('epochs'))} epochs with "
                "`best_validation_score="
                f"{_markdown(outcome['best_validation_score'])}`.",
                "",
            ]
        )

    lines.extend(
        [
            "## Latest eligible result per candidate",
            "",
            "| Rank | Candidate | Rung | Epochs | Best validation score | "
            "Train loss | Optimizer steps | W&B ID |",
            "|---:|---|---:|---:|---:|---:|---:|---|",
        ]
    )
    for rank, row in enumerate(eligible, start=1):
        values = [
            rank,
            f"`{_markdown(row['candidate'])}`",
            row["rung"],
            row.get("epochs"),
            row.get("best_validation_score"),
            row.get("train_loss"),
            row.get("optimizer_steps"),
            row.get("wandb_id"),
        ]
        lines.append("| " + " | ".join(_markdown(value) for value in values) + " |")
    if not eligible:
        lines.append("| — | No eligible results yet | — | — | — | — | — | — |")

    lines.extend(
        [
            "",
            "## Rung progression",
            "",
            "| Rung | Epoch budget | Candidates | Eligible | Promoted |",
            "|---:|---:|---:|---:|---|",
        ]
    )
    for rung in state["rungs"]:
        promoted = ", ".join(f"`{_markdown(name)}`" for name in rung["promoted"])
        lines.append(
            "| "
            + " | ".join(
                [
                    _markdown(rung["index"]),
                    _markdown(rung["epochs"]),
                    _markdown(len(rung["candidates"])),
                    _markdown(
                        sum(bool(row.get("eligible")) for row in rung["results"])
                    ),
                    promoted or "—",
                ]
            )
            + " |"
        )

    lines.extend(["", "## Ineligible or failed results", ""])
    if failures:
        lines.extend(
            [
                "| Candidate | Rung | Epochs | Last worker stage | Reason |",
                "|---|---:|---:|---|---|",
            ]
        )
        for row in sorted(failures, key=lambda item: str(item["candidate"])):
            values = [
                f"`{_markdown(row['candidate'])}`",
                row["rung"],
                row.get("epochs"),
                row.get("worker_stage"),
                row.get("worker_error") or row.get("error", "unknown"),
            ]
            lines.append("| " + " | ".join(_markdown(value) for value in values) + " |")
    else:
        lines.append("None recorded.")

    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            f"Promotion {_goal(mode)} best_validation_score at each cumulative "
            "epoch budget. Use [`results.parquet`](../results.parquet) for "
            "rung-level comparisons and [`epochs.parquet`](../epochs.parquet) "
            "for learning curves, timing, and metric breakdowns. Short-budget "
            "rankings are screening evidence, not a substitute for matched "
            "rollout evaluation of the finalists.",
            "",
        ]
    )
    report = search.search_dir / "analysis/report.md"
    with atomic_path(report) as temporary:
        temporary.write_text("\n".join(lines), encoding="utf-8")
    return report
