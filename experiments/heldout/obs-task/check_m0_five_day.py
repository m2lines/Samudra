# SPDX-FileCopyrightText: 2027 Samudra Authors
# SPDX-License-Identifier: Apache-2.0
r"""Check that the five-day port's loss equals the reference's on one checkpoint.

The reference is ``experiment/om4-obs-best`` (#1086, trained at cb83b5afd). As
``check_m0.py`` does for the six-hour task, the check runs in two processes,
because both codes define a package named ``samudra``:

1. ``reference``, with the reference's code first on ``PYTHONPATH``: it opens
   the run's sources as its ``train.py`` does, loads the checkpoint's weights,
   and for each source (observations, OM4) computes three examples through the
   reference's own ``pipeline.Objective``: a fresh month; the next month,
   continued from the states the fresh month ended in (replay); and the two
   months chained, with gradients through both (post-training's multi-month
   examples). It records the months' checksums, each loss, its parts, the
   gradient norms of a few parameter groups and the final states.
2. ``port``, with this branch's code: it builds the port's sources through
   ``FiveDayTask.build``, reads the same months through its loader, checks the
   checksums, loads the same checkpoint and compares everything.

Both run in train mode: in fp32 (to ``--rtol``), then under bf16 autocast, the
precision the reference trained in (to ``--rtol-bf16``).

    PYTHONPATH=<reference code>/src python check_m0_five_day.py reference \
        --config om4obs.yaml --data-root <data> --checkpoint main.pt --out ref.pt
    PYTHONPATH=<port code>/src python check_m0_five_day.py port \
        --reference ref.pt --out port.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Literal

import torch
import yaml

sys.path.insert(0, str(Path(__file__).parent))
from check_m0 import autocast, checksum, deterministic, reference_names  # noqa: E402

SOURCES: tuple[Literal["obs", "om4"], ...] = ("obs", "om4")
PRECISIONS = ("fp32", "bf16")
CASES = ("fresh", "replay", "chain")
# Parameter groups whose gradient norms are compared, by the reference's names.
PREFIXES = (
    "initializer.net.0",
    "initializer.input_adapters",
    "evolution.net.0",
    "evolution.net.1",
    "evolution.input_adapters",
    "forcing_encoders.observation",
)


def group_norms(named: dict[str, torch.Tensor | None]) -> dict[str, float]:
    """Each group's norm; zero for a group without gradients (another task's)."""
    norms = {}
    for prefix in PREFIXES:
        values = [
            t.float().square().sum()
            for name, t in named.items()
            if name.startswith(prefix) and t is not None
        ]
        norms[prefix] = float(torch.stack(values).sum().sqrt()) if values else 0.0
    return norms


def sums(sample: dict[str, Any]) -> dict[str, str]:
    return {
        key: checksum(value)
        for key, value in sorted(sample.items())
        if isinstance(value, torch.Tensor)
    }


def months(case: str) -> tuple[int, int]:
    """The first month of a case and how many months it forecasts."""
    return {"fresh": (0, 1), "replay": (1, 1), "chain": (0, 2)}[case]


def reference(args: argparse.Namespace) -> None:
    """Under the reference's code."""
    from samudra.observations.config import ObservationTrainConfig
    from samudra.observations.pipeline import Objective  # type: ignore[attr-defined]
    from samudra.observations.train import build_sources  # type: ignore[attr-defined]

    device = deterministic()
    values = yaml.safe_load(args.config.read_text())
    values["experiment"]["data_root"] = str(args.data_root)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    config = args.out.with_suffix(".yaml")
    config.write_text(yaml.safe_dump(values))
    cfg: Any = ObservationTrainConfig.from_yaml(config)
    sources = build_sources(cfg, device)
    data = sources.obs
    saved = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    scale = data.increment_scale  # type: ignore[attr-defined]
    model = cfg.model.build(data.grid["names"].tolist(), scale)
    model.load_state_dict(saved["model"])
    model = model.to(device).train()
    objective = Objective(model, data, cfg.loss)

    def path(name: str) -> str:
        return str(cfg.data.local_path(name, cfg.experiment))

    record: dict[str, Any] = {
        "observations": path("observations"),
        "daily": path("daily"),
        "om4": path("om4"),
        "increment_rms": path("increment_rms"),
        "checkpoint": str(Path(args.checkpoint).resolve()),
        "model": cfg.model.model_dump(mode="json"),
        "seed": args.seed,
        "origins": {},
        "coverage": sources.paths[args.origin_index + 1].stem,
        "checksums": {},
        "results": {},
        "final": {},
    }
    for source in SOURCES:
        if source == "obs":
            candidates: list[Any] = [p.stem for p in sources.paths]
        else:
            candidates = list(range(len(sources.models["om4"].windows)))
        origin = [o for o in candidates if sources.layout(source, o, 1) is not None][
            args.origin_index
        ]
        record["origins"][source] = origin
        links = []
        for month in (0, 1):
            sample = sources.load(source, origin, month)
            links.append(
                {
                    "sample": sample,
                    "auxiliary": sources.auxiliary(source, origin, month, sample),
                }
            )
            record["checksums"][f"{source}/{month}"] = sums(dict(sample))
        coverage = (
            sources.load("obs", record["coverage"])["validity"]
            if source != "obs"
            else None
        )
        for precision in PRECISIONS:
            for case in CASES:
                first, count = months(case)
                item = {
                    **links[first],
                    "chain": links[first + 1 : first + count],
                    "coverage": coverage,
                    "seed": args.seed,
                    "cached": record["final"][f"{source}/fresh"].to(device)
                    if case == "replay"
                    else None,
                }
                model.zero_grad(set_to_none=True)
                with autocast(device, precision):
                    loss, parts, final = objective(source, item)
                loss.backward()
                if precision == "fp32":
                    record["final"][f"{source}/{case}"] = final.detach().cpu()
                result = {
                    "loss": float(loss),
                    "parts": {k: float(v) for k, v in parts.items()},
                    "gradients": group_norms(
                        {n: p.grad for n, p in model.named_parameters()}
                    ),
                }
                record["results"][f"{source}/{case}/{precision}"] = result
                print(source, case, precision, result, flush=True)
    torch.save(record, args.out)


def port(args: argparse.Namespace) -> None:
    """Under this branch's code."""
    import five_day
    import obs_common

    device = deterministic()
    record = torch.load(args.reference, map_location="cpu", weights_only=False)
    fields = obs_common.NetworkConfig.model_fields
    network = obs_common.NetworkConfig.model_validate(
        {
            "history_steps": 19,
            "tasks": ("om4-family", "observation"),
            **{k: v for k, v in record["model"].items() if k in fields},
        }
    )
    task = five_day.FiveDayTask(
        observations=Path(record["observations"]),
        daily=Path(record["daily"]),
        om4=Path(record["om4"]),
        increment_rms=Path(record["increment_rms"]),
        mix=("obs", "om4"),
    )
    _, objective, _, _ = task.build(
        network,
        accumulation=1,
        fresh_examples=1,
        updates_per_epoch=1,
        main_updates=1,
        post_training_updates=0,
        validate_every=1,
        seed=record["seed"],
        rank=0,
    )
    sources = objective.sources
    failures: list[str] = []
    report: dict[str, Any] = {"checksums": {}, "results": {}}

    def compare(label: str, got: float, want: float, tolerance: float) -> dict:
        error = abs(got - want) / max(abs(want), 1e-30) if want else abs(got)
        if error > tolerance:
            failures.append(
                f"{label}: port {got:.6g}, reference {want:.6g} ({error:.1e})"
            )
        return {"port": got, "reference": want, "error": error}

    emulators = {}
    for precision in PRECISIONS:
        emulator = network.model_copy(update={"precision": precision}).build(
            five_day.STATE_NAMES, sources.obs.increment_scale
        )
        obs_common.load_reference_checkpoint(emulator, Path(record["checkpoint"]))
        emulators[precision] = emulator.to(device).train()
    for source in SOURCES:
        origin = record["origins"][source]
        coverage = record["coverage"] if source != "obs" else None
        for case in CASES:
            first, count = months(case)
            plan = five_day.PlannedMonth(
                source, origin, record["seed"], coverage, count
            )
            batch = five_day.read_month(sources, source, origin, first, plan)
            for index, (sample, _) in enumerate(batch.links):
                label = f"{source}/{first + index}"
                same = sums(sample) == record["checksums"][label]
                report["checksums"][f"{source}/{case}/{index}"] = same
                if not same:
                    failures.append(f"{label} month differs")
            if case == "replay":
                batch.cached = record["final"][f"{source}/fresh"]
            batch = batch.to(device)
            for precision, emulator in emulators.items():
                tolerance = args.rtol if precision == "fp32" else args.rtol_bf16
                label = f"{source}/{case}/{precision}"
                want = record["results"][label]
                emulator.zero_grad(set_to_none=True)
                loss, parts, final = objective.example(emulator, batch)
                loss.backward()
                grads = group_norms(
                    reference_names({n: p.grad for n, p in emulator.named_parameters()})
                )
                rows = {
                    "loss": compare(
                        f"{label} loss", float(loss), want["loss"], tolerance
                    )
                }
                if set(parts) != set(want["parts"]):
                    failures.append(
                        f"{label} parts {sorted(parts)} != {sorted(want['parts'])}"
                    )
                for name, part in parts.items():
                    rows[f"parts/{name}"] = compare(
                        f"{label} {name}",
                        float(part),
                        want["parts"].get(name, 0.0),
                        tolerance,
                    )
                for name, norm in grads.items():
                    rows[f"grad/{name}"] = compare(
                        f"{label} grad {name}", norm, want["gradients"][name], tolerance
                    )
                if precision == "fp32":
                    expected = record["final"][f"{source}/{case}"]
                    relative = float((final.cpu() - expected).norm()) / float(
                        expected.norm()
                    )
                    rows["final_states"] = compare(
                        f"{label} final states", relative, 0.0, tolerance
                    )
                report["results"][label] = rows
                print(label, json.dumps(rows, indent=1), flush=True)
    report["failures"] = failures
    Path(args.out).write_text(json.dumps(report, indent=1))
    print("FAIL" if failures else "PASS", json.dumps(failures, indent=1))
    if failures:
        raise SystemExit(1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    ref = sub.add_parser("reference")
    ref.add_argument("--config", type=Path, required=True)
    ref.add_argument("--data-root", type=Path, required=True)
    ref.add_argument("--checkpoint", type=Path, required=True)
    ref.add_argument("--out", type=Path, required=True)
    ref.add_argument("--seed", type=int, default=12345)
    ref.add_argument("--origin-index", type=int, default=0)
    got = sub.add_parser("port")
    got.add_argument("--reference", type=Path, required=True)
    got.add_argument("--out", type=Path, required=True)
    got.add_argument("--rtol", type=float, default=1e-5)
    got.add_argument("--rtol-bf16", type=float, default=1e-2)
    args = parser.parse_args()
    reference(args) if args.command == "reference" else port(args)


if __name__ == "__main__":
    main()
