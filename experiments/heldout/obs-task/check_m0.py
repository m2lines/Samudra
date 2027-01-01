# SPDX-FileCopyrightText: 2027 Samudra Authors
# SPDX-License-Identifier: Apache-2.0
r"""Check that the port's loss equals the reference's on one checkpoint and a few windows.

The reference is the six-hour task on ``experiment/llc-obs-multistep-finetune``
(#1179). The two codes both define a package named ``samudra``, so the check
runs in two processes:

1. ``reference``, with the reference's code first on ``PYTHONPATH``: it loads a
   run's config and checkpoint, and for each source reads one training window
   and computes its loss; with replay on, it also continues the trajectory into
   its next window from the states the first ended in. It records the windows'
   checksums, each loss, its parts, the gradient norms of a few parameter
   groups, and the states each first window ended in. It also records the norms
   of the checkpoint's averaged (EMA) weights, which fine-tunes start from.
2. ``port``, with this branch's code: it reads the same windows through the
   port's ``SnapshotArchive``, checks their checksums, loads the same checkpoint
   into the port's emulator, and compares everything. The replayed window starts
   from the reference's stored states, so it checks replay alone.

Both run in train mode, as training does: in fp32 (to ``--rtol``), then under
bf16 autocast, the precision the reference trained in (to ``--rtol-bf16``).

    PYTHONPATH=<reference code>/src python check_m0.py reference \
        --config train.yaml --checkpoint main-3000.pt --out reference.pt
    PYTHONPATH=<port code>/src python check_m0.py port \
        --reference reference.pt --out port.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch

SOURCES: tuple[Literal["llc", "obs"], ...] = ("llc", "obs")
PRECISIONS = ("fp32", "bf16")
# Parameter groups whose gradient and EMA norms are compared, by the reference's
# names; the port's emulator calls the evolution network ``network``.
PREFIXES = (
    "initializer.net.0",
    "initializer.input_adapters",
    "evolution.net.0",
    "evolution.net.1",
    "evolution.input_adapters",
    "evolution.geometry",
)
# The reference's sample keys, and the port's batch fields they correspond to.
WINDOW_KEYS = {
    "surface": "surface",
    "validity": "validity",
    "atmosphere": "forcing",
    "contexts": "contexts",
    "initial_fields": "initial_fields",
    "target_fields": "target_fields",
}


def checksum(array: Any) -> str:
    values = np.ascontiguousarray(
        array.detach().cpu().numpy() if isinstance(array, torch.Tensor) else array
    )
    return hashlib.sha256(values.tobytes()).hexdigest()


def deterministic() -> torch.device:
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def group_norms(named: dict[str, torch.Tensor | None]) -> dict[str, float]:
    norms: dict[str, float] = {}
    for prefix in PREFIXES:
        values = [
            t.float().square().sum()
            for name, t in named.items()
            if name.startswith(prefix) and t is not None
        ]
        if not values:
            raise KeyError(f"nothing under {prefix}")
        norms[prefix] = float(torch.stack(values).sum().sqrt())
    return norms


def reference_names(named: dict[str, Any]) -> dict[str, Any]:
    """The port's parameter names, as the reference names them."""
    return {
        ("evolution." + name.removeprefix("network."))
        if name.startswith("network.")
        else name: value
        for name, value in named.items()
    }


def autocast(device: torch.device, precision: str) -> Any:
    return torch.autocast(
        device.type, dtype=torch.bfloat16, enabled=precision == "bf16"
    )


def reference(args: argparse.Namespace) -> None:
    """Under the reference's code."""
    # The reference's modules, importable in this phase only.
    import samudra.observations.snapshot as snapshot  # type: ignore[import-not-found]
    import samudra.observations.snapshot_data as snapshot_data  # type: ignore[import-not-found]
    from samudra.observations.config import ObservationTrainConfig
    from samudra.utils.ema import EMATracker

    device = deterministic()
    cfg: Any = ObservationTrainConfig.from_yaml(args.config)
    assert cfg.snapshot is not None, "not a six-hour snapshot run"
    sources = snapshot_data.SnapshotSources(cfg, device)
    scale = sources.obs.increment_scale
    saved = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    averaged = cfg.model.build(sources.obs.names, scale)
    averaged.load_state_dict(saved["model"])
    EMATracker.from_state(saved["ema"], averaged).copy_to(averaged)
    ema_norms = group_norms(dict(averaged.named_parameters()))
    del averaged
    model = cfg.model.build(sources.obs.names, scale).to(device)
    model.load_state_dict(saved["model"])
    model.train()
    data = cfg.data
    record: dict[str, Any] = {
        "snapshots": str(data.local_path("snapshots", cfg.experiment)),
        "llc": str(data.local_path("llc", cfg.experiment)),
        "increment_rms": None
        if data.increment_rms is None
        else str(data.local_path("increment_rms", cfg.experiment)),
        "checkpoint": str(Path(args.checkpoint).resolve()),
        "model": cfg.model.model_dump(mode="json"),
        "task": cfg.snapshot.model_dump(mode="json"),
        "seed": args.seed,
        "ema_norms": ema_norms,
        "windows": {},
        "results": {},
        "final": {},
    }
    replay = cfg.fresh_examples < cfg.gradient_accumulation_steps
    for source in SOURCES:
        train = sources.origins[source, "train"]
        # With replay, a training window whose next window is one too, so replay
        # can continue it. (Windows past the replay horizon have none.)
        candidates = [
            int(o)
            for o in train
            if not replay or sources.continuation(source, int(o), 1) is not None
        ]
        origin = candidates[args.origin_index]
        cases = {"fresh": sources.load(source, origin)}
        if replay:
            cases["replay"] = sources.load(source, origin, month=1)
        record["windows"][source] = {
            "origin": origin,
            "steps": cfg.snapshot.forecast_steps,
            "checksums": {
                case: {
                    key: checksum(sample[key]) for key in WINDOW_KEYS if key in sample
                }
                for case, sample in cases.items()
            },
        }
        for precision in PRECISIONS:
            for case, sample in cases.items():
                cached = (
                    record["final"][source].to(device) if case == "replay" else None
                )
                model.zero_grad(set_to_none=True)
                with autocast(device, precision):
                    loss, parts, final = snapshot.snapshot_objective(
                        model,
                        sample,
                        sources.obs.area,
                        source,
                        args.seed,
                        cfg.snapshot,
                        cached=cached,
                    )
                loss.backward()
                if case == "fresh" and precision == "fp32":
                    record["final"][source] = final.detach().cpu()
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
    sys.path.insert(0, str(Path(__file__).parent))
    import obs_common
    import six_hour

    device = deterministic()
    record = torch.load(args.reference, map_location="cpu", weights_only=False)
    task = record["task"]
    fields = obs_common.NetworkConfig.model_fields
    network = obs_common.NetworkConfig.model_validate(
        {
            "history_steps": task["history_steps"],
            "tasks": ("llc", "observation"),
            "forcing_mode": "shared_era5",
            **{k: v for k, v in record["model"].items() if k in fields},
        }
    )
    archive = six_hour.SnapshotArchive(
        Path(record["snapshots"]),
        Path(record["llc"]),
        history_steps=task["history_steps"],
        forecast_steps=task["forecast_steps"],
        increment_rms=None
        if record["increment_rms"] is None
        else Path(record["increment_rms"]),
    )
    objective = six_hour.SnapshotEvidence(
        archive,
        history_steps=task["history_steps"],
        forecast_steps=task["forecast_steps"],
        observation_stride=task["observation_stride"],
        completion_weight=task["completion_weight"],
        reconstruction_weight=task["reconstruction_weight"],
        forecast_loss_units=task.get("forecast_loss_units", "state"),
    )
    failures: list[str] = []
    report: dict[str, Any] = {"windows": {}, "results": {}}

    def compare(label: str, got: float, want: float, tolerance: float) -> dict:
        error = abs(got - want) / max(abs(want), 1e-30) if want else abs(got)
        if error > tolerance:
            failures.append(
                f"{label}: port {got:.6g}, reference {want:.6g} ({error:.1e})"
            )
        return {"port": got, "reference": want, "error": error}

    # The averaged weights a fine-tune starts from.
    names = six_hour.LLC_STATE_NAMES
    averaged = network.build(names, archive.increment_scale)
    obs_common.load_reference_checkpoint(
        averaged, Path(record["checkpoint"]), weights="ema"
    )
    report["ema_norms"] = {
        name: compare(f"ema {name}", got, record["ema_norms"][name], 1e-7)
        for name, got in group_norms(
            reference_names(dict(averaged.named_parameters()))
        ).items()
    }
    del averaged

    emulators = {}
    for precision in PRECISIONS:
        emulator = network.model_copy(update={"precision": precision}).build(
            names, archive.increment_scale
        )
        obs_common.load_reference_checkpoint(emulator, Path(record["checkpoint"]))
        emulators[precision] = emulator.to(device).train()
    for source in SOURCES:
        window = record["windows"][source]
        origin, steps = window["origin"], window["steps"]
        for case, expected in window["checksums"].items():
            start = objective.continuation(source, origin, int(case == "replay"))
            assert start is not None
            batch = archive.batch(source, start, record["seed"], steps=steps)
            got = {
                key: checksum(getattr(batch, field))
                for key, field in WINDOW_KEYS.items()
                if getattr(batch, field) is not None
            }
            report["windows"][f"{source}/{case}"] = {"same": got == expected}
            if got != expected:
                differ = sorted(k for k in expected if got.get(k) != expected[k])
                failures.append(f"{source}/{case} window differs in {differ}")
            if case == "replay":
                batch.cached = record["final"][source]
                batch.window = 1
            batch = batch.to(device)
            for precision, emulator in emulators.items():
                tolerance = args.rtol if precision == "fp32" else args.rtol_bf16
                label = f"{source}/{case}/{precision}"
                want = record["results"][label]
                emulator.zero_grad(set_to_none=True)
                output = objective.loss(emulator, batch)
                output.loss.backward()
                grads = group_norms(
                    reference_names({n: p.grad for n, p in emulator.named_parameters()})
                )
                # The loss reports the parts every source has; reconstruction
                # is LLC's alone, so read the parts directly.
                with torch.no_grad():
                    rollout = objective.rollout(emulator, batch)
                    parts = objective.parts(emulator, batch, rollout)
                rows = {
                    "loss": compare(
                        f"{label} loss", float(output.loss), want["loss"], tolerance
                    )
                }
                for name, part in parts.items():
                    rows[f"parts/{name}"] = compare(
                        f"{label} {name}", float(part), want["parts"][name], tolerance
                    )
                for name, norm in grads.items():
                    rows[f"grad/{name}"] = compare(
                        f"{label} grad {name}",
                        norm,
                        want["gradients"][name],
                        tolerance,
                    )
                if case == "fresh" and precision == "fp32":
                    final = rollout.final.cpu()
                    expected_final = record["final"][source]
                    relative = float((final - expected_final).norm()) / float(
                        expected_final.norm()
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
