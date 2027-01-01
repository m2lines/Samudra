# SPDX-FileCopyrightText: 2027 Samudra Authors
# SPDX-License-Identifier: Apache-2.0
r"""Check that the port's loss equals #1037's on one checkpoint and one window per source.

The two codes both define a package named ``samudra``, so the check runs in two
processes:

1. ``reference``, with #1037's code first on ``PYTHONPATH``: it loads the run's
   config and checkpoint, reads one LLC window and one observation window, and
   records the windows' checksums, #1037's loss and its parts, and the gradient
   of a few parameters.
2. ``port``, with this branch's code: it reads the same windows through the
   port's ``SnapshotArchive``, checks that their checksums match, loads the same
   checkpoint into the port's emulator, and compares the loss, parts and
   gradients.

Both run in train mode (as training does) in fp32, then again under bf16
autocast, the precision #1037 trained in. ``--origin-index`` picks the window
within each source's validation split; ``--seed`` seeds the blocks hidden from
the initializer.

    PYTHONPATH=<#1037 code>/src python check_m0.py reference --config run.yaml \
        --checkpoint main-10000.pt --out reference.pt
    python check_m0.py port --reference reference.pt --out port.json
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
# Parameters whose gradients are compared, by #1037's names; the port's
# emulator calls the evolution network ``network``.
GRADIENT_PREFIXES = (
    "initializer.net.0",
    "initializer.input_adapters",
    "evolution.net.0",
    "evolution.net.1",
    "evolution.input_adapters",
    "evolution.geometry",
)
WINDOW_KEYS = (
    "surface",
    "validity",
    "forcing",
    "contexts",
    "initial_fields",
    "target_fields",
)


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


def gradient_norms(named: dict[str, torch.Tensor | None]) -> dict[str, float]:
    norms: dict[str, float] = {}
    for prefix in GRADIENT_PREFIXES:
        grads = [
            g.float().square().sum()
            for name, g in named.items()
            if name.startswith(prefix) and g is not None
        ]
        if not grads:
            raise KeyError(f"no gradients under {prefix}")
        norms[prefix] = float(torch.stack(grads).sum().sqrt())
    return norms


def autocast(device: torch.device, precision: str):
    return torch.autocast(
        device.type, dtype=torch.bfloat16, enabled=precision == "bf16"
    )


def reference(args: argparse.Namespace) -> None:
    """Under #1037's code."""
    # #1037's modules, importable in this phase only.
    from samudra.observations.config import ObservationTrainConfig
    from samudra.observations.snapshot import (  # type: ignore[import-not-found]
        snapshot_objective,
    )
    from samudra.observations.snapshot_data import (  # type: ignore[import-not-found]
        SnapshotSources,
    )

    device = deterministic()
    cfg: Any = ObservationTrainConfig.from_yaml(args.config)
    assert cfg.snapshot is not None, "not a six-hour snapshot run"
    sources = SnapshotSources(cfg, device)
    model = cfg.model.build(sources.obs.names).to(device)
    saved = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model.load_state_dict(saved["model"])
    model.train()
    record: dict[str, Any] = {
        "snapshots": str(cfg.data.local_path("snapshots", cfg.experiment)),
        "llc": str(cfg.data.local_path("llc", cfg.experiment)),
        "checkpoint": str(Path(args.checkpoint).resolve()),
        "model": cfg.model.model_dump(mode="json"),
        "task": cfg.snapshot.model_dump(mode="json"),
        "seed": args.seed,
        "windows": {},
        "results": {},
    }
    for source in SOURCES:
        origin = int(sources.origins[source, "validation"][args.origin_index])
        sample = sources.load(source, origin)
        record["windows"][source] = {
            "origin": origin,
            "checksums": {
                key: checksum(sample[key]) for key in WINDOW_KEYS if key in sample
            },
        }
        for precision in PRECISIONS:
            model.zero_grad(set_to_none=True)
            with autocast(device, precision):
                loss, parts, _ = snapshot_objective(
                    model, sample, sources.obs.area, source, args.seed, cfg.snapshot
                )
            loss.backward()
            record["results"][f"{source}/{precision}"] = {
                "loss": float(loss),
                "parts": {k: float(v) for k, v in parts.items()},
                "gradients": gradient_norms(
                    {n: p.grad for n, p in model.named_parameters()}
                ),
            }
            print(source, precision, record["results"][f"{source}/{precision}"])
    torch.save(record, args.out)


def port(args: argparse.Namespace) -> None:
    """Under this branch's code."""
    sys.path.insert(0, str(Path(__file__).parent))
    import train_obs

    device = deterministic()
    record = torch.load(args.reference, map_location="cpu", weights_only=False)
    network = train_obs.NetworkConfig.model_validate(
        {
            k: v
            for k, v in record["model"].items()
            if k in train_obs.NetworkConfig.model_fields
        }
    )
    task = record["task"]
    archive = train_obs.SnapshotArchive(
        Path(record["snapshots"]),
        Path(record["llc"]),
        history_steps=task["history_steps"],
        forecast_steps=task["forecast_steps"],
        observation_stride=task["observation_stride"],
    )
    objective = train_obs.SnapshotEvidence(
        history_steps=task["history_steps"],
        forecast_steps=task["forecast_steps"],
        observation_stride=task["observation_stride"],
        completion_weight=task["completion_weight"],
        reconstruction_weight=task["reconstruction_weight"],
    )
    report: dict[str, Any] = {"windows": {}, "results": {}}
    failures = []
    for precision in PRECISIONS:
        emulator = network.model_copy(update={"precision": precision}).build()
        train_obs.load_reference_checkpoint(emulator, Path(record["checkpoint"]))
        emulator.to(device).train()
        for source in SOURCES:
            expected = record["windows"][source]
            batch = archive.batch(source, expected["origin"], record["seed"])
            if precision == "fp32":
                got = {
                    key: checksum(getattr(batch, key))
                    for key in WINDOW_KEYS
                    if getattr(batch, key) is not None
                }
                same = got == expected["checksums"]
                report["windows"][source] = {"same": same, "checksums": got}
                if not same:
                    failures.append(f"{source} window differs")
            batch = batch.to(device)
            emulator.zero_grad(set_to_none=True)
            output = objective.loss(emulator, batch)
            output.loss.backward()
            # The loss reports the parts every source has; reconstruction is
            # LLC's alone, so read the parts directly.
            with torch.no_grad():
                parts = objective.parts(emulator, batch)
            grads = {
                ("evolution." + n.removeprefix("network."))
                if n.startswith("network.")
                else n: p.grad
                for n, p in emulator.named_parameters()
            }
            ref = record["results"][f"{source}/{precision}"]
            got_parts = {k: float(v) for k, v in parts.items()}
            got_grads = gradient_norms(grads)
            tolerance = args.rtol if precision == "fp32" else args.rtol_bf16
            comparisons: dict[str, tuple[float, float]] = {
                "loss": (float(output.loss), ref["loss"])
            }
            for name, value in got_parts.items():
                comparisons[f"parts/{name}"] = (value, ref["parts"][name])
            for name, value in got_grads.items():
                comparisons[f"grad/{name}"] = (value, ref["gradients"][name])
            rows = {}
            for name, (value, want) in comparisons.items():
                relative = abs(value - want) / max(abs(want), 1e-30)
                rows[name] = {"port": value, "reference": want, "relative": relative}
                if relative > tolerance:
                    failures.append(f"{source}/{precision} {name}: {relative:.2e}")
            report["results"][f"{source}/{precision}"] = rows
            print(source, precision, json.dumps(rows, indent=1))
    report["failures"] = failures
    Path(args.out).write_text(json.dumps(report, indent=1))
    print("FAIL" if failures else "PASS", failures)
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
