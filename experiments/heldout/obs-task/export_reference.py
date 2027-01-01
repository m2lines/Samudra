# SPDX-FileCopyrightText: 2027 Samudra Authors
# SPDX-License-Identifier: Apache-2.0
r"""Write a port checkpoint in the reference's format, for the reference's scoring.

The reference's 30-day scoring (``rollout_eval.py`` on #1179's branch) loads
checkpoints of its own ``SurfaceInitializedModel``: the weights under ``model``,
their average under ``ema``, and a ``manifest`` naming the archive and the run's
config. This writes the port's ``checkpoints/ckpt.pt`` in that format. The
manifest is copied from ``--template``, a checkpoint of the reference run the
port reproduces, since ``rollout_eval.py`` refuses a checkpoint whose model,
data or task config differs from the ``--config`` it scores with. The copy
records where it came from (``manifest["exported_from"]``).

Every parameter must map one to one, and the residual head's scale must equal
the template's, or nothing is written. Nor is a checkpoint with a task that
never trained (an obs-only run's simulation path), whose scores would be
meaningless, unless ``--allow-untrained`` names it; the export records each
task's updates as the reference's ``exposure``.

    python export_reference.py --checkpoint run/checkpoints/ckpt.pt \
        --template <reference run>/saved_nets/endpoint.pt --out port.pt

The five-day reference's scorers (``score_obs.py`` and ``score_om4.py`` on the
om4-obs-best branch) find a run's config two directories above its
checkpoint. ``--run-dir`` writes that layout instead of ``--out``:
``<run-dir>/saved_nets/endpoint.pt``, and the template run's ``config.yaml``
beside ``saved_nets``.
"""

from __future__ import annotations

import argparse
import hashlib
import shutil
from pathlib import Path
from typing import Any

import torch


def reference_name(name: str) -> str:
    """A port parameter name as the reference names it."""
    return (
        "evolution." + name.removeprefix("network.")
        if name.startswith("network.")
        else name
    )


def reference_ema_name(key: str) -> str:
    """A port EMA key (its parameter name without dots) as the reference's."""
    return (
        "evolution" + key.removeprefix("network") if key.startswith("network") else key
    )


# The reference's source for each port task.
TASK_SOURCES = {"llc": "llc", "observation": "obs", "om4-family": "om4"}


def export(
    checkpoint: Path,
    template: Path,
    in_post_training: bool,
    allow_untrained: tuple[str, ...] = (),
) -> dict[str, Any]:
    # Both are locally produced training checkpoints (they hold generator states).
    port = torch.load(checkpoint, map_location="cpu", weights_only=False)
    reference = torch.load(template, map_location="cpu", weights_only=False)
    if "ema_params" not in port["ema"]:
        raise ValueError(
            f"{checkpoint} has no EMA copy: export a ckpt.pt, not ema_ckpt.pt"
        )

    record = port["model"].get(
        "task_record._extra_state", port["model"].get("module.task_record._extra_state")
    )
    if record is None:
        raise ValueError(f"{checkpoint} doesn't record which tasks trained")
    untrained = sorted(
        task
        for task, count in record["updates"].items()
        if count == 0 and task not in allow_untrained
    )
    if untrained:
        raise ValueError(
            f"tasks {untrained} never trained; pass --allow-untrained to export anyway"
        )
    skipped = {"target._extra_state", "task_record._extra_state"}
    model = {
        reference_name(name.removeprefix("module.")): value
        for name, value in port["model"].items()
        if name.removeprefix("module.") not in skipped
    }
    target = port["model"].get(
        "target._extra_state", port["model"].get("module.target._extra_state")
    )
    residual = reference["model"].get("residual._extra_state")
    if (target is None or target.get("target") != "increments") != (residual is None):
        raise ValueError("one checkpoint has a residual head and the other doesn't")
    if residual is not None:
        if not torch.allclose(
            target["scale"].float(), residual["scale"].float(), rtol=1e-6, atol=0
        ):
            raise ValueError("the port's increment scale differs from the template's")
        model["residual._extra_state"] = residual
    if set(model) != set(reference["model"]):
        missing = sorted(set(reference["model"]) - set(model))[:5]
        extra = sorted(set(model) - set(reference["model"]))[:5]
        raise ValueError(
            f"parameters don't map one to one: missing {missing}, extra {extra}"
        )
    for name, value in model.items():
        if (
            name != "residual._extra_state"
            and value.shape != reference["model"][name].shape
        ):
            raise ValueError(
                f"{name}: shape {tuple(value.shape)}, reference {tuple(reference['model'][name].shape)}"
            )

    ema = dict(port["ema"])
    ema["ema_params"] = {
        reference_ema_name(k): v for k, v in port["ema"]["ema_params"].items()
    }
    if set(ema["ema_params"]) != set(reference["ema"]["ema_params"]):
        raise ValueError("averaged parameters don't map one to one")

    manifest = dict(reference["manifest"])
    manifest["exported_from"] = {
        "checkpoint": str(checkpoint.resolve()),
        "sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        "template": str(template.resolve()),
    }
    return {
        "model": model,
        "ema": ema,
        "manifest": manifest,
        "updates": port["loss_fn_state"]["updates"],
        "in_post_training": in_post_training,
        "exposure": {
            TASK_SOURCES[task]: {"updates": count}
            for task, count in record["updates"].items()
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--template", type=Path, required=True)
    out = parser.add_mutually_exclusive_group(required=True)
    out.add_argument("--out", type=Path)
    out.add_argument(
        "--run-dir",
        type=Path,
        help="write <run-dir>/saved_nets/endpoint.pt and the template's config.yaml",
    )
    parser.add_argument("--in-post-training", action="store_true")
    parser.add_argument(
        "--allow-untrained",
        action="append",
        default=[],
        help="a task that never trained, to export anyway (repeatable)",
    )
    args = parser.parse_args()
    exported = export(
        args.checkpoint,
        args.template,
        args.in_post_training,
        tuple(args.allow_untrained),
    )
    if args.run_dir is None:
        torch.save(exported, args.out)
        print(f"wrote {args.out}")
        return
    config = args.template.parents[1] / "config.yaml"
    if not config.is_file():
        raise FileNotFoundError(f"the template run has no config: {config}")
    (args.run_dir / "saved_nets").mkdir(parents=True, exist_ok=False)
    torch.save(exported, args.run_dir / "saved_nets" / "endpoint.pt")
    shutil.copy(config, args.run_dir / "config.yaml")
    print(f"wrote {args.run_dir}")


if __name__ == "__main__":
    main()
