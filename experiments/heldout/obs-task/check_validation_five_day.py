# SPDX-FileCopyrightText: 2027 Samudra Authors
# SPDX-License-Identifier: Apache-2.0
"""Score a reference five-day checkpoint with the port's year-long validation.

With ``--weights ema`` the score must equal the one the reference logged for
that checkpoint (``rollout_val/365d/normalized_rmse/channel_mean`` in its
``metrics.jsonl``), which checks ``AnnualValidation`` against the reference's
``annual_metrics``. ``--weights model`` scores the raw weights a fork starts
from.

    python check_validation_five_day.py configs/five-day/om4obs.yaml \
        --checkpoint main.pt --expected 0.08572320380614237
"""

from __future__ import annotations

import argparse
import contextlib
import json
import sys
from pathlib import Path
from typing import Any

import torch
import yaml

sys.path.insert(0, str(Path(__file__).parent))
import obs_common  # noqa: E402
import train_obs  # noqa: E402
from five_day import SELECTION  # noqa: E402


class _Trainer:
    """What ``AnnualValidation.score`` reads from a trainer."""

    def __init__(self, model: torch.nn.Module) -> None:
        self.model = model

    def eval_weights(self) -> Any:
        return contextlib.nullcontext()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("config", type=Path)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument(
        "--expected", type=float, help="the reference's logged EMA score"
    )
    parser.add_argument("--rtol", type=float, default=1e-3)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    with args.config.open() as f:
        cfg = train_obs.TrainObsConfig.model_validate(yaml.safe_load(f))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    scores = {}
    for weights in ("ema", "model"):
        emulator, _, _, validation = cfg.task.build(
            cfg.model,
            accumulation=1,
            fresh_examples=1,
            updates_per_epoch=1,
            main_updates=1,
            post_training_updates=0,
            validate_every=1,
            seed=cfg.seed,
            rank=0,
        )
        obs_common.load_reference_checkpoint(emulator, args.checkpoint, weights=weights)
        metrics = validation.score(_Trainer(emulator.to(device)))  # type: ignore[attr-defined, arg-type]
        scores[weights] = metrics[SELECTION]
        print(weights, metrics[SELECTION], flush=True)
    report: dict[str, Any] = {"scores": scores, "expected": args.expected}
    failed = False
    if args.expected is not None:
        error = abs(scores["ema"] - args.expected) / args.expected
        report["ema_error"] = error
        failed = error > args.rtol
    args.out.write_text(json.dumps(report, indent=1))
    print("FAIL" if failed else "PASS", json.dumps(report))
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
