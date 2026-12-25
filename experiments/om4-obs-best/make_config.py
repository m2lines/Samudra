# SPDX-FileCopyrightText: 2026 Samudra Authors
# SPDX-License-Identifier: Apache-2.0
"""Write each arm's train.yaml: the full deterministic model, v2026-09 OM4, residual head.

Usage: python make_config.py <arm> <data_root> <run_root> <output.yaml> [fork checkpoint]
Arms differ only in the fields ARMS lists; everything else is shared.
"""

import sys
from pathlib import Path
from typing import Any

import yaml

from samudra.observations.config import ObservationTrainConfig

PRESET = Path(__file__).parents[2] / (
    "src/samudra/configs/observations/deterministic_mixed_large.yaml"
)
DATA: dict[str, str | None] = {
    "observations": "obs",
    "daily": "obs/daily",
    "normalization": "obs",
    "om4": "om4_onedeg",
    "cm4": None,
    "increment_rms": "om4_onedeg/OM4_increment_rms.zarr",
}
FINE_TUNE = [2, 3, 4, 6]  # Months per example in each quarter of post-training.
# name -> overrides. Fork arms (-rehearsal, -ft) continue a base arm's main.pt through
# post-training, which a fork may change; everything before it is the parent's.
ARMS: dict[str, dict[str, Any]] = {
    "om4obs": {"pretrain_mix": "om4-obs"},
    "obs": {"pretrain_mix": "obs"},
    "om4obs-rehearsal": {"pretrain_mix": "om4-obs", "post_training_mix": "om4-obs"},
    "om4obs-whole": {"pretrain_mix": "om4-obs", "residual": None},
    "om4cm4obs": {"pretrain_mix": "om4-cm4-obs", "cm4": "cm4_onedeg/CM4.zarr"},
    "om4obs-ft": {"pretrain_mix": "om4-obs", "post_training_rollout_months": FINE_TUNE},
    "obs-ft": {"pretrain_mix": "obs", "post_training_rollout_months": FINE_TUNE},
    # Preflight only: the longest chain on the GPU after two main updates.
    "chain-probe": {
        "pretrain_mix": "om4-obs",
        "post_training_rollout_months": [6],
        "main_updates": 2,
        "post_training_updates": 2,
        "milestone_updates": [],
    },
}


def build(arm: str, data_root: str, run_root: str, fork: str | None) -> dict:
    cfg = yaml.safe_load(PRESET.read_text())
    over = dict(ARMS[arm])
    data = dict(DATA)
    if "cm4" in over:
        data["cm4"] = over.pop("cm4")
    residual = over.pop("residual", "increment_rms")
    if residual is None:
        data["increment_rms"] = None
    cfg["data"] = data  # Python loading: no v3-pinned native or ERA5 caches.
    cfg["model"]["residual"] = residual
    cfg["model"]["forcing_mode"] = "per_source"  # shared_era5 needs a v3 ERA5 cache.
    cfg.update(
        main_updates=4000,
        post_training_updates=1000,
        milestone_updates=[2000, 4000],
        gradient_accumulation_steps=8,
        fresh_examples=4,
        engine="pipeline",
        measure_timing=True,
        fork_ckpt_path=fork,
    )
    cfg.update(over)
    cfg.pop("post_training_scheduler", None)
    cfg["post_training_scheduler"] = {"type": "linear_cooldown", "final_lr": 1e-6}
    cfg["experiment"].update(
        name=arm,
        data_root=data_root,
        base_output_dir=run_root,
        rand_seed=1729,
    )
    cfg["experiment"]["wandb"].update(
        mode="disabled", project="observational-transfer", group="om4-obs-best-20261216"
    )
    ObservationTrainConfig.model_validate(cfg)  # Fail here, not on a GPU.
    return cfg


if __name__ == "__main__":
    arm, data_root, run_root, out, *rest = sys.argv[1:]
    cfg = build(arm, data_root, run_root, rest[0] if rest else None)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(yaml.safe_dump(cfg, sort_keys=False))
    print(out)
