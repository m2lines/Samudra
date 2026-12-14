#!/bin/bash
# SPDX-FileCopyrightText: 2026 Samudra Authors
# SPDX-License-Identifier: Apache-2.0
# Runs inside the #1037 container (screen.sbatch). Trains one arm of the residual
# screen from scratch: {obs, mixed} x {whole, residual}, β₂ 0.95, 3,000 main updates
# then #1037's 1,000-update observation cooldown. Rerunning resumes ckpt.pt.
# Usage: run_screen.sh <arm> [run name]   (SCREEN_STOP_AFTER stops early, for preflights)
# Follow-ups: SCREEN_LOSS_UNITS=state scores residual forecasts in state units, and
# SCREEN_FRESH_EXAMPLES=4 replays half of each update's eight examples.
set -euo pipefail
arm=${1:?arm: obs-whole, obs-residual, mixed-whole or mixed-residual} name=${2:-$1}
root=${SCREEN_RUN_ROOT:?Set the run root} tau=${SCREEN_INCREMENT_RMS:?Set the increment RMS .npz}
python=/workspace/.venv/bin/python
export PYTHONPATH=/spike-code/src PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
cd /spike-code
config="$root/$name/train.yaml"
if [[ ! -f "$config" ]]; then
  mkdir -p "$root/$name"
  "$python" - "$arm" "$name" "$root" "$tau" "${SCREEN_STOP_AFTER:-}" "$config" \
    "${SCREEN_LOSS_UNITS:-head}" "${SCREEN_FRESH_EXAMPLES:-8}" <<'PY'
import sys
from pathlib import Path

import yaml

from samudra.observations.config import ObservationTrainConfig

arm, name, root, tau, stop_after, out, loss_units, fresh = sys.argv[1:]
mix, head = arm.split("-")
base = {"obs": "long-obs-only.yaml", "mixed": "long-mixed.yaml"}[mix]
cfg = yaml.safe_load(Path("experiments/llc-observation-six-hour", base).read_text())
cfg["experiment"]["base_output_dir"] = root
cfg["experiment"]["name"] = name
# W&B (key in ~/.netrc on Beta) mirrors metrics.jsonl, which stays the record.
cfg["experiment"]["wandb"].update(
    mode="online", group="residual-screen", tags=["llc", "six-hour", "residual-screen", arm]
)
cfg["adam_betas"] = [0.9, 0.95]  # #1056: removes the loss spikes.
cfg["main_updates"], cfg["post_training_updates"] = 3000, 1000
cfg["milestone_updates"] = [1000, 2000, 3000]
cfg["probe"] = {}
if stop_after:
    cfg["stop_after"] = int(stop_after)
if {"whole": False, "residual": True}[head]:
    cfg["model"]["residual"] = "increment_rms"
    cfg["data"]["increment_rms"] = tau
    cfg["snapshot"]["forecast_loss_units"] = loss_units
cfg["fresh_examples"] = int(fresh)
ObservationTrainConfig.model_validate(cfg)
Path(out).write_text(yaml.safe_dump(cfg, sort_keys=False))
PY
fi
"$python" -m torch.distributed.run --standalone --nproc_per_node=4 \
  -m samudra.observations.train "$config"
