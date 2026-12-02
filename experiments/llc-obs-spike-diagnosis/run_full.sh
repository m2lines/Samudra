#!/bin/bash
# SPDX-FileCopyrightText: 2026 Samudra Authors
# SPDX-License-Identifier: Apache-2.0
# Runs inside the #1037 container (full_run.sbatch). Trains one of #1037's long
# recipes from scratch with only the listed changes. Rerunning resumes ckpt.pt.
set -euo pipefail
base=${1:?base config under experiments/llc-observation-six-hour} name=${2:?run name}
root=${SPIKE_RUN_ROOT:?Set the run root}
python=/workspace/.venv/bin/python
export PYTHONPATH=/spike-code/src PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
cd /spike-code
config="$root/$name/train.yaml"
if [[ ! -f "$config" ]]; then
  mkdir -p "$root/$name"
  "$python" - "$base" "$root" "$name" "$config" <<'PY'
import sys
from pathlib import Path

import yaml

from samudra.observations.config import ObservationTrainConfig

base, root, name, out = sys.argv[1:]
cfg = yaml.safe_load(Path("experiments/llc-observation-six-hour", base).read_text())
cfg["experiment"]["base_output_dir"] = root
cfg["experiment"]["name"] = name
# W&B (key in ~/.netrc on Beta since 2026-12-02) mirrors metrics.jsonl, which stays the record.
cfg["experiment"]["wandb"].update(mode="online", tags=["llc", "six-hour", "beta2-0.95", name])
cfg["adam_betas"] = [0.9, 0.95]  # The only recipe change from #1037.
cfg["milestone_updates"] = [2000, 4000, 6000, 8000, 10000]
cfg["probe"] = {}  # Read-only per-update step-size and rollout records.
ObservationTrainConfig.model_validate(cfg)
Path(out).write_text(yaml.safe_dump(cfg, sort_keys=False))
PY
fi
"$python" -m torch.distributed.run --standalone --nproc_per_node=4 \
  -m samudra.observations.train "$config"
