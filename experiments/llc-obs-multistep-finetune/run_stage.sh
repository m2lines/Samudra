#!/bin/bash
# SPDX-FileCopyrightText: 2026 Samudra Authors
# SPDX-License-Identifier: Apache-2.0
# Runs inside the #1037 container (stage.sbatch). One stage of one arm; rerunning
# resumes the stage's ckpt.pt. MSFT_STOP_AFTER and MSFT_GPUS serve the preflight.
# Usage: run_stage.sh <arm> <stage> <base train.yaml> <parent checkpoint>
set -euo pipefail
arm=${1:?arm A-D} stage=${2:?stage 1-6} base=${3:?base train.yaml} parent=${4:?parent checkpoint}
root=${MSFT_RUN_ROOT:?Set the run root}
python=/workspace/.venv/bin/python
export PYTHONPATH=/spike-code/src PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
cd /spike-code
name=msft-$arm-stage$stage${MSFT_SUFFIX:-}
config=$root/$name/train.yaml
if [[ ! -f "$config" ]]; then
  "$python" experiments/llc-obs-multistep-finetune/make_stage.py \
    "$base" "$parent" "$arm" "$stage" "$root" "$config"
  if [[ -n "${MSFT_SUFFIX:-}" || -n "${MSFT_STOP_AFTER:-}" ]]; then
    "$python" - "$config" "$name" "${MSFT_STOP_AFTER:-}" <<'PY'
import sys
from pathlib import Path

import yaml

path, name, stop = sys.argv[1:]
cfg = yaml.safe_load(Path(path).read_text())
cfg["experiment"]["name"] = name
cfg["experiment"]["wandb"]["mode"] = "disabled"
if stop:
    cfg["stop_after"] = int(stop)
    cfg["measure_timing"] = True
Path(path).write_text(yaml.safe_dump(cfg, sort_keys=False))
PY
  fi
fi
"$python" -m torch.distributed.run --standalone --nproc_per_node="${MSFT_GPUS:-4}" \
  -m samudra.observations.train "$config"
