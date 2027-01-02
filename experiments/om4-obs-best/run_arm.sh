#!/bin/bash
# SPDX-FileCopyrightText: 2026 Samudra Authors
# SPDX-License-Identifier: Apache-2.0
# Runs inside the container (train.sbatch, preflight.sbatch). Rerunning resumes ckpt.pt.
# Usage: run_arm.sh <arm> [fork checkpoint]
# Env: OOB_RUN_ROOT, OOB_DATA_ROOT; preflight sets OOB_GPUS=1, OOB_SUFFIX, OOB_STOP_AFTER,
# OOB_VALIDATION_FREQ.
set -euo pipefail
arm=${1:?arm} fork=${2:-}
root=${OOB_RUN_ROOT:?} data=${OOB_DATA_ROOT:?}
python=/workspace/.venv/bin/python
export PYTHONPATH=/oob-code/src PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
cd /oob-code
name=$arm${OOB_SUFFIX:-}
config=$root/configs/$name.yaml
if [[ ! -f "$config" ]]; then
  "$python" experiments/om4-obs-best/make_config.py "$arm" "$data" "$root" "$config" $fork
  if [[ -n "${OOB_SUFFIX:-}" ]]; then
    "$python" - "$config" "$name" "${OOB_STOP_AFTER:-4}" "${OOB_VALIDATION_FREQ:-4}" <<'PY'
import sys
from pathlib import Path

import yaml

path, name, stop, freq = sys.argv[1:]
cfg = yaml.safe_load(Path(path).read_text())
cfg["experiment"]["name"] = name
cfg["experiment"]["wandb"]["mode"] = "disabled"
cfg["stop_after"] = int(stop)
cfg["validation_freq"] = int(freq)
Path(path).write_text(yaml.safe_dump(cfg, sort_keys=False))
PY
  fi
fi
"$python" -m torch.distributed.run --standalone --nproc_per_node="${OOB_GPUS:-4}" \
  -m samudra.observations.train "$config"
