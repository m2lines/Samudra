#!/bin/bash -l
# SPDX-FileCopyrightText: 2026 Samudra Authors
# SPDX-License-Identifier: Apache-2.0
# Usage: OOB_RUN_ROOT=... OOB_DATA_ROOT=... OOB_CODE=... sbatch preflight.sbatch <arm>...
# One GPU, test QOS: the observation CPU tests, then for each arm OOB_STOP_AFTER updates
# with a validation every OOB_VALIDATION_FREQ, timed, while nvidia-smi samples memory.
#SBATCH --job-name=oob-preflight
#SBATCH --account=ny_lz1955_multiscale
#SBATCH --partition=beta_test
#SBATCH --qos=test
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=41
#SBATCH --gres=gpu:1
#SBATCH --mem=240G
#SBATCH --time=00:59:00
set -euo pipefail
: "${OOB_RUN_ROOT:?}" "${OOB_DATA_ROOT:?}" "${OOB_CODE:?}"
mkdir -p "$OOB_RUN_ROOT/logs"
unset SLURM_TRES_PER_TASK
started=$(date +%s)
OOB_DATA_ROOT=$(bash "$OOB_CODE/experiments/om4-obs-best/stage_data.sh" "$OOB_DATA_ROOT")
echo "Staged OM4 to $OOB_DATA_ROOT in $(( $(date +%s) - started )) s"
export OOB_DATA_ROOT
image=ghcr.io/m2lines/ocean-emulator-physicsnemo@sha256:7d78e8fb9592abdf046d88e55004f15cfe34f0c8ee38b17d83e98cc05b6f82c4
nvidia-smi --query-gpu=timestamp,memory.used,memory.total,utilization.gpu --format=csv -l 5 \
  > "$OOB_RUN_ROOT/logs/preflight-gpu-$SLURM_JOB_ID.csv" &
export OOB_GPUS=1 OOB_SUFFIX=${OOB_SUFFIX:--preflight}
srun --kill-on-bad-exit=1 --container-image="$image" --container-mount-home \
  --container-mounts="$OOB_CODE:/oob-code:ro,/projects/ny/lz1955/multiscale:/projects/ny/lz1955/multiscale,/tmp/oob-data:/tmp/oob-data" \
  --export=ALL bash -c '
    set -uo pipefail
    if [[ -z "${OOB_SKIP_TESTS:-}" ]]; then
      cp -r /oob-code /tmp/code && cd /tmp/code
      PYTHONPATH=/tmp/code/src:/tmp/code /workspace/.venv/bin/python -m pytest -q -p no:warnings \
        -p no:cacheprovider -m "not manual and not cuda" tests/test_observation_config.py \
        tests/test_observation_residual.py tests/test_observation_deterministic.py tests/test_observation_pipeline.py 2>&1 | tail -15 \
        || echo "TESTS FAILED"
    fi
    for arm in "$@"; do
      echo "=== $arm $(date -u +%FT%TZ)"
      bash /oob-code/experiments/om4-obs-best/run_arm.sh "$arm" || echo "ARM FAILED: $arm"
    done
  ' _ "$@"
