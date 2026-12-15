#!/bin/bash -l
# SPDX-FileCopyrightText: 2026 Samudra Authors
# SPDX-License-Identifier: Apache-2.0
# Usage: MSFT_RUN_ROOT=... MSFT_CODE=... sbatch preflight.sbatch <arm> <stage> <base train.yaml> <parent ckpt>
# One GPU, test QOS (one-hour limit): the related CPU tests, then two updates of the
# given stage with timing, while nvidia-smi samples GPU memory every 5 s.
#SBATCH --job-name=msft-preflight
#SBATCH --account=ny_lz1955_multiscale
#SBATCH --partition=beta_test
#SBATCH --qos=test
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=32
#SBATCH --gres=gpu:1
#SBATCH --mem=240G
#SBATCH --time=00:59:00
set -euo pipefail
: "${MSFT_RUN_ROOT:?}" "${MSFT_CODE:?}"
mkdir -p "$MSFT_RUN_ROOT/logs"
# Beta's allocation can set SLURM_CPUS_PER_TASK and SLURM_TRES_PER_TASK differently,
# which makes srun refuse to start; the allocation's CPU count is the one to keep.
unset SLURM_TRES_PER_TASK
image=ghcr.io/m2lines/ocean-emulator-physicsnemo@sha256:7d78e8fb9592abdf046d88e55004f15cfe34f0c8ee38b17d83e98cc05b6f82c4
nvidia-smi --query-gpu=timestamp,memory.used,memory.total,utilization.gpu --format=csv -l 5 \
  > "$MSFT_RUN_ROOT/logs/preflight-gpu-$SLURM_JOB_ID.csv" &
export MSFT_GPUS=1 MSFT_STOP_AFTER=${MSFT_STOP_AFTER:-2} MSFT_SUFFIX=${MSFT_SUFFIX:--preflight}
srun --kill-on-bad-exit=1 --container-image="$image" --container-mount-home \
  --container-mounts="$MSFT_CODE:/spike-code:ro,/projects/ny/lz1955/multiscale:/projects/ny/lz1955/multiscale" \
  --export=ALL bash -c '
    set -euo pipefail
    cd /spike-code
    if [[ -z "${MSFT_SKIP_TESTS:-}" ]]; then
      cp -r /spike-code /tmp/code && cd /tmp/code
      PYTHONPATH=/tmp/code/src:/tmp/code /workspace/.venv/bin/python -m pytest -q -p no:warnings -p no:cacheprovider \
        tests/test_snapshot_finetune.py tests/test_snapshot_runtime.py tests/test_snapshot_residual.py \
        tests/test_observation_snapshot.py tests/test_observation_config.py || echo "TESTS FAILED"
      cd /spike-code
    fi
    bash experiments/llc-obs-multistep-finetune/run_stage.sh "$@"
  ' _ "$@"
