#!/bin/bash -l
# SPDX-FileCopyrightText: 2026 Samudra Authors
# SPDX-License-Identifier: Apache-2.0
# Usage: MSFT_RUN_ROOT=... MSFT_CODE=... sbatch stage.sbatch <arm> <stage> <base train.yaml> <parent ckpt>
# One fine-tuning stage on four GB200s, as the residual screen.
#SBATCH --job-name=msft-stage
#SBATCH --account=ny_lz1955_multiscale
#SBATCH --partition=beta
#SBATCH --qos=standard
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=144
#SBATCH --gres=gpu:4
#SBATCH --mem=0
#SBATCH --time=12:00:00
set -euo pipefail
: "${MSFT_RUN_ROOT:?}" "${MSFT_CODE:?Extracted git archive of this branch}"
mkdir -p "$MSFT_RUN_ROOT/logs"
scontrol show job "$SLURM_JOB_ID" > "$MSFT_RUN_ROOT/logs/allocation-$SLURM_JOB_ID.txt"
# Beta's allocation can set SLURM_CPUS_PER_TASK and SLURM_TRES_PER_TASK differently,
# which makes srun refuse to start; the allocation's CPU count is the one to keep.
unset SLURM_TRES_PER_TASK
image=ghcr.io/m2lines/ocean-emulator-physicsnemo@sha256:7d78e8fb9592abdf046d88e55004f15cfe34f0c8ee38b17d83e98cc05b6f82c4
srun --kill-on-bad-exit=1 --container-image="$image" --container-mount-home \
  --container-mounts="$MSFT_CODE:/spike-code:ro,/projects/ny/lz1955/multiscale:/projects/ny/lz1955/multiscale" \
  --export=ALL bash /spike-code/experiments/llc-obs-multistep-finetune/run_stage.sh "$@"
