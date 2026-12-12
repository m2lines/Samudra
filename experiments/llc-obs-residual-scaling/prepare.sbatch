#!/bin/bash -l
# SPDX-FileCopyrightText: 2026 Samudra Authors
# SPDX-License-Identifier: Apache-2.0
# Usage: SCREEN_RUN_ROOT=... SCREEN_CODE=... MAIN_CODE=... SCREEN_INCREMENT_RMS=... REFIT_OBS=... REFIT_OM4=... sbatch prepare.sbatch
# The increment RMS, a 100-update preflight and the observation refit (prepare.sh).
#SBATCH --job-name=screen-prepare
#SBATCH --account=ny_lz1955_multiscale
#SBATCH --partition=beta
#SBATCH --qos=standard
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=144
#SBATCH --gres=gpu:4
#SBATCH --mem=0
#SBATCH --time=02:00:00
set -euo pipefail
: "${SCREEN_RUN_ROOT:?}" "${SCREEN_CODE:?Extracted git archive of this branch}" "${SCREEN_INCREMENT_RMS:?}"
mkdir -p "$SCREEN_RUN_ROOT/logs"
scontrol show job "$SLURM_JOB_ID" > "$SCREEN_RUN_ROOT/logs/allocation-$SLURM_JOB_ID.txt"
image=ghcr.io/m2lines/ocean-emulator-physicsnemo@sha256:7d78e8fb9592abdf046d88e55004f15cfe34f0c8ee38b17d83e98cc05b6f82c4
srun --kill-on-bad-exit=1 --container-image="$image" --container-mount-home \
  --container-mounts="$SCREEN_CODE:/spike-code:ro,$MAIN_CODE:/main-code:ro,/projects/ny/lz1955/multiscale:/projects/ny/lz1955/multiscale" \
  bash /spike-code/experiments/llc-obs-residual-scaling/prepare.sh
