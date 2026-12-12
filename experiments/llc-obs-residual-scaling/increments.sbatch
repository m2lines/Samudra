#!/bin/bash -l
# SPDX-FileCopyrightText: 2026 Samudra Authors
# SPDX-License-Identifier: Apache-2.0
# Usage: SCREEN_CODE=... SCREEN_RUN_ROOT=... sbatch increments.sbatch <output.npz> [--ssh observations]
# Writes an increment RMS (snapshot_increments) from the six-hour recipe; about 10 minutes.
#SBATCH --job-name=increments
#SBATCH --account=ny_lz1955_multiscale
#SBATCH --partition=beta
#SBATCH --qos=standard
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=144
#SBATCH --gres=gpu:4
#SBATCH --mem=0
#SBATCH --time=01:00:00
set -euo pipefail
: "${SCREEN_RUN_ROOT:?}" "${SCREEN_CODE:?Extracted git archive of this branch}"
mkdir -p "$SCREEN_RUN_ROOT/logs"
scontrol show job "$SLURM_JOB_ID" > "$SCREEN_RUN_ROOT/logs/allocation-$SLURM_JOB_ID.txt"
image=ghcr.io/m2lines/ocean-emulator-physicsnemo@sha256:7d78e8fb9592abdf046d88e55004f15cfe34f0c8ee38b17d83e98cc05b6f82c4
srun --kill-on-bad-exit=1 --container-image="$image" --container-mount-home \
  --container-mounts="$SCREEN_CODE:/spike-code:ro,/projects/ny/lz1955/multiscale:/projects/ny/lz1955/multiscale" \
  env PYTHONPATH=/spike-code/src PYTHONUNBUFFERED=1 /workspace/.venv/bin/python -m samudra.observations.snapshot_increments \
  /spike-code/experiments/llc-observation-six-hour/long-mixed.yaml "$@"
