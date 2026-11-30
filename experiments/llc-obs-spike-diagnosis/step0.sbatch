#!/bin/bash -l
# SPDX-FileCopyrightText: 2026 Samudra Authors
# SPDX-License-Identifier: Apache-2.0
# Usage: SPIKE_RUN_ROOT=... SPIKE_CODE=... sbatch step0.sbatch <script.py> [args...]
# Runs one Step 0 diagnostic from this directory on one GPU slot: Beta has no CPU
# partition, and only the test QOS allows a job under four GPUs (one-hour limit as of 2026-11-30).
# The GPU is unused.
#SBATCH --job-name=spike-step0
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
: "${SPIKE_RUN_ROOT:?}" "${SPIKE_CODE:?Extracted git archive of the replay commit}"
image=ghcr.io/m2lines/ocean-emulator-physicsnemo@sha256:7d78e8fb9592abdf046d88e55004f15cfe34f0c8ee38b17d83e98cc05b6f82c4
srun --kill-on-bad-exit=1 --container-image="$image" --container-mount-home \
  --container-mounts="$SPIKE_CODE:/spike-code:ro,/projects/ny/lz1955/multiscale:/projects/ny/lz1955/multiscale" \
  env PYTHONPATH=/spike-code/src PYTHONUNBUFFERED=1 /workspace/.venv/bin/python \
  "/spike-code/experiments/llc-obs-spike-diagnosis/$1" "${@:2}"
