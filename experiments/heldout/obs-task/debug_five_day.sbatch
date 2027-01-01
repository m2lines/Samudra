#!/bin/bash -l
# SPDX-FileCopyrightText: 2027 Samudra Authors
# SPDX-License-Identifier: Apache-2.0
# Usage: OUT=... PORT_CODE=... sbatch debug_five_day.sbatch
# A preflight of train_obs.py's five-day task on one GPU. First, the port's
# year-long validation scores the reference om4obs main.pt: its EMA weights must
# reproduce the reference's logged score at update 4,000. Then, through the real
# entry point, configs/five-day/debug.yaml (a fork of the reference om4obs run, with
# its Adam moments; OM4 and observed months; replay; two-month chains) for its
# first epoch, then a resume through the second, which crosses into
# post-training. Each epoch ends with a year's validation rollout.
#SBATCH --job-name=obs-port-debug5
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
: "${OUT:?output directory}" "${PORT_CODE:?}"
mkdir -p "$OUT"
image=ghcr.io/m2lines/ocean-emulator-physicsnemo@sha256:7d78e8fb9592abdf046d88e55004f15cfe34f0c8ee38b17d83e98cc05b6f82c4
mounts="$PORT_CODE:/port-code:ro,/projects/ny/lz1955/multiscale:/projects/ny/lz1955/multiscale"
task=/port-code/experiments/heldout/obs-task
port() {
  srun --kill-on-bad-exit=1 --container-image="$image" --container-mount-home \
    --container-mounts="$mounts" env PYTHONUNBUFFERED=1 PYTHONPATH=/port-code/src \
    /workspace/.venv/bin/python "$@"
}
port "$task/check_validation_five_day.py" "$task/configs/five-day/om4obs.yaml" \
  --checkpoint /projects/ny/lz1955/multiscale/amerose/runs/om4-obs-best-20261216/om4obs/saved_nets/main.pt \
  --expected 0.08572320380614237 --out "$OUT/validation.json"
port "$task/train_obs.py" "$task/configs/five-day/debug.yaml" --output-dir "$OUT/run" --epochs 1
port "$task/train_obs.py" "$task/configs/five-day/debug.yaml" --output-dir "$OUT/run" \
  --resume "$OUT/run/checkpoints/ckpt.pt"
