#!/bin/bash -l
# SPDX-FileCopyrightText: 2027 Samudra Authors
# SPDX-License-Identifier: Apache-2.0
# Usage: OUT=... PORT_CODE=... SCORE_CODE=... sbatch debug_five_day.sbatch
# A preflight of train_obs.py's five-day task on one GPU. First, the port's
# year-long validation scores the reference om4obs main.pt: its EMA weights must
# reproduce the reference's logged score at update 4,000. Then, through the real
# entry point, configs/five-day/debug.yaml (a fork of the reference om4obs run, with
# its Adam moments; OM4 and observed months; replay; two-month chains) for its
# first epoch, then a resume through the second, which crosses into
# post-training. Each epoch ends with a year's validation rollout (and the
# diagnostic years). Last, the run is exported in the reference's layout and
# the reference's score_obs.py (SCORE_CODE: the om4-obs-best branch) scores it
# and the reference from the first two test origins (2015-01 and 2015-02), on the
# CPU: the scorer moves its data to a visible GPU, then reads it with numpy.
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
: "${OUT:?output directory}" "${PORT_CODE:?}" "${SCORE_CODE:?}"
mkdir -p "$OUT"
image=ghcr.io/m2lines/ocean-emulator-physicsnemo@sha256:7d78e8fb9592abdf046d88e55004f15cfe34f0c8ee38b17d83e98cc05b6f82c4
mounts="$PORT_CODE:/port-code:ro,$SCORE_CODE:/score-code:ro,/projects/ny/lz1955/multiscale:/projects/ny/lz1955/multiscale"
reference=/projects/ny/lz1955/multiscale/amerose/runs/om4-obs-best-20261216/om4obs/saved_nets/main.pt
task=/port-code/experiments/heldout/obs-task
port() {
  srun --kill-on-bad-exit=1 --container-image="$image" --container-mount-home \
    --container-mounts="$mounts" env PYTHONUNBUFFERED=1 PYTHONPATH=/port-code/src \
    /workspace/.venv/bin/python "$@"
}
port "$task/check_validation_five_day.py" "$task/configs/five-day/om4obs.yaml" \
  --checkpoint "$reference" \
  --expected 0.08572320380614237 --out "$OUT/validation.json"
port "$task/train_obs.py" "$task/configs/five-day/debug.yaml" --output-dir "$OUT/run" --epochs 1
port "$task/train_obs.py" "$task/configs/five-day/debug.yaml" --output-dir "$OUT/run" \
  --resume "$OUT/run/checkpoints/ckpt.pt"
port "$task/export_reference.py" --checkpoint "$OUT/run/checkpoints/ckpt.pt" \
  --template "$reference" --run-dir "$OUT/export"
printf 'reference=%s\nport=%s\n' "$reference" "$OUT/export/saved_nets/endpoint.pt" \
  > "$OUT/checkpoints.txt"
srun --kill-on-bad-exit=1 --container-image="$image" --container-mount-home \
  --container-mounts="$mounts" bash -c 'cd /score-code && PYTHONPATH=/score-code/src \
    CUDA_VISIBLE_DEVICES= PYTHONUNBUFFERED=1 \
    /workspace/.venv/bin/python experiments/om4-obs-best/score_obs.py "$@"' _ \
  "$OUT/checkpoints.txt" /projects/ny/lz1955/multiscale/amerose/data/obs-v2026-09 "$OUT/scores" 2015-01 2015-02
