#!/bin/bash -l
# SPDX-FileCopyrightText: 2027 Samudra Authors
# SPDX-License-Identifier: Apache-2.0
# Usage: OUT=... PORT_CODE=... REFERENCE_CODE=... sbatch debug.sbatch
# A preflight of train_obs.py on one GPU, through its real entry point:
# 1. configs/six-hour/debug.yaml for two of its three epochs (from the base run's
#    averaged weights, with replay and validation);
# 2. a resume from that run's checkpoint through the last epoch, which crosses
#    into post-training;
# 3. export_reference.py, then the reference's rollout_eval.py scoring the export
#    over two days from two origins per source, as it scores #1179's checkpoints.
#SBATCH --job-name=obs-port-debug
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
: "${OUT:?output directory}" "${PORT_CODE:?}" "${REFERENCE_CODE:?}"
mkdir -p "$OUT"
image=ghcr.io/m2lines/ocean-emulator-physicsnemo@sha256:7d78e8fb9592abdf046d88e55004f15cfe34f0c8ee38b17d83e98cc05b6f82c4
mounts="$REFERENCE_CODE:/reference-code:ro,$PORT_CODE:/port-code:ro,/projects/ny/lz1955/multiscale:/projects/ny/lz1955/multiscale"
task=/port-code/experiments/heldout/obs-task
base=/projects/ny/lz1955/multiscale/amerose/runs/residual-screen-20261212/mixed-residual-state-replay
run() {
  srun --kill-on-bad-exit=1 --container-image="$image" --container-mount-home \
    --container-mounts="$mounts" env PYTHONUNBUFFERED=1 "$@"
}
port() { run env PYTHONPATH=/port-code/src /workspace/.venv/bin/python "$@"; }
port "$task/train_obs.py" "$task/configs/six-hour/debug.yaml" --output-dir "$OUT/run" --epochs 2
port "$task/train_obs.py" "$task/configs/six-hour/debug.yaml" --output-dir "$OUT/run" \
  --resume "$OUT/run/checkpoints/ckpt.pt"
port "$task/export_reference.py" --checkpoint "$OUT/run/checkpoints/ckpt.pt" \
  --template "$base/saved_nets/main-3000.pt" --out "$OUT/reference-format.pt" --in-post-training
run env PYTHONPATH=/reference-code/src /workspace/.venv/bin/python \
  /reference-code/experiments/llc-obs-spike-diagnosis/rollout_eval.py \
  --config "$base/train.yaml" --checkpoint "port=$OUT/reference-format.pt" \
  --output "$OUT/rollouts" --days 2 --obs-origins 2 --llc-origins 2
