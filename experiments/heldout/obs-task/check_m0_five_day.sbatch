#!/bin/bash -l
# SPDX-FileCopyrightText: 2027 Samudra Authors
# SPDX-License-Identifier: Apache-2.0
# Usage: OUT=... REFERENCE_CODE=... PORT_CODE=... CONFIG=... DATA_ROOT=... CHECKPOINT=... sbatch check_m0_five_day.sbatch
# Runs check_m0_five_day.py's two phases on one GPU: the reference under its code (#1086's
# branch), then the port under this branch's. Both are git archives; the container is
# the one the reference's runs used. Beta allows jobs under four GPUs only in the test QOS.
#SBATCH --job-name=obs-port-m0-5d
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
: "${OUT:?output directory}" "${REFERENCE_CODE:?}" "${PORT_CODE:?}" "${CONFIG:?the reference arm config}" "${DATA_ROOT:?the data root its config names}" "${CHECKPOINT:?}"
mkdir -p "$OUT"
image=ghcr.io/m2lines/ocean-emulator-physicsnemo@sha256:7d78e8fb9592abdf046d88e55004f15cfe34f0c8ee38b17d83e98cc05b6f82c4
mounts="$REFERENCE_CODE:/reference-code:ro,$PORT_CODE:/port-code:ro,/projects/ny/lz1955/multiscale:/projects/ny/lz1955/multiscale"
script=/port-code/experiments/heldout/obs-task/check_m0_five_day.py
run() {
  srun --kill-on-bad-exit=1 --container-image="$image" --container-mount-home \
    --container-mounts="$mounts" env PYTHONUNBUFFERED=1 "$@"
}
run env PYTHONPATH=/reference-code/src /workspace/.venv/bin/python "$script" reference \
  --config "$CONFIG" --data-root "$DATA_ROOT" --checkpoint "$CHECKPOINT" --out "$OUT/reference.pt"
run env PYTHONPATH=/port-code/src /workspace/.venv/bin/python "$script" port \
  --reference "$OUT/reference.pt" --out "$OUT/port.json"
