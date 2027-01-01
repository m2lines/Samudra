#!/bin/bash -l
# SPDX-FileCopyrightText: 2027 Samudra Authors
# SPDX-License-Identifier: Apache-2.0
# Usage: M0_ROOT=... REFERENCE_CODE=... PORT_CODE=... RUN=... CHECKPOINT=... sbatch check_m0.sbatch
# Runs check_m0.py's two phases on one GPU: the reference under #1037's code, then the
# port under this branch's. Both are git archives; the container is the one #1037's
# replays ran in. Beta allows jobs under four GPUs only in the test QOS.
#SBATCH --job-name=obs-port-m0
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
: "${M0_ROOT:?}" "${REFERENCE_CODE:?}" "${PORT_CODE:?}" "${RUN:?run directory with config.yaml}" "${CHECKPOINT:?}"
image=ghcr.io/m2lines/ocean-emulator-physicsnemo@sha256:7d78e8fb9592abdf046d88e55004f15cfe34f0c8ee38b17d83e98cc05b6f82c4
mounts="$REFERENCE_CODE:/reference-code:ro,$PORT_CODE:/port-code:ro,/projects/ny/lz1955/multiscale:/projects/ny/lz1955/multiscale"
script=/port-code/experiments/heldout/obs-task/check_m0.py
run() {
  srun --kill-on-bad-exit=1 --container-image="$image" --container-mount-home \
    --container-mounts="$mounts" env PYTHONUNBUFFERED=1 "$@"
}
run env PYTHONPATH=/reference-code/src /workspace/.venv/bin/python "$script" reference \
  --config "$RUN/config.yaml" --checkpoint "$CHECKPOINT" --out "$M0_ROOT/reference.pt"
run env PYTHONPATH=/port-code/src /workspace/.venv/bin/python "$script" port \
  --reference "$M0_ROOT/reference.pt" --out "$M0_ROOT/port.json"
