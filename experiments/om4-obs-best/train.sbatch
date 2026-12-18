#!/bin/bash -l
# SPDX-FileCopyrightText: 2026 Samudra Authors
# SPDX-License-Identifier: Apache-2.0
# Usage: OOB_RUN_ROOT=... OOB_DATA_ROOT=... OOB_CODE=... sbatch train.sbatch <arm> [fork ckpt]
# One arm on four B200s with DDP (two examples per rank per update).
#SBATCH --job-name=oob-train
#SBATCH --account=ny_lz1955_multiscale
#SBATCH --partition=beta
#SBATCH --qos=standard
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=144
#SBATCH --gres=gpu:4
#SBATCH --mem=0
#SBATCH --time=16:00:00
set -euo pipefail
: "${OOB_RUN_ROOT:?}" "${OOB_DATA_ROOT:?}" "${OOB_CODE:?Extracted git archive of this branch}"
mkdir -p "$OOB_RUN_ROOT/logs"
scontrol show job "$SLURM_JOB_ID" > "$OOB_RUN_ROOT/logs/allocation-$SLURM_JOB_ID.txt"
# Beta can set SLURM_CPUS_PER_TASK and SLURM_TRES_PER_TASK inconsistently; srun then refuses.
unset SLURM_TRES_PER_TASK
started=$(date +%s)
OOB_DATA_ROOT=$(bash "$OOB_CODE/experiments/om4-obs-best/stage_data.sh" "$OOB_DATA_ROOT")
echo "Staged OM4 to $OOB_DATA_ROOT in $(( $(date +%s) - started )) s"
export OOB_DATA_ROOT
image=ghcr.io/m2lines/ocean-emulator-physicsnemo@sha256:7d78e8fb9592abdf046d88e55004f15cfe34f0c8ee38b17d83e98cc05b6f82c4
srun --kill-on-bad-exit=1 --container-image="$image" --container-mount-home \
  --container-mounts="$OOB_CODE:/oob-code:ro,/projects/ny/lz1955/multiscale:/projects/ny/lz1955/multiscale,/tmp/oob-data:/tmp/oob-data" \
  --export=ALL bash /oob-code/experiments/om4-obs-best/run_arm.sh "$@"
