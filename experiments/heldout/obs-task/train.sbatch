#!/bin/bash -l
# SPDX-FileCopyrightText: 2027 Samudra Authors
# SPDX-License-Identifier: Apache-2.0
# Usage: CONFIG=configs/five-day/om4obs-ft.yaml OUT=... PORT_CODE=... sbatch train.sbatch [train_obs.py args]
# One train_obs.py run on four B200s with DDP, as the references ran (8 examples
# per update in all, two per rank). CONFIG is relative to this directory.
# Resubmitting with the same OUT resumes its checkpoints/ckpt.pt.
#SBATCH --job-name=obs-port-train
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
: "${CONFIG:?config, relative to experiments/heldout/obs-task}" "${OUT:?output directory}" "${PORT_CODE:?}"
mkdir -p "$OUT"
scontrol show job "$SLURM_JOB_ID" > "$OUT/allocation-$SLURM_JOB_ID.txt"
# Beta can set SLURM_CPUS_PER_TASK and SLURM_TRES_PER_TASK inconsistently; srun then refuses.
unset SLURM_TRES_PER_TASK
resume=()
if [[ -f "$OUT/run/checkpoints/ckpt.pt" ]]; then
  resume=(--resume "$OUT/run/checkpoints/ckpt.pt")
fi
image=ghcr.io/m2lines/ocean-emulator-physicsnemo@sha256:7d78e8fb9592abdf046d88e55004f15cfe34f0c8ee38b17d83e98cc05b6f82c4
task=/port-code/experiments/heldout/obs-task
srun --kill-on-bad-exit=1 --container-image="$image" --container-mount-home \
  --container-mounts="$PORT_CODE:/port-code:ro,/projects/ny/lz1955/multiscale:/projects/ny/lz1955/multiscale" \
  env PYTHONPATH=/port-code/src PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1 OMP_NUM_THREADS=8 \
  /workspace/.venv/bin/python -m torch.distributed.run --standalone --nproc_per_node="${GPUS:-4}" \
  "$task/train_obs.py" "$task/$CONFIG" --output-dir "$OUT/run" "${resume[@]}" "$@"
