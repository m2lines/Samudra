#!/bin/bash -l
# SPDX-FileCopyrightText: 2026 Samudra Authors
# SPDX-License-Identifier: Apache-2.0
# Usage: SPIKE_CODE=... sbatch rollout_eval.sbatch <config.yaml> <output dir> <checkpoints.txt>
# Thirty-day rollout scores (rollout_eval.py) on four GPUs, one origin shard each.
# checkpoints.txt holds one LABEL=PATH per line. Inference only. Check the code
# path first with step0.sbatch rollout_eval.py ... --check (one GPU, test QOS).
#SBATCH --job-name=rollout-eval
#SBATCH --account=ny_lz1955_multiscale
#SBATCH --partition=beta
#SBATCH --qos=standard
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=144
#SBATCH --gres=gpu:4
#SBATCH --mem=0
#SBATCH --time=06:00:00
set -euo pipefail
: "${SPIKE_CODE:?Extracted git archive of the evaluated commit}"
config=${1:?config} output=${2:?output dir} list=${3:?checkpoints.txt}
mkdir -p "$output/logs"
scontrol show job "$SLURM_JOB_ID" > "$output/logs/allocation-$SLURM_JOB_ID.txt"
cp "$list" "$output/checkpoints.txt"
image=ghcr.io/m2lines/ocean-emulator-physicsnemo@sha256:7d78e8fb9592abdf046d88e55004f15cfe34f0c8ee38b17d83e98cc05b6f82c4
srun --kill-on-bad-exit=1 --container-image="$image" --container-mount-home \
  --container-mounts="$SPIKE_CODE:/spike-code:ro,/projects/ny/lz1955/multiscale:/projects/ny/lz1955/multiscale" \
  bash -c '
    set -euo pipefail
    export PYTHONPATH=/spike-code/src PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1 OMP_NUM_THREADS=16
    mapfile -t checkpoints < <(grep -v "^#" "$3" | sed "/^$/d; s/^/--checkpoint=/")
    for rank in 0 1 2 3; do
      CUDA_VISIBLE_DEVICES=$rank /workspace/.venv/bin/python \
        /spike-code/experiments/llc-obs-spike-diagnosis/rollout_eval.py \
        --config "$1" --output "$2" --shard "$rank/4" "${checkpoints[@]}" \
        > "$2/logs/shard-$rank-$SLURM_JOB_ID.log" 2>&1 &
    done
    status=0
    for job in $(jobs -p); do wait "$job" || status=1; done
    (( status == 0 )) || exit $status
    /workspace/.venv/bin/python /spike-code/experiments/llc-obs-spike-diagnosis/merge_rollouts.py "$2"
  ' _ "$config" "$output" "$output/checkpoints.txt"
