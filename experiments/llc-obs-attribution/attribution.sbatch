#!/bin/bash -l
# SPDX-FileCopyrightText: 2026 Samudra Authors
# SPDX-License-Identifier: Apache-2.0
# Usage: ATTR_CODE=... sbatch attribution.sbatch <config.yaml> <output dir> <checkpoints.txt> <increment_rms.npz>
# rollout_attribution.py on four GPUs, one origin shard each, then a merge.
#SBATCH --job-name=rollout-attribution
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
: "${ATTR_CODE:?Extracted git archive of the evaluated commit}"
config=${1:?config} output=${2:?output dir} list=${3:?checkpoints.txt} scale=${4:?increment_rms.npz}
mkdir -p "$output/logs"
scontrol show job "$SLURM_JOB_ID" > "$output/logs/allocation-$SLURM_JOB_ID.txt"
cp "$list" "$output/checkpoints.txt"
unset SLURM_TRES_PER_TASK
image=ghcr.io/m2lines/ocean-emulator-physicsnemo@sha256:7d78e8fb9592abdf046d88e55004f15cfe34f0c8ee38b17d83e98cc05b6f82c4
srun --kill-on-bad-exit=1 --container-image="$image" --container-mount-home \
  --container-mounts="$ATTR_CODE:/spike-code:ro,/projects/ny/lz1955/multiscale:/projects/ny/lz1955/multiscale" \
  bash -c '
    set -euo pipefail
    export PYTHONPATH=/spike-code/src PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1 OMP_NUM_THREADS=16
    mapfile -t checkpoints < <(grep -v "^#" "$3" | sed "/^$/d; s/^/--checkpoint=/")
    for rank in 0 1 2 3; do
      CUDA_VISIBLE_DEVICES=$rank /workspace/.venv/bin/python \
        /spike-code/experiments/llc-obs-attribution/rollout_attribution.py \
        --config "$1" --output "$2" --noise-scale "$4" --shard "$rank/4" "${checkpoints[@]}" \
        > "$2/logs/shard-$rank-$SLURM_JOB_ID.log" 2>&1 &
    done
    status=0
    for job in $(jobs -p); do wait "$job" || status=1; done
    (( status == 0 )) || exit $status
    /workspace/.venv/bin/python -c "
import sys, pandas as pd, pathlib
folder = pathlib.Path(sys.argv[1])
parts = sorted(folder.glob(\"daily-part-*.parquet\"))
if len(parts) != 4: raise SystemExit(f\"expected 4 shards, found {len(parts)}\")
pd.concat(map(pd.read_parquet, parts)).to_parquet(folder / \"rollout_daily.parquet\")
" "$2"
  ' _ "$config" "$output" "$output/checkpoints.txt" "$scale"
