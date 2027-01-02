#!/bin/bash -l
# SPDX-FileCopyrightText: 2026 Samudra Authors
# SPDX-License-Identifier: Apache-2.0
# Usage: OOB_CODE=... [OOB_SCORER=score_om4.py] sbatch score.sbatch <scorer args...>
# OOB_SCORER defaults to score_obs.py: <checkpoints.txt> <data_root> <output_dir> [first last]
#SBATCH --job-name=oob-score
#SBATCH --account=ny_lz1955_multiscale
#SBATCH --partition=beta_test
#SBATCH --qos=test
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=41
#SBATCH --gres=gpu:1
#SBATCH --mem=240G
#SBATCH --time=01:59:00
set -euo pipefail
: "${OOB_CODE:?}"
unset SLURM_TRES_PER_TASK
image=ghcr.io/m2lines/ocean-emulator-physicsnemo@sha256:7d78e8fb9592abdf046d88e55004f15cfe34f0c8ee38b17d83e98cc05b6f82c4
srun --kill-on-bad-exit=1 --container-image="$image" --container-mount-home \
  --container-mounts="$OOB_CODE:/oob-code:ro,/projects/ny/lz1955/multiscale:/projects/ny/lz1955/multiscale" \
  --export=ALL bash -c 'cd /oob-code && PYTHONPATH=/oob-code/src PYTHONUNBUFFERED=1 \
    /workspace/.venv/bin/python experiments/om4-obs-best/${OOB_SCORER:-score_obs.py} "$@"' _ "$@"
