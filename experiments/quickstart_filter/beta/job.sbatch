#!/bin/bash
# SPDX-FileCopyrightText: 2026 Samudra Authors
#
# SPDX-License-Identifier: Apache-2.0
#
# One Empire AI Beta node: run_many.sh in the physicsnemo container, with a
# clean checkout of CODE_COMMIT mounted at /opt/samudra-code. Arguments are
# passed to run_many.sh after the log directory.
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=400G
set -euo pipefail
: "${CODE_DIR:?}" "${CODE_COMMIT:?}" "${LOGDIR:?}"
test "$(git -C "$CODE_DIR" rev-parse HEAD)" = "$CODE_COMMIT"
test -z "$(git -C "$CODE_DIR" status --porcelain)"
IMAGE=${IMAGE:-ghcr.io/m2lines/ocean-emulator-physicsnemo:26.05-arm64-24092e36cd995d7323a0df9076276a8b3daabcfa}
SCR=/ddn/scratch/nyu/$USER
echo "Job $SLURM_JOB_ID on $(hostname), $(date -Is); code $CODE_COMMIT; image $IMAGE"
unset SLURM_TRES_PER_TASK
srun --container-image="$IMAGE" --container-mounts="$CODE_DIR:/opt/samudra-code:ro,$SCR:$SCR" \
  --container-workdir=/opt/samudra-code \
  --export=ALL,PYTHONNOUSERSITE=1,PYTHONPATH=/opt/samudra-code/src,HOME=$SCR,OMP_NUM_THREADS=8,CODE_COMMIT=$CODE_COMMIT \
  bash /opt/samudra-code/experiments/quickstart_filter/beta/run_many.sh "$LOGDIR" "$@"
