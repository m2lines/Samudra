#!/bin/bash
# SPDX-FileCopyrightText: 2026 Samudra Authors
#
# SPDX-License-Identifier: Apache-2.0
#
# Run `samudra train` or `samudra eval` with the Otter plugin on an Empire AI
# Beta node, in the project's container through pyxis, with a clean checkout
# of this branch mounted over it. Adapted from
# experiments/lstm-vs-samudra2/beta.sbatch; launch.sh submits it.
#
#   CODE_DIR=... CODE_COMMIT=... MODE=train|eval ARGS="CONFIG OVERRIDES..." \
#   sbatch --account=... --gres=gpu:N ... --export=ALL beta.sbatch
#
# Training runs under torchrun on every GPU the job has. The job refuses a
# checkout with uncommitted changes or at a commit other than CODE_COMMIT, so a
# run's commit is its code.
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=400G
set -euo pipefail
: "${CODE_DIR:?}" "${CODE_COMMIT:?}" "${MODE:?}" "${ARGS:?}"

test "$(git -C "$CODE_DIR" rev-parse HEAD)" = "$CODE_COMMIT"
test -z "$(git -C "$CODE_DIR" status --porcelain)"

IMAGE=${IMAGE:-ghcr.io/m2lines/ocean-emulator-physicsnemo:26.05-arm64-24092e36cd995d7323a0df9076276a8b3daabcfa}
SCR=/ddn/scratch/nyu/$USER
PY=/workspace/.venv/bin/python
GPUS=$(nvidia-smi -L 2>/dev/null | wc -l || echo 0)

case $MODE in
  train) cmd="$PY -m torch.distributed.run --standalone --nproc_per_node=$GPUS -m samudra.train $ARGS" ;;
  eval) cmd="$PY -m samudra.eval $ARGS" ;;
  *) echo "unknown MODE $MODE" >&2; exit 2 ;;
esac

echo "Job $SLURM_JOB_ID on $(hostname), $(date -Is), $GPUS GPUs"
echo "Image: $IMAGE"
echo "Code:  $CODE_DIR @ $CODE_COMMIT"
echo "Cmd:   $cmd"
unset SLURM_TRES_PER_TASK
export NCCL_DEBUG=WARN TORCH_NCCL_ASYNC_ERROR_HANDLING=1 OMP_NUM_THREADS=8

srun --container-image="$IMAGE" \
  --container-mounts="$CODE_DIR:/opt/samudra-code:ro,$SCR:$SCR" \
  --container-workdir=/opt/samudra-code/experiments/otter \
  bash -lc "
    set -euo pipefail
    export PYTHONNOUSERSITE=1 PYTHONPATH=/opt/samudra-code/src:/opt/samudra-code/experiments/otter \
      HOME=$SCR WANDB_DIR=$SCR/wandb CODE_COMMIT=$CODE_COMMIT
    $PY -c 'import pathlib, samudra; p = pathlib.Path(samudra.__file__); assert p.is_relative_to(\"/opt/samudra-code\"), p'
    $cmd
  "
