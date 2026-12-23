#!/bin/bash
# SPDX-FileCopyrightText: 2026 Samudra Authors
#
# SPDX-License-Identifier: Apache-2.0
#
# Run one of this experiment's scripts on an Empire AI Beta node, in the
# project's container through pyxis, with a clean checkout of the experiment
# branch mounted over it. Adapted from #1065's beta_job.sbatch.
#
#   CODE_DIR=... CODE_COMMIT=... SCRIPT=memory.py ARGS="train --stage base --arm mem ..." \
#   sbatch --account=ny_lz1955_multiscale --partition=beta --qos=standard \
#     --gres=gpu:N --time=HH:MM:SS --job-name=NAME --output=LOGDIR/%x-%j.out \
#     --export=ALL beta.sbatch
#
# Pass the variables through the environment, not in --export's list: Slurm
# splits that list on commas, which would cut ARGS at a list override such as
# --experiment.wandb.tags=[mem,base].
#
# The standard QOS needs N >= 4 (a whole node); for one GPU, use
# --partition=beta_test --qos=test, as smoke.sh does.
#
# A `train` command runs under torchrun on every GPU the job has; anything else
# runs as one process. SCRIPT is relative to this folder, or "-m MODULE" for a
# library module such as samudra.metrics.scorecard. The job refuses a
# checkout with uncommitted changes, or one at a commit other than CODE_COMMIT,
# so a run's commit is its code.
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=400G
set -euo pipefail
: "${CODE_DIR:?}" "${CODE_COMMIT:?}" "${SCRIPT:?}" "${ARGS:?}"

test "$(git -C "$CODE_DIR" rev-parse HEAD)" = "$CODE_COMMIT"
test -z "$(git -C "$CODE_DIR" status --porcelain)"

IMAGE=${IMAGE:-ghcr.io/m2lines/ocean-emulator-physicsnemo:26.05-arm64-24092e36cd995d7323a0df9076276a8b3daabcfa}
# Beta is arm64, and pyxis gets 404 for the multi-arch tag; use the -arm64- one.
SCR=/ddn/scratch/nyu/$USER
PY=/workspace/.venv/bin/python
EXP=/opt/samudra-code/experiments/lstm-vs-samudra2
GPUS=$(nvidia-smi -L 2>/dev/null | wc -l || echo 0)

if [[ $SCRIPT == -m\ * ]]; then  # a library module, e.g. SCRIPT="-m samudra.metrics.scorecard"
  cmd="$PY $SCRIPT $ARGS"
elif [[ $ARGS == train* ]]; then
  cmd="$PY -m torch.distributed.run --standalone --nproc_per_node=$GPUS $EXP/$SCRIPT $ARGS --backend=nccl"
else
  cmd="$PY $EXP/$SCRIPT $ARGS"
fi

echo "Job $SLURM_JOB_ID on $(hostname), $(date -Is), $GPUS GPUs"
echo "Image: $IMAGE"
echo "Code:  $CODE_DIR @ $CODE_COMMIT"
echo "Cmd:   $cmd"
# Beta's Slurm sets this per job, and srun then rejects its own task layout.
unset SLURM_TRES_PER_TASK
export NCCL_DEBUG=WARN TORCH_NCCL_ASYNC_ERROR_HANDLING=1 OMP_NUM_THREADS=8

srun --container-image="$IMAGE" \
  --container-mounts="$CODE_DIR:/opt/samudra-code:ro,$SCR:$SCR" \
  --container-workdir=/opt/samudra-code \
  bash -lc "
    set -euo pipefail
    export PYTHONNOUSERSITE=1 PYTHONPATH=/opt/samudra-code/src HOME=$SCR \
      WANDB_DIR=$SCR/wandb CODE_COMMIT=$CODE_COMMIT
    $PY -c 'import pathlib, samudra; p = pathlib.Path(samudra.__file__); assert p.is_relative_to(\"/opt/samudra-code\"), p'
    $cmd
  "
