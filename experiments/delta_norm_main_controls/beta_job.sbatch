#!/bin/bash
# SPDX-FileCopyrightText: 2026 Samudra Authors
#
# SPDX-License-Identifier: Apache-2.0
#
# Run samudra.train, samudra.eval or a script in the physicsnemo container on
# one Empire AI Beta node (4 B200), through pyxis. Beta has no apptainer, so
# this replaces scripts/slurm_apptainer_{train,eval}.sbatch there: the image is
# the one Torch's control ran in, and a read-only checkout of the code commit
# is mounted over it at /opt/samudra-code.
#
#   sbatch --account=ny_lz1955_multiscale --partition=beta --qos=standard \
#     --time=HH:MM:SS --job-name=NAME --output=LOGDIR/%x-%j.out \
#     --export=ALL,MODE=train|eval|script|bash,CODE_DIR=...,CONFIG=...,NAME=...,\
#     DATA_ROOT=...,OUTPUT_BASE=...[,CKPT_PATH=...][,SCRIPT=...][,ARGS=...] \
#     beta_job.sbatch
#
# CONFIG is a path inside the container (/opt/samudra-code/experiments/...).
# MODE=script runs the Python SCRIPT, and MODE=bash the bash SCRIPT (paths
# inside the container), with ARGS. Settings may also come from the environment.
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=64
#SBATCH --mem=400G
set -euo pipefail
: "${MODE:?}" "${CODE_DIR:?}"

IMAGE=${IMAGE:-ghcr.io/m2lines/ocean-emulator-physicsnemo:26.05-24092e36cd995d7323a0df9076276a8b3daabcfa}
SCR=/ddn/scratch/nyu/$USER
GPUS=${GPUS:-4}
PY=/workspace/.venv/bin/python

case "$MODE" in
  train)
    : "${CONFIG:?}" "${NAME:?}" "${DATA_ROOT:?}" "${OUTPUT_BASE:?}"
    cmd="$PY -m torch.distributed.run --standalone --nproc_per_node=$GPUS \
      -m samudra.train $CONFIG --experiment.name=$NAME \
      --experiment.data_root=$DATA_ROOT --experiment.base_output_dir=$OUTPUT_BASE \
      --experiment.wandb.mode=${WANDB_MODE:-offline} --backend=nccl ${ARGS:-}"
    ;;
  eval)
    : "${CONFIG:?}" "${NAME:?}" "${DATA_ROOT:?}" "${OUTPUT_BASE:?}" "${CKPT_PATH:?}"
    cmd="$PY -m samudra.eval $CONFIG --ckpt_path=$CKPT_PATH --experiment.name=$NAME \
      --experiment.data_root=$DATA_ROOT --experiment.base_output_dir=$OUTPUT_BASE \
      --experiment.wandb.mode=${WANDB_MODE:-offline} --backend=${BACKEND:-auto} ${ARGS:-}"
    ;;
  script)
    : "${SCRIPT:?}"
    cmd="$PY $SCRIPT ${ARGS:-}"
    ;;
  bash)
    : "${SCRIPT:?}"
    cmd="bash $SCRIPT ${ARGS:-}"
    ;;
  *)
    echo "Unknown MODE=$MODE" >&2
    exit 2
    ;;
esac

echo "Job $SLURM_JOB_ID on $(hostname), $(date -Is)"
echo "Image: $IMAGE"
echo "Code:  $CODE_DIR @ $(git -C "$CODE_DIR" rev-parse HEAD)"
echo "Cmd:   $cmd"
export NCCL_DEBUG=WARN TORCH_NCCL_ASYNC_ERROR_HANDLING=1 OMP_NUM_THREADS=8

srun --container-image="$IMAGE" \
  --container-mounts="$CODE_DIR:/opt/samudra-code:ro,$SCR:$SCR" \
  --container-workdir=/opt/samudra-code \
  bash -lc "
    set -euo pipefail
    export PYTHONNOUSERSITE=1 PYTHONPATH=/opt/samudra-code/src HOME=$SCR WANDB_DIR=$SCR/wandb
    $PY -c 'import pathlib, samudra; p = pathlib.Path(samudra.__file__); assert p.is_relative_to(\"/opt/samudra-code\"), p'
    $cmd
  "
