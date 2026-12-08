#!/bin/bash
# SPDX-FileCopyrightText: 2026 Samudra Authors
#
# SPDX-License-Identifier: Apache-2.0
#
# Submit train -> eval -> metrics for one rollout-label run on Torch. Adapted
# from experiments/delta_norm_main_controls/submit.sh: its own W&B group, and
# the lab allocation from docs/torch.md. GPUs, accumulation and batch match the
# #1065 control.
# Adapted from the November Δ-norm harness (experiments/normalized_delta_2in1out
# on experiment/normalized-delta-2in1out): same pool, GPU and accumulation
# shape, so global and per-GPU BatchNorm batches match #984.
#
#   CODE_COMMIT=<pushed sha on this branch> CFG=<dir under experiments/> \
#     NAME=<run name> DATA_ROOT=<dir holding OM4*.zarr> \
#     [GPUS=4 ACCUM=2] [EXTRA_ARGS=...] [PREFLIGHT=1] bash submit.sh
#
# PREFLIGHT=1 runs one debug epoch on one GPU through the same harness, with no
# eval or metrics, and writes to <NAME>-preflight.
#
# Run on the Torch login node with WANDB_API_KEY set (source ~/.bashrc) and
# the harness scripts (scripts/slurm_apptainer_{train,eval}.sbatch) in $HOME.
# Code layers carry only src/, so experiments/ at CODE_COMMIT is snapshotted
# under $OUTPUT_BASE/_experiments/$NAME/ and configs are read from there.
set -euo pipefail
: "${CODE_COMMIT:?}" "${CFG:?}" "${NAME:?}" "${DATA_ROOT:?}" "${WANDB_API_KEY:?}"

U=/scratch/am16581
export SCRATCH_DIR=$U SIF_DIR=$U/.apptainer-images OUTPUT_BASE=$U/runs DATA_ROOT
export APPTAINER_CACHEDIR=$U/apptainer-cache SINGULARITY_CACHEDIR=$U/singularity-cache
export NCCL_P2P_DISABLE=1 TORCH_NCCL_ASYNC_ERROR_HANDLING=1 WANDB_MODE=online
export PATH=/share/apps/apptainer/bin:/opt/slurm/bin:$PATH
# main @ 24092e36: the newest dependency set; the code layer must match it.
export SIF_PATH=${SIF_PATH:-$SIF_DIR/physicsnemo-26.05-24092e36.sif}
export CODE_LAYER=$U/.apptainer-code-layers/samudra-code-$CODE_COMMIT.img
W="--experiment.wandb.entity=ocean_emulators --experiment.wandb.project=default --experiment.wandb.group=rollout-error-persistence-20261208"
common=(--parsable --account=torch_pr_347_lzanna --nodes=1 --ntasks-per-node=1
  --chdir=$U --kill-on-invalid-dep=yes)

[[ -n "${PREFLIGHT:-}" ]] && NAME=$NAME-preflight
JOBS=$U/agent-logs/$NAME-jobs.tsv
test -e "$CODE_LAYER" && test -e "$SIF_PATH"
test -e "$DATA_ROOT/OM4.zarr" && test -e "$DATA_ROOT/OM4_increment_rms.zarr"
test ! -e "$OUTPUT_BASE/$NAME"

SNAP=$OUTPUT_BASE/_experiments/$NAME
test ! -e "$SNAP"
tmp=$(mktemp -d)
git -C "$tmp" init -q
git -C "$tmp" fetch -q --depth 1 https://github.com/m2lines/Samudra.git "$CODE_COMMIT"
mkdir -p "$SNAP"
git -C "$tmp" archive FETCH_HEAD experiments | tar -x -C "$SNAP"
rm -rf "$tmp"
echo "$CODE_COMMIT" > "$SNAP/CODE_COMMIT"
(cd "$SNAP" && find experiments -type f -print0 | sort -z | xargs -0 sha256sum > configs.sha256)
CFG_DIR=$SNAP/experiments/$CFG
test -f "$CFG_DIR/train.yaml" && test -f "$CFG_DIR/eval.yaml"
record() { printf '%s\t%s\t%s\n' "$1" "$2" "$3" >> "$JOBS"; echo "$1 $2 $3"; }

GPUS=${GPUS:-4} ACCUM=${ACCUM:-2}
hours=${HOURS:-24}
if [[ -n "${PREFLIGHT:-}" ]]; then
  GPUS=1 hours=1
  EXTRA_ARGS="--debug=true --epochs=1 ${EXTRA_ARGS:-}"
else
  test $((GPUS * ACCUM)) -eq 8
fi
export CONFIG=$CFG_DIR/train.yaml GPUS_PER_NODE=$GPUS REQUEUE_ON_USR1=1
export DATA_CACHE_DIR=$U/.data_cache/$NAME
export ARGS="$W --gradient_accumulation_steps=$ACCUM ${EXTRA_ARGS:-}"
# docs/torch.md: the lab allocation, sized at 16 CPUs and 175G per GPU. (The
# #1065 control ran on the torch_pr_500 pool at 8 CPUs and 64G per GPU; the
# account and CPU/memory shape do not change the numerics.)
pool=(--parsable --account=torch_pr_347_lzanna --partition=rtx6000_lzanna --nodes=1
  --ntasks-per-node=1 --chdir=$U --kill-on-invalid-dep=yes --gres=gpu:rtx6000:$GPUS
  --cpus-per-task=$((16 * GPUS)) --mem=$((175 * GPUS))G)
train=$(NAME=$NAME sbatch "${pool[@]}" --time=$hours:00:00 \
  --requeue --signal=B:USR1@300 --job-name="${NAME: -24}" \
  --output="$U/agent-logs/$NAME-train-%j.out" --error="$U/agent-logs/$NAME-train-%j.err" \
  ~/slurm_apptainer_train.sbatch)
record train "$train" "$NAME"
[[ -n "${PREFLIGHT:-}" ]] && exit 0

unset GPUS_PER_NODE REQUEUE_ON_USR1
export CONFIG=$CFG_DIR/eval.yaml TARGET_CHECKPOINT=$NAME/saved_nets/ema_ckpt.pt ARGS="$W"
eval_job=$(NAME=$NAME-eval sbatch "${common[@]}" --partition=rtx6000_lzanna \
  --cpus-per-task=16 --mem=175G --gres=gpu:rtx6000:1 --time=${EVAL_HOURS:-4}:00:00 \
  --dependency="afterok:$train" --job-name=eval-"${NAME: -19}" \
  --output="$U/agent-logs/$NAME-eval-%j.out" --error="$U/agent-logs/$NAME-eval-%j.err" \
  ~/slurm_apptainer_eval.sbatch)
record eval "$eval_job" "$NAME-eval"

metrics=$(sbatch "${common[@]}" --partition=cs --cpus-per-task=16 --mem=128G --time=12:00:00 \
  --job-name=metrics-"${NAME: -16}" --dependency="afterok:$eval_job" \
  --output="$U/agent-logs/$NAME-metrics-%j.out" \
  --wrap "set -euo pipefail; export PATH=$PATH; \
    export APPTAINERENV_PYTHONPATH=/opt/samudra-code/src APPTAINERENV_MPLBACKEND=Agg \
      APPTAINERENV_PYTHONUNBUFFERED=1; \
    apptainer exec --overlay $CODE_LAYER:ro --bind $U:$U --pwd /opt/samudra-code $SIF_PATH \
      /workspace/.venv/bin/python -m samudra.metrics $CFG_DIR/eval.yaml \
      --experiment.name=$NAME-eval --experiment.data_root=$DATA_ROOT \
      --experiment.base_output_dir=$OUTPUT_BASE --experiment.wandb.mode=disabled")
record metrics "$metrics" "$NAME-eval"
