#!/bin/bash
# SPDX-FileCopyrightText: 2026 Samudra Authors
#
# SPDX-License-Identifier: Apache-2.0
#
# Submit train -> eval -> metrics for one long-rollout fine-tune on Torch.
# Adapted from experiments/rollout_error_persistence/submit.sh: the same lab
# allocation (docs/torch.md), code layer, SIF and config snapshot, with these
# differences:
#   - BASE_CKPT, the checkpoint to fine-tune, is required.
#   - 8 GPUs x accumulation 4 at batch 1: #1007's global batch of 32.
#   - No requeue: a fine-tune cannot resume (finetune and preemptible exclude
#     each other), so a requeue would silently restart it from BASE_CKPT.
#   - LAYER_COMMIT (default CODE_COMMIT) picks the code layer. Configs are read
#     from CODE_COMMIT; the two must have the same src/ tree, which is checked.
#   - AFTER=<jobid> holds the train until that job ends (afterany), to chain
#     fine-tunes behind each other's evals on the 8-GPU lab share.
#
#   CODE_COMMIT=<pushed sha on this branch> CFG=rollout_label_finetune/<label> \
#     NAME=<run name> DATA_ROOT=<dir holding OM4*.zarr> BASE_CKPT=<ema_ckpt.pt> \
#     [LAYER_COMMIT=<sha with a built layer>] [AFTER=<jobid>] [HOURS=24] \
#     [PREFLIGHT=1] bash submit.sh
#
# PREFLIGHT=1 runs one debug epoch of the final stage (64 calls) on one GPU,
# to measure peak memory, with no eval or metrics.
#
# Run on the Torch login node with WANDB_API_KEY set (source ~/.bashrc) and
# the harness scripts (scripts/slurm_apptainer_{train,eval}.sbatch) in $HOME.
set -euo pipefail
: "${CODE_COMMIT:?}" "${CFG:?}" "${NAME:?}" "${DATA_ROOT:?}" "${BASE_CKPT:?}" "${WANDB_API_KEY:?}"

U=/scratch/am16581
export SCRATCH_DIR=$U SIF_DIR=$U/.apptainer-images OUTPUT_BASE=$U/runs DATA_ROOT
export APPTAINER_CACHEDIR=$U/apptainer-cache SINGULARITY_CACHEDIR=$U/singularity-cache
export NCCL_P2P_DISABLE=1 TORCH_NCCL_ASYNC_ERROR_HANDLING=1 WANDB_MODE=online
export PATH=/share/apps/apptainer/bin:/opt/slurm/bin:$PATH
export SIF_PATH=${SIF_PATH:-$SIF_DIR/physicsnemo-26.05-24092e36.sif}
LAYER_COMMIT=${LAYER_COMMIT:-$CODE_COMMIT}
export CODE_LAYER=$U/.apptainer-code-layers/samudra-code-$LAYER_COMMIT.img
W="--experiment.wandb.entity=ocean_emulators --experiment.wandb.project=default --experiment.wandb.group=rollout-label-finetune-20261211"
common=(--parsable --account=torch_pr_347_lzanna --nodes=1 --ntasks-per-node=1
  --chdir=$U --kill-on-invalid-dep=yes)

[[ -n "${PREFLIGHT:-}" ]] && NAME=$NAME-preflight
JOBS=$U/agent-logs/$NAME-jobs.tsv
test -e "$CODE_LAYER" && test -e "$SIF_PATH" && test -f "$BASE_CKPT"
test -e "$DATA_ROOT/OM4.zarr" && test -e "$DATA_ROOT/OM4_increment_rms.zarr"
test ! -e "$OUTPUT_BASE/$NAME"

SNAP=$OUTPUT_BASE/_experiments/$NAME
test ! -e "$SNAP"
tmp=$(mktemp -d)
git -C "$tmp" init -q
git -C "$tmp" fetch -q --depth 1 https://github.com/m2lines/Samudra.git "$CODE_COMMIT" "$LAYER_COMMIT"
src_code=$(git -C "$tmp" rev-parse "$CODE_COMMIT:src") src_layer=$(git -C "$tmp" rev-parse "$LAYER_COMMIT:src")
[[ "$src_code" == "$src_layer" ]] || { echo "src/ differs between $CODE_COMMIT and $LAYER_COMMIT" >&2; exit 1; }
mkdir -p "$SNAP"
git -C "$tmp" archive "$CODE_COMMIT" experiments | tar -x -C "$SNAP"
rm -rf "$tmp"
echo "$CODE_COMMIT" > "$SNAP/CODE_COMMIT"
echo "$LAYER_COMMIT" > "$SNAP/LAYER_COMMIT"
echo "$BASE_CKPT" > "$SNAP/BASE_CKPT"
sha256sum "$BASE_CKPT" >> "$SNAP/BASE_CKPT"
(cd "$SNAP" && find experiments -type f -print0 | sort -z | xargs -0 sha256sum > configs.sha256)
CFG_DIR=$SNAP/experiments/$CFG
test -f "$CFG_DIR/train.yaml" && test -f "$CFG_DIR/eval.yaml"
record() { printf '%s\t%s\t%s\n' "$1" "$2" "$3" >> "$JOBS"; echo "$1 $2 $3"; }

GPUS=8 ACCUM=4 hours=${HOURS:-24}
EXTRA="--resume_ckpt_path=$BASE_CKPT"
if [[ -n "${PREFLIGHT:-}" ]]; then
  GPUS=1 hours=1
  # One epoch at 64 calls. (pydantic's CLI reads --step_transition=[] as [''].)
  EXTRA="$EXTRA --debug=true --epochs=1 --steps=[64,64] --step_transition=[2]"
fi
export CONFIG=$CFG_DIR/train.yaml GPUS_PER_NODE=$GPUS REQUEUE_ON_USR1=0
export DATA_CACHE_DIR=$U/.data_cache/$NAME
export ARGS="$W --gradient_accumulation_steps=$ACCUM $EXTRA"
dep=()
[[ -n "${AFTER:-}" ]] && dep=(--dependency="afterany:$AFTER")
pool=(--parsable --account=torch_pr_347_lzanna --partition=rtx6000_lzanna --nodes=1
  --ntasks-per-node=1 --chdir=$U --kill-on-invalid-dep=yes --gres=gpu:rtx6000:$GPUS
  --cpus-per-task=$((16 * GPUS)) --mem=$((175 * GPUS))G)
train=$(NAME=$NAME sbatch "${pool[@]}" "${dep[@]}" --time=$hours:00:00 --no-requeue \
  --job-name="${NAME: -24}" \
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
