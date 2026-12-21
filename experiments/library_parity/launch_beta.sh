#!/bin/bash
# SPDX-FileCopyrightText: 2026 Samudra Authors
#
# SPDX-License-Identifier: Apache-2.0
#
# Library parity on Empire AI Beta: train the samudra_om4_v2 preset to completion with main's
# code and with the library stack's, then evaluate each over 2014-2022.
#
#   launch_beta.sh LIB_SHA MAIN_SHA preflight|full [PREFIX]
#   launch_beta.sh LIB_SHA MAIN_SHA preflight-eval main|library AFTER_JOB [PREFIX]
#
# preflight: one debug epoch on one GPU with each codebase (beta_test), then a debug eval of
#   each preflight checkpoint. beta_test takes three jobs per user, so preflight-eval submits
#   one preflight's eval on its own, after job AFTER_JOB.
# full, on one 4-B200 node each:
#   main-s15            main, seed 15
#   library-s15         the library, seed 15
#   main-s16            main, seed 16: how far two seeds of the same code differ
#   library-s15-resumed the library, seed 15, stopped by its time limit partway and resumed
#                       by a second job (preemptible), as a preempted run would be
#   and an eval of each run's EMA checkpoint, on a whole node (the standard QOS's minimum).
# Rerunning full submits only the jobs missing from the job list.
# Run from a clean checkout of LIB_SHA on Beta scratch, with main's checkout at MAIN_SHA beside it.
set -euo pipefail
export PATH=/cm/local/apps/slurm/current/bin:$PATH
SCR=/ddn/scratch/nyu/$USER
LIB_SHA=$1 MAIN_SHA=$2 PHASE=$3
if [[ $PHASE == preflight-eval ]]; then
  WHICH=$4 AFTER=$5 P=${6:-2026-12-21-library-parity}
else
  P=${4:-2026-12-21-library-parity}
fi
LIB_CODE=$SCR/code/samudra-${LIB_SHA:0:9} MAIN_CODE=$SCR/code/samudra-${MAIN_SHA:0:9}
for d in "$LIB_CODE:$LIB_SHA" "$MAIN_CODE:$MAIN_SHA"; do
  [[ $(git -C "${d%%:*}" rev-parse HEAD) == "${d#*:}" ]]
  test -z "$(git -C "${d%%:*}" status --porcelain)"
done
LOGS=$SCR/agent-logs RUNS=$SCR/runs SB=$SCR/agent-logs/beta_job.sbatch
JOBS=$LOGS/$P-jobs.tsv

# The configs, where both codebases' containers can read them (main's checkout lacks them).
SNAP=$RUNS/_experiments/$P
if [[ ! -e $SNAP ]]; then
  mkdir -p "$SNAP"
  git -C "$LIB_CODE" archive HEAD experiments/library_parity | tar -x -C "$SNAP"
  printf 'library\t%s\nmain\t%s\n' "$LIB_SHA" "$MAIN_SHA" > "$SNAP/CODE_COMMITS"
  (cd "$SNAP" && sha256sum experiments/library_parity/*.yaml > configs.sha256)
fi
(cd "$SNAP" && sha256sum -c --quiet configs.sha256)
CFG=$SNAP/experiments/library_parity
TRAIN_ROOT=$SCR/data/v2026-09/om4_onedeg_rust EVAL_ROOT=$SCR/data/v2026-09/om4_onedeg
W="--experiment.wandb.entity=ocean_emulators --experiment.wandb.project=default --experiment.wandb.group=$P"
STD=(--parsable --account=ny_lz1955_multiscale --partition=beta --qos=standard --kill-on-invalid-dep=yes)
TEST=(--parsable --account=ny_lz1955_multiscale --partition=beta_test --qos=test --gres=gpu:1
  --cpus-per-task=41 --mem=300G --kill-on-invalid-dep=yes)
export DATA_ROOT OUTPUT_BASE=$RUNS

# submit KIND NAME CODE_DIR [sbatch args...]: the job's settings come from the environment.
submit() {
  local kind=$1 name=$2 code=$3
  shift 3
  local id
  id=$(CODE_DIR=$code NAME=$name sbatch "$@" --job-name="$kind-${name#"$P"-}" \
    --output="$LOGS/$name-%j.out" "$SB")
  printf '%s\t%s\t%s\t%s\n' "$kind" "$id" "$name" "$(git -C "$code" rev-parse --short HEAD)" >> "$JOBS"
  echo "$id"
}
fresh() { test ! -e "$RUNS/$1"; }
# job_of KIND NAME: the last job of that kind and name in the job list, if any.
job_of() { awk -F'\t' -v k="$1" -v n="$2" '$1 == k && $3 == n { id = $2 } END { print id }' "$JOBS" 2>/dev/null; }

eval_of() { # eval_of TRAIN_JOB NAME CODE_DIR ARGS QOS_ARRAY_NAME
  local after=$1 name=$2 code=$3 args=$4
  local -n qos=$5
  fresh "$name-eval"
  DATA_ROOT=$EVAL_ROOT MODE=eval CONFIG=$CFG/eval.yaml CKPT_PATH=$RUNS/$name/saved_nets/ema_ckpt.pt \
    BACKEND=cuda WANDB_MODE=disabled ARGS="$args" \
    submit eval "$name-eval" "$code" "${qos[@]}" --time=01:00:00 --dependency=afterok:"$after"
}

case $PHASE in
  preflight)
    for which in main library; do
      code=$MAIN_CODE
      [[ $which == library ]] && code=$LIB_CODE
      name=$P-preflight-$which
      fresh "$name"
      t=$(DATA_ROOT=$TRAIN_ROOT MODE=train GPUS=1 CONFIG=$CFG/train.yaml WANDB_MODE=disabled \
        ARGS="--debug=true --epochs=1" submit pf "$name" "$code" "${TEST[@]}" --time=01:00:00)
      eval_of "$t" "$name" "$code" "--debug=true" TEST > /dev/null
    done
    ;;
  preflight-eval)
    code=$MAIN_CODE
    [[ $WHICH == library ]] && code=$LIB_CODE
    eval_of "$AFTER" "$P-preflight-$WHICH" "$code" "--debug=true" TEST > /dev/null
    ;;
  full)
    train() { # train NAME CODE_DIR SEED [sbatch args...]
      local name=$1 code=$2 seed=$3
      shift 3
      DATA_ROOT=$TRAIN_ROOT MODE=train GPUS=4 CONFIG=$CFG/train.yaml WANDB_MODE=online \
        ARGS="$W --experiment.rand_seed=$seed ${EXTRA:-}" submit train "$name" "$code" "${STD[@]}" "$@"
    }
    for run in main-s15:$MAIN_CODE:15 library-s15:$LIB_CODE:15 main-s16:$MAIN_CODE:16; do
      IFS=: read -r tag code seed <<< "$run"
      t=$(job_of train "$P-$tag")
      if [[ -z $t ]]; then
        fresh "$P-$tag"
        t=$(train "$P-$tag" "$code" "$seed" --time=08:00:00)
      fi
      [[ -n $(job_of eval "$P-$tag-eval") ]] || eval_of "$t" "$P-$tag" "$code" "" STD > /dev/null
    done
    name=$P-library-s15-resumed
    second=$(job_of train "$name")
    if [[ -z $second ]]; then
      fresh "$name"
      first=$(EXTRA="--preemptible=true" train "$name" "$LIB_CODE" 15 --time=01:15:00)
      second=$(EXTRA="--preemptible=true" train "$name" "$LIB_CODE" 15 --time=08:00:00 \
        --dependency=afterany:"$first")
    fi
    [[ -n $(job_of eval "$name-eval") ]] || eval_of "$second" "$name" "$LIB_CODE" "" STD > /dev/null
    ;;
  *)
    echo "unknown phase $PHASE" >&2
    exit 2
    ;;
esac
cat "$JOBS"
