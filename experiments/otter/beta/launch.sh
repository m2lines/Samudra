#!/bin/bash
# SPDX-FileCopyrightText: 2026 Samudra Authors
#
# SPDX-License-Identifier: Apache-2.0
#
# Train and forecast Otter at 1° on Empire AI Beta. Run on a Beta login node
# from a clean checkout of this branch:
#
#   bash experiments/otter/beta/launch.sh preflight p2 [p3]
#   bash experiments/otter/beta/launch.sh run p2 [p3]
#
# preflight: per arm, one debug epoch of base training and one of 64-step
# rollouts (the fine-tune's longest, for memory), each on one GPU in the test
# QOS. run: per arm, base training (4 B200, standard QOS), then the
# fine-tune from its EMA weights, then the 8-year forecast into
# RUNS/<fine-tune>/forecast-8yr, each starting only if the one before
# succeeded. Score forecasts with the scorecard launcher on the
# experiment/lstm-vs-samudra2 branch (launch_score.sh), against Samudra 2.
set -euo pipefail
export PATH=/cm/local/apps/slurm/current/bin:$PATH
SCR=/ddn/scratch/nyu/$USER
CODE_DIR=$(git -C "$(dirname "$0")" rev-parse --show-toplevel)
CODE_COMMIT=$(git -C "$CODE_DIR" rev-parse HEAD)
DATA_ROOT=$SCR/data/v2026-09/om4_onedeg_rust
RUNS=$SCR/runs
LOGS=$SCR/agent-logs
CFG=/opt/samudra-code/experiments/otter/configs/beta
SHA=${CODE_COMMIT:0:9}
mkdir -p "$LOGS"
test -z "$(git -C "$CODE_DIR" status --porcelain)"
test -e "$DATA_ROOT/OM4.zarr"
mode=$1
shift

submit() {  # submit NAME MODE ARGS SBATCH_OPTIONS...
  local name=$1 run_mode=$2 args=$3
  shift 3
  CODE_DIR="$CODE_DIR" CODE_COMMIT="$CODE_COMMIT" MODE="$run_mode" ARGS="$args" \
    sbatch --parsable --account=ny_lz1955_multiscale --job-name="$name" \
    --output="$LOGS/%x-%j.out" --export=ALL "$@" "$CODE_DIR/experiments/otter/beta/beta.sbatch"
}
test_qos=(--partition=beta_test --qos=test --gres=gpu:1 --time=01:00:00)
node=(--partition=beta --qos=standard --gres=gpu:4 --time=1-00:00:00)

for arm in "$@"; do
  model="--model=@$CFG/model_$arm.yaml"
  common="--experiment.data_root=$DATA_ROOT --experiment.base_output_dir=$RUNS"
  wandb="--experiment.wandb.mode=online --experiment.wandb.group=otter-1deg"
  case $mode in
    preflight)
      submit "otter-preflight-base-$arm-$SHA" train "$CFG/base.yaml $model $common \
--experiment.name=otter-preflight-base-$arm-$SHA --debug=true --epochs=4" "${test_qos[@]}"
      submit "otter-preflight-long-$arm-$SHA" train "$CFG/base.yaml $model $common \
--experiment.name=otter-preflight-long-$arm-$SHA --debug=true --epochs=4 --steps=64 \
--batch_size=2" "${test_qos[@]}"
      ;;
    run)
      base=otter-1deg-base-$arm-$SHA tuned=otter-1deg-ft-$arm-$SHA
      test ! -e "$RUNS/$base" && test ! -e "$RUNS/$tuned"
      base_job=$(submit "$base" train "$CFG/base.yaml $model $common $wandb \
--experiment.name=$base" "${node[@]}")
      tuned_job=$(submit "$tuned" train "$CFG/finetune.yaml $model $common $wandb \
--experiment.name=$tuned --resume_ckpt_path=$RUNS/$base/saved_nets/ema_ckpt.pt" \
        "${node[@]}" --dependency=afterok:"$base_job" --kill-on-invalid-dep=yes)
      fc_job=$(submit "forecast-$tuned" eval "$CFG/eval.yaml $model \
--experiment.data_root=$DATA_ROOT --experiment.base_output_dir=$RUNS/$tuned \
--experiment.name=forecast-8yr --ckpt_path=$RUNS/$tuned/saved_nets/ema_ckpt.pt" \
        "${test_qos[@]}" --dependency=afterok:"$tuned_job" --kill-on-invalid-dep=yes)
      echo "$arm: base $base_job, fine-tune $tuned_job, forecast $fc_job"
      ;;
    *) echo "unknown mode $mode" >&2; exit 2 ;;
  esac
done
