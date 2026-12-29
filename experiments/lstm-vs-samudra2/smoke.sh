#!/bin/bash
# SPDX-FileCopyrightText: 2026 Samudra Authors
#
# SPDX-License-Identifier: Apache-2.0
#
# Smoke-test arms on Beta: one debug epoch on one GPU, then, with FORECAST=N,
# an N-step forecast of the run with its state logged. STAGE=finetune (the
# default) trains from FROM, the control's weights by default, at the longest
# rollout (64 calls, batch 2); STAGE=base trains from fresh weights at the base
# recipe's shape (8 calls, batch 4). Q2's arms smoke only in the base stage: no
# control weights fit them. SHAPE overrides the stage's rollout and batch flags.
# Each job logs its peak GPU memory and time per batch. The test QOS runs only
# in the beta_test partition, one job per user at a time. Run on a Beta login
# node from a clean checkout of the experiment branch:
#
#   [STAGE=base] [SHAPE="--steps=8 --batch_size=2"] [FORECAST=8] \
#     bash experiments/lstm-vs-samudra2/smoke.sh ARM...
set -euo pipefail
export PATH=/cm/local/apps/slurm/current/bin:$PATH
SCR=/ddn/scratch/nyu/$USER
CODE_DIR=$(git -C "$(dirname "$0")" rev-parse --show-toplevel)
CODE_COMMIT=$(git -C "$CODE_DIR" rev-parse HEAD)
FROM=${FROM:-$SCR/runs/2026-12-07-dn-main-onedeg-2to1-rust/saved_nets/ema_ckpt.pt}
DATA_ROOT=$SCR/data/v2026-09/om4_onedeg_rust
LOGS=$SCR/agent-logs
source "$CODE_DIR/experiments/lstm-vs-samudra2/arms.sh"
mkdir -p "$LOGS"
test -e "$DATA_ROOT/OM4.zarr"
(($# > 0))
STAGE=${STAGE:-finetune}
case $STAGE in
  finetune) config=finetune.yaml shape="--steps=64 --batch_size=2"; test -s "$FROM" ;;
  base) config=train.yaml shape="--steps=8 --batch_size=4" ;;
  *) echo "unknown STAGE $STAGE" >&2; exit 2 ;;
esac
shape=${SHAPE:-$shape}
for arm in "$@"; do
  name=lstm-smoke-$STAGE-$arm-$(echo "$shape" | tr -dc 0-9)-${CODE_COMMIT:0:9}
  warm=""
  [[ $STAGE == finetune ]] && warm=$(warm_start_args "$arm" "$FROM")
  args="$EXP/configs/$config $(arm_args "$arm") $warm --experiment.name=$name \
--experiment.data_root=$DATA_ROOT --experiment.base_output_dir=$SCR/runs \
--experiment.wandb.mode=disabled --debug=true --epochs=1 $shape \
--gradient_accumulation_steps=1"
  job=$(CODE_DIR="$CODE_DIR" CODE_COMMIT="$CODE_COMMIT" SCRIPT=train ARGS="$args" \
    sbatch --parsable --account=ny_lz1955_multiscale --partition=beta_test --qos=test \
    --gres=gpu:1 --time=01:00:00 --job-name="$name" --output="$LOGS/%x-%j.out" \
    --export=ALL "$CODE_DIR/$EXP/beta.sbatch")
  echo "$arm: train $job"
  [[ -n ${FORECAST:-} ]] || continue
  run=$SCR/runs/$name
  stats=""
  [[ $arm == control ]] || stats="--state-stats $run/smoke-forecast/state-stats.csv"
  fargs="$run/config.yaml --weights $run/saved_nets/ema_ckpt.pt \
--out $run/smoke-forecast --steps $FORECAST $stats -- \
--experiment.data_root=$DATA_ROOT --experiment.wandb.mode=disabled"
  fjob=$(CODE_DIR="$CODE_DIR" CODE_COMMIT="$CODE_COMMIT" SCRIPT=forecast ARGS="$fargs" \
    sbatch --parsable --account=ny_lz1955_multiscale --partition=beta_test --qos=test \
    --gres=gpu:1 --time=00:30:00 --job-name="$name-forecast" --output="$LOGS/%x-%j.out" \
    --export=ALL --dependency=afterok:"$job" --kill-on-invalid-dep=yes \
    "$CODE_DIR/$EXP/beta.sbatch")
  echo "$arm: forecast $fjob"
done
