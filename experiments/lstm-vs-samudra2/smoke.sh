#!/bin/bash
# SPDX-FileCopyrightText: 2026 Samudra Authors
#
# SPDX-License-Identifier: Apache-2.0
#
# Smoke-test every Q1 arm on Beta: one debug epoch on one GPU at the longest
# rollout (64 calls, batch 2), from the control's weights, in the test QOS.
# The test QOS runs only in the beta_test partition, one job per user at a
# time; the beta partition's QOS need at least 4 GPUs.
# Each job logs its peak GPU memory and seconds per epoch. Run on a Beta login
# node from a clean checkout of the experiment branch:
#
#   bash experiments/lstm-vs-samudra2/smoke.sh
set -euo pipefail
export PATH=/cm/local/apps/slurm/current/bin:$PATH
SCR=/ddn/scratch/nyu/$USER
CODE_DIR=$(git -C "$(dirname "$0")" rev-parse --show-toplevel)
CODE_COMMIT=$(git -C "$CODE_DIR" rev-parse HEAD)
CONTROL=$SCR/runs/2026-12-07-dn-main-onedeg-2to1-rust/saved_nets/ema_ckpt.pt
DATA_ROOT=$SCR/data/v2026-09/om4_onedeg_rust
LOGS=$SCR/agent-logs
mkdir -p "$LOGS"
test -s "$CONTROL"
test -e "$DATA_ROOT/OM4.zarr"

for arm in ${ARMS:-control mem reset}; do
  name=lstm-smoke-$arm-${CODE_COMMIT:0:9}
  args="train --arm $arm --init-from $CONTROL -- --experiment.name=$name \
--experiment.data_root=$DATA_ROOT --experiment.base_output_dir=$SCR/runs \
--experiment.wandb.mode=disabled --debug=true --epochs=1 --steps=[64] \
--batch_size=2 --gradient_accumulation_steps=1"
  sbatch --account=ny_lz1955_multiscale --partition=beta_test --qos=test \
    --gres=gpu:1 --time=01:00:00 --job-name="$name" --output="$LOGS/%x-%j.out" \
    --export=ALL,CODE_DIR="$CODE_DIR",CODE_COMMIT="$CODE_COMMIT",SCRIPT=memory.py,ARGS="$args" \
    "$CODE_DIR/experiments/lstm-vs-samudra2/beta.sbatch"
done
