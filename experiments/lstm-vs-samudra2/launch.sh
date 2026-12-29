#!/bin/bash
# SPDX-FileCopyrightText: 2026 Samudra Authors
#
# SPDX-License-Identifier: Apache-2.0
#
# Launch Q1's fine-tunes on Beta: each arm on one whole node (4 B200) in the
# standard QOS, from the control's weights, logging to W&B group
# lstm-vs-samudra2-q1. The smoke tests measured about 35 GPU-hours (9 hours) an
# arm. Run on a Beta login node from a clean checkout of the experiment branch:
#
#   bash experiments/lstm-vs-samudra2/launch.sh
#
# ARMS picks a subset, e.g. ARMS="mem reset". Each arm trains as
# `samudra train configs/finetune.yaml --model=@configs/models/ARM.yaml`: the
# control fine-tunes the stock way, a memory arm takes the control's weights
# through model.init_from (arms.sh). A run directory that already exists is
# refused, so a relaunch can't overwrite a finished run.
set -euo pipefail
export PATH=/cm/local/apps/slurm/current/bin:$PATH
SCR=/ddn/scratch/nyu/$USER
CODE_DIR=$(git -C "$(dirname "$0")" rev-parse --show-toplevel)
CODE_COMMIT=$(git -C "$CODE_DIR" rev-parse HEAD)
CONTROL=$SCR/runs/2026-12-07-dn-main-onedeg-2to1-rust/saved_nets/ema_ckpt.pt
CONTROL_SHA256=9231ee85a064cc9d78f9af2c3520a66d41c34de523441b81514cc24fc3b292ed
DATA_ROOT=$SCR/data/v2026-09/om4_onedeg_rust
RUNS=$SCR/runs
LOGS=$SCR/agent-logs
source "$CODE_DIR/experiments/lstm-vs-samudra2/arms.sh"
mkdir -p "$LOGS"
test -z "$(git -C "$CODE_DIR" status --porcelain)"
echo "$CONTROL_SHA256  $CONTROL" | sha256sum --check --status
test -e "$DATA_ROOT/OM4.zarr"
for arm in ${ARMS:-control mem reset}; do
  arm_args "$arm" >/dev/null  # An unknown arm stops here.
  name=lstm-vs-samudra2-q1-$arm-${CODE_COMMIT:0:9}
  test ! -e "$RUNS/$name"
  job=$(submit_train "$name" "$EXP/configs/finetune.yaml $(arm_args "$arm") \
$(warm_start_args "$arm" "$CONTROL") --experiment.name=$name \
--experiment.data_root=$DATA_ROOT --experiment.base_output_dir=$RUNS \
--experiment.wandb.mode=online --experiment.wandb.group=lstm-vs-samudra2-q1 \
--experiment.wandb.tags=[$arm]")
  echo "$arm: $job"
done
