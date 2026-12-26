#!/bin/bash
# SPDX-FileCopyrightText: 2026 Samudra Authors
#
# SPDX-License-Identifier: Apache-2.0
#
# Launch Q2's latent arms on Beta: for each arm, a base run (configs/train.yaml,
# the control's recipe and learning rate, from fresh weights), then a fine-tune
# (configs/finetune.yaml) from the base run's EMA weights, which starts only if
# the base run succeeds. Each job takes one whole node (4 B200) in the standard
# QOS and logs to W&B group lstm-vs-samudra2-q2. The 8-call smoke test measured
# about 1 s a batch, so a base run is about 3.5 hours (14 GPU-hours). Run on a
# Beta login node from a clean checkout of the experiment branch:
#
#   [ARMS="latent anchored"] bash experiments/lstm-vs-samudra2/launch_q2.sh
#
# A run directory that already exists is refused, so a relaunch can't
# overwrite a finished run.
set -euo pipefail
export PATH=/cm/local/apps/slurm/current/bin:$PATH
SCR=/ddn/scratch/nyu/$USER
CODE_DIR=$(git -C "$(dirname "$0")" rev-parse --show-toplevel)
CODE_COMMIT=$(git -C "$CODE_DIR" rev-parse HEAD)
DATA_ROOT=$SCR/data/v2026-09/om4_onedeg_rust
RUNS=$SCR/runs
LOGS=$SCR/agent-logs
mkdir -p "$LOGS"
test -z "$(git -C "$CODE_DIR" status --porcelain)"
test -e "$DATA_ROOT/OM4.zarr"

submit() {  # submit NAME ARGS [SBATCH_OPTIONS...]
  local name=$1 args=$2
  shift 2
  CODE_DIR="$CODE_DIR" CODE_COMMIT="$CODE_COMMIT" SCRIPT=backbone.py ARGS="$args" \
    sbatch --parsable --account=ny_lz1955_multiscale --partition=beta --qos=standard \
    --gres=gpu:4 --time=1-00:00:00 --job-name="$name" --output="$LOGS/%x-%j.out" \
    --export=ALL \
    "$@" "$CODE_DIR/experiments/lstm-vs-samudra2/beta.sbatch"
}

for arm in ${ARMS:-latent anchored}; do
  base=lstm-vs-samudra2-q2-base-$arm-${CODE_COMMIT:0:9}
  tuned=lstm-vs-samudra2-q2-$arm-${CODE_COMMIT:0:9}
  test ! -e "$RUNS/$base" && test ! -e "$RUNS/$tuned"
  common="--experiment.data_root=$DATA_ROOT --experiment.base_output_dir=$RUNS \
--experiment.wandb.mode=online --experiment.wandb.group=lstm-vs-samudra2-q2"
  base_job=$(submit "$base" "train --stage base --arm $arm -- \
--experiment.name=$base $common --experiment.wandb.tags=[$arm,base]")
  tuned_job=$(submit "$tuned" "train --stage finetune --arm $arm \
--init-from $RUNS/$base/saved_nets/ema_ckpt.pt -- \
--experiment.name=$tuned $common --experiment.wandb.tags=[$arm,finetune]" \
    --dependency=afterok:"$base_job" --kill-on-invalid-dep=yes)
  echo "$arm: base $base_job, fine-tune $tuned_job"
done
