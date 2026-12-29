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
# SCRIPT=samudra_latent.py launches the rolled Samudra 2 arms instead (rolled by
# default; ARMS="rolled markov" for both), as runs named
# lstm-vs-samudra2-s2latent-*, in W&B group lstm-vs-samudra2-q2. SCRIPT now
# picks only the arms and the names: every arm is a model file
# (configs/models/ARM.yaml, Q2b's markov rolled_markov.yaml) that
# `samudra train` runs (arms.sh).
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
source "$CODE_DIR/experiments/lstm-vs-samudra2/arms.sh"
mkdir -p "$LOGS"
test -z "$(git -C "$CODE_DIR" status --porcelain)"
test -e "$DATA_ROOT/OM4.zarr"
SCRIPT=${SCRIPT:-backbone.py}
case $SCRIPT in
  backbone.py) prefix=lstm-vs-samudra2-q2 default_arms="latent anchored" ;;
  samudra_latent.py) prefix=lstm-vs-samudra2-s2latent default_arms="rolled" ;;
  *) echo "unknown SCRIPT $SCRIPT" >&2; exit 2 ;;
esac
for arm in ${ARMS:-$default_arms}; do
  base=$prefix-base-$arm-${CODE_COMMIT:0:9}
  tuned=$prefix-$arm-${CODE_COMMIT:0:9}
  test ! -e "$RUNS/$base" && test ! -e "$RUNS/$tuned"
  common="$(arm_args "$arm" "$SCRIPT") --experiment.data_root=$DATA_ROOT \
--experiment.base_output_dir=$RUNS --experiment.wandb.mode=online \
--experiment.wandb.group=lstm-vs-samudra2-q2"
  base_job=$(submit_train "$base" "$EXP/configs/train.yaml $common \
--experiment.name=$base --experiment.wandb.tags=[$arm,base]")
  tuned_job=$(submit_train "$tuned" "$EXP/configs/finetune.yaml $common \
$(warm_start_args "$arm" "$RUNS/$base/saved_nets/ema_ckpt.pt") \
--experiment.name=$tuned --experiment.wandb.tags=[$arm,finetune]" \
    --dependency=afterok:"$base_job" --kill-on-invalid-dep=yes)
  echo "$arm: base $base_job, fine-tune $tuned_job"
done
