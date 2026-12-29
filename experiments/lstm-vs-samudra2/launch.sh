#!/bin/bash
# SPDX-FileCopyrightText: 2026 Samudra Authors
#
# SPDX-License-Identifier: Apache-2.0
#
# Launch arms on Beta, each job on one whole node (4 B200) in the standard QOS,
# logging to W&B group lstm-vs-samudra2. Run on a Beta login node from a clean
# checkout of the experiment branch:
#
#   [FROM=CHECKPOINT] bash experiments/lstm-vs-samudra2/launch.sh ARM...
#
# ARM names a model file, configs/models/ARM.yaml: control, mem, reset (Q1),
# latent, markov, anchored (Q2), rolled (Q2b). Without FROM, each arm gets a
# base run (configs/train.yaml, from fresh weights), then a fine-tune
# (configs/finetune.yaml) from the base run's EMA weights, which starts only if
# the base run succeeds. With FROM, only the fine-tune, from that checkpoint:
# Q1's arms fine-tune from the control's,
#
#   FROM=$SCR/runs/2026-12-07-dn-main-onedeg-2to1-rust/saved_nets/ema_ckpt.pt \
#     bash experiments/lstm-vs-samudra2/launch.sh control mem reset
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
(($# > 0))
[[ -z ${FROM:-} ]] || test -s "$FROM"
submit() {  # submit NAME ARGS [SBATCH_OPTIONS...]
  local name=$1 args=$2
  shift 2
  CODE_DIR="$CODE_DIR" CODE_COMMIT="$CODE_COMMIT" SCRIPT=train ARGS="$args" \
    sbatch --parsable --account=ny_lz1955_multiscale --partition=beta --qos=standard \
    --gres=gpu:4 --time=1-00:00:00 --job-name="$name" --output="$LOGS/%x-%j.out" \
    --export=ALL \
    "$@" "$CODE_DIR/$EXP/beta.sbatch"
}
for arm in "$@"; do
  common="$(arm_args "$arm") --experiment.data_root=$DATA_ROOT \
--experiment.base_output_dir=$RUNS --experiment.wandb.mode=online \
--experiment.wandb.group=lstm-vs-samudra2"
  tuned=lstm-vs-samudra2-$arm-${CODE_COMMIT:0:9}
  test ! -e "$RUNS/$tuned"
  if [[ -n ${FROM:-} ]]; then
    job=$(submit "$tuned" "$EXP/configs/finetune.yaml $common \
$(warm_start_args "$arm" "$FROM") --experiment.name=$tuned \
--experiment.wandb.tags=[$arm,finetune]")
    echo "$arm: fine-tune $job"
    continue
  fi
  base=lstm-vs-samudra2-base-$arm-${CODE_COMMIT:0:9}
  test ! -e "$RUNS/$base"
  base_job=$(submit "$base" "$EXP/configs/train.yaml $common \
--experiment.name=$base --experiment.wandb.tags=[$arm,base]")
  tuned_job=$(submit "$tuned" "$EXP/configs/finetune.yaml $common \
$(warm_start_args "$arm" "$RUNS/$base/saved_nets/ema_ckpt.pt") \
--experiment.name=$tuned --experiment.wandb.tags=[$arm,finetune]" \
    --dependency=afterok:"$base_job" --kill-on-invalid-dep=yes)
  echo "$arm: base $base_job, fine-tune $tuned_job"
done
