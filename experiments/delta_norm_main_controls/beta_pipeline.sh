#!/bin/bash
# SPDX-FileCopyrightText: 2026 Samudra Authors
#
# SPDX-License-Identifier: Apache-2.0
#
# Set up and submit the 1° late + long fine-tune on Empire AI Beta, end to end,
# so it needs no SSH session once started. Run it on the Beta login node with
# nohup, from a checkout of this branch at CODE_COMMIT:
#
#   CODE_COMMIT=<sha> nohup bash beta_pipeline.sh > LOG 2>&1 &
#
# 1. Downloads the published 1° store (Samudra/v2026-09/om4_onedeg on OSN,
#    92 GiB) unless it is already complete.
# 2. Submits a chain of Slurm jobs, each starting only if the previous one
#    succeeded:
#    stage    stage_stored_anomalies.py, for the Rust loader (as on Torch)
#    preflight one debug epoch at the last stage's 64 calls, from the control's
#              checkpoint: a memory and wiring check
#    train    the fine-tune (36 epochs)
#    post     EMA inference checkpoints at the six stage ends, their
#              eight-year rollouts, and OHC/SST scoring (beta_post.sh)
#
# The control's checkpoint must already be at $CKPT (copied from Torch) and
# match CKPT_SHA256.
set -euo pipefail
: "${CODE_COMMIT:?}"
export PATH=/cm/local/apps/slurm/current/bin:$HOME/bin:$PATH

SCR=/ddn/scratch/nyu/$USER
NAME=${NAME:-2026-12-11-dn-main-onedeg-2to1-late-long-ft}
CODE_DIR=$SCR/code/samudra-$CODE_COMMIT
SRC=$SCR/data/v2026-09/om4_onedeg
DATA_ROOT=$SCR/data/v2026-09/om4_onedeg_rust
RUNS=$SCR/runs
LOGS=$SCR/agent-logs
CKPT=$RUNS/2026-12-07-dn-main-onedeg-2to1-rust/saved_nets/ema_ckpt.pt
CKPT_SHA256=9231ee85a064cc9d78f9af2c3520a66d41c34de523441b81514cc24fc3b292ed
EXP=/opt/samudra-code/experiments/delta_norm_main_controls
SBATCH_SCRIPT=$CODE_DIR/experiments/delta_norm_main_controls/beta_job.sbatch
ACCOUNT=(--account=ny_lz1955_multiscale --partition=beta --qos=standard --kill-on-invalid-dep=yes --parsable)
JOBS=$LOGS/$NAME-jobs.tsv
mkdir -p "$LOGS" "$RUNS"

log() { echo "$(date -Is) $*"; }
test "$(git -C "$CODE_DIR" rev-parse HEAD)" = "$CODE_COMMIT"
test -z "$(git -C "$CODE_DIR" status --porcelain)"
test ! -e "$RUNS/$NAME"
echo "$CKPT_SHA256  $CKPT" | sha256sum --check --status
log "checkpoint verified: $CKPT"

# 1. Data. rclone compares sizes and checksums, so a rerun resumes a partial copy.
if [[ ! -e $SRC/.download-complete ]]; then
  log "downloading om4_onedeg from OSN to $SRC"
  rclone copy --transfers 64 --checkers 64 --fast-list --stats 60s --stats-one-line \
    :s3,provider=Other,endpoint=https://nyu1.osn.mghpcc.org,env_auth=false:m2lines-pubs/Samudra/v2026-09/om4_onedeg \
    "$SRC"
  rclone check --one-way --fast-list \
    :s3,provider=Other,endpoint=https://nyu1.osn.mghpcc.org,env_auth=false:m2lines-pubs/Samudra/v2026-09/om4_onedeg \
    "$SRC"
  date -Is > "$SRC/.download-complete"
fi
log "data complete: $(du -sh "$SRC" | cut -f1)"

record() { printf '%s\t%s\t%s\n' "$1" "$2" "$3" >> "$JOBS"; log "$1 $2 $3"; }
# Job settings travel as environment variables (sbatch exports the whole
# environment by default), since ARGS can hold commas that --export would split.
export CODE_DIR DATA_ROOT OUTPUT_BASE=$RUNS

# 2. Jobs.
dep=()
if [[ ! -e $DATA_ROOT/OM4.zarr ]]; then
  stage=$(MODE=script SCRIPT=scripts/stage_stored_anomalies.py ARGS="$SRC $DATA_ROOT" \
    sbatch "${ACCOUNT[@]}" --time=01:00:00 --job-name=stage-om4-onedeg \
    --output="$LOGS/$NAME-stage-%j.out" "$SBATCH_SCRIPT")
  record stage "$stage" "$DATA_ROOT"
  dep=(--dependency=afterok:$stage)
fi

CONFIG=$EXP/onedeg_2to1_late_long_ft/train.yaml
pre=$(MODE=train CONFIG=$CONFIG NAME=$NAME-preflight WANDB_MODE=disabled \
  ARGS="--resume_ckpt_path=$CKPT --debug=true --epochs=1 --steps=[64,64,64,64,64,64]" \
  sbatch "${ACCOUNT[@]}" "${dep[@]}" --time=01:00:00 --job-name=ft-preflight \
  --output="$LOGS/$NAME-preflight-%j.out" "$SBATCH_SCRIPT")
record preflight "$pre" "$NAME-preflight"

train=$(MODE=train CONFIG=$CONFIG NAME=$NAME ARGS="--resume_ckpt_path=$CKPT" \
  sbatch "${ACCOUNT[@]}" --dependency=afterok:$pre --time=${TRAIN_HOURS:-30}:00:00 \
  --job-name=ft-train --output="$LOGS/$NAME-train-%j.out" "$SBATCH_SCRIPT")
record train "$train" "$NAME"

post=$(MODE=bash SCRIPT=$EXP/beta_post.sh ARGS="$NAME $SRC" \
  sbatch "${ACCOUNT[@]}" --dependency=afterok:$train --time=08:00:00 \
  --job-name=ft-post --output="$LOGS/$NAME-post-%j.out" "$SBATCH_SCRIPT")
record post "$post" "$NAME"
log "submitted; jobs in $JOBS"
