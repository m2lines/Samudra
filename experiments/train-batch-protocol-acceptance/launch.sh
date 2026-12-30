#!/bin/bash
# SPDX-FileCopyrightText: 2026 Samudra Authors
#
# SPDX-License-Identifier: Apache-2.0
#
# Launch #1157's systems acceptance test on Empire AI Beta. Run on a Beta login
# node from a clean clone of this branch, with a clean clone of #1157's
# merge-base at $SCR/code/samudra-<first 9 of BASE_COMMIT>:
#
#   bash experiments/train-batch-protocol-acceptance/launch.sh preflight
#   bash experiments/train-batch-protocol-acceptance/launch.sh run
#
# preflight: every arm for two debug epochs of 4 batches, in one job. run: the
# three timing arms three times each, interleaved on one node, then the resume
# run and the failure-mode run; see README.md. Each job takes one whole node
# (4 GPUs) in the standard QOS: the test QOS's three-job cap is often taken. A
# run directory that already exists is refused, so a relaunch can't overwrite
# a finished run.
set -euo pipefail
export PATH=/cm/local/apps/slurm/current/bin:$PATH
SCR=/ddn/scratch/nyu/$USER
EXP_DIR=$(git -C "$(dirname "$0")" rev-parse --show-toplevel)
EXP_COMMIT=$(git -C "$EXP_DIR" rev-parse HEAD)
# #1157's head when this test was written, and its merge-base with main.
PR_COMMIT=${PR_COMMIT:-980afe5173e607c63887fa18aa7e9300b4b5eedb}
BASE_COMMIT=${BASE_COMMIT:-c881f41c1d5f08ef1f08da4a0e9981344d61dcc6}
BASE_DIR=$SCR/code/samudra-${BASE_COMMIT:0:9}
TAG=${EXP_COMMIT:0:9}
RUNS=$SCR/runs
LOGS=$SCR/agent-logs
mkdir -p "$LOGS"
test -z "$(git -C "$EXP_DIR" status --porcelain)"
test -z "$(git -C "$BASE_DIR" status --porcelain)"
test "$(git -C "$BASE_DIR" rev-parse HEAD)" = "$BASE_COMMIT"
test -e "$SCR/data/v2026-09/om4_onedeg_rust/OM4.zarr"
# This branch only adds the experiment folder: its library is #1157's.
git -C "$EXP_DIR" diff --quiet "$PR_COMMIT" HEAD -- src pyproject.toml
mode=$1

submit() {  # submit NAME PLAN SBATCH_OPTIONS...
  local name=$1 plan=$2 entry
  shift 2
  for entry in $plan; do
    test ! -e "$RUNS/${entry%%:*}"
  done
  EXP_DIR="$EXP_DIR" EXP_COMMIT="$EXP_COMMIT" BASE_DIR="$BASE_DIR" \
    BASE_COMMIT="$BASE_COMMIT" TAG="$TAG" PLAN="$plan" \
    sbatch --parsable --account=ny_lz1955_multiscale --partition=beta --qos=standard \
    --gres=gpu:4 --job-name="$name" --output="$LOGS/%x-%j.out" --export=ALL \
    "$@" "$EXP_DIR/experiments/train-batch-protocol-acceptance/beta.sbatch"
}

p=accept-batch-preflight
d=":--debug=true"
preflight="$p-base-$TAG:base:default.yaml:ok$d \
$p-default-$TAG:pr:default.yaml:ok$d \
$p-tagged-$TAG:tagged:default.yaml:ok$d:--save_freq=1 \
$p-resume-$TAG:tagged:default.yaml:ok$d:--resume_ckpt_path=$RUNS/$p-tagged-$TAG/saved_nets/ckpt_1.pt \
$p-badval-$TAG:badval:default.yaml:fail$d"

r=accept-batch
run="$r-base-r1-$TAG:base:default.yaml:ok \
$r-default-r1-$TAG:pr:default.yaml:ok \
$r-tagged-r1-$TAG:tagged:default.yaml:ok:--save_freq=1 \
$r-base-r2-$TAG:base:default.yaml:ok \
$r-default-r2-$TAG:pr:default.yaml:ok \
$r-tagged-r2-$TAG:tagged:default.yaml:ok \
$r-base-r3-$TAG:base:default.yaml:ok \
$r-default-r3-$TAG:pr:default.yaml:ok \
$r-tagged-r3-$TAG:tagged:default.yaml:ok \
$r-resume-$TAG:tagged:default.yaml:ok:--resume_ckpt_path=$RUNS/$r-tagged-r1-$TAG/saved_nets/ckpt_1.pt \
$r-badval-$TAG:badval:default.yaml:fail"

case $mode in
  preflight) submit "$p-$TAG" "$preflight" --time=00:45:00 ;;
  run) submit "$r-$TAG" "$run" --time=02:00:00 ;;
  *) echo "unknown mode $mode" >&2; exit 2 ;;
esac
