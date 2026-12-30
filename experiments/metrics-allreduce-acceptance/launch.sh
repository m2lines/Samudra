#!/bin/bash
# SPDX-FileCopyrightText: 2026 Samudra Authors
#
# SPDX-License-Identifier: Apache-2.0
#
# Launch #1151's systems acceptance test on Empire AI Beta. Run on a Beta login
# node from a clean clone of this branch, with a clean clone of #1151's
# merge-base at $SCR/code/samudra-<first 9 of BASE_COMMIT>:
#
#   bash experiments/metrics-allreduce-acceptance/launch.sh preflight
#   bash experiments/metrics-allreduce-acceptance/launch.sh run
#   bash experiments/metrics-allreduce-acceptance/launch.sh both   # run after preflight succeeds
#
# preflight: each arm for two debug epochs of 4 batches, in one job. run: the
# timing arms twice each, interleaved on one node, then the failure-mode run;
# see README.md. Each job takes one whole node (4 GPUs) in the standard QOS:
# the test QOS's three-job cap is often taken. A run directory that already
# exists is refused, so a relaunch can't overwrite a finished run.
set -euo pipefail
export PATH=/cm/local/apps/slurm/current/bin:$PATH
SCR=/ddn/scratch/nyu/$USER
EXP_DIR=$(git -C "$(dirname "$0")" rev-parse --show-toplevel)
EXP_COMMIT=$(git -C "$EXP_DIR" rev-parse HEAD)
# #1151's head when this test was written, and its merge-base with main.
PR_COMMIT=${PR_COMMIT:-7407936591822969745fb9f236cfe390572dc94e}
BASE_COMMIT=${BASE_COMMIT:-d859ba825de466525d21281291d285625f66e3b4}
BASE_DIR=$SCR/code/samudra-${BASE_COMMIT:0:9}
TAG=${EXP_COMMIT:0:9}
RUNS=$SCR/runs
LOGS=$SCR/agent-logs
mkdir -p "$LOGS"
test -z "$(git -C "$EXP_DIR" status --porcelain)"
test -z "$(git -C "$BASE_DIR" status --porcelain)"
test "$(git -C "$BASE_DIR" rev-parse HEAD)" = "$BASE_COMMIT"
test -e "$SCR/data/v2026-09/om4_onedeg_rust/OM4.zarr"
# This branch only adds the experiment folder: its library is #1151's.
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
    "$@" "$EXP_DIR/experiments/metrics-allreduce-acceptance/beta.sbatch"
}

p=accept-metrics-preflight
debug=":--debug=true"
preflight="$p-base-$TAG:base:default.yaml:ok$debug \
$p-default-$TAG:pr:default.yaml:ok$debug \
$p-metrics-$TAG:pr:metrics.yaml:ok$debug \
$p-omit-$TAG:pr:omit.yaml:fail$debug:--objective.omit_at_call=2"

r=accept-metrics
run="$r-base-r1-$TAG:base:default.yaml:ok \
$r-default-r1-$TAG:pr:default.yaml:ok \
$r-metrics-r1-$TAG:pr:metrics.yaml:ok \
$r-base-r2-$TAG:base:default.yaml:ok \
$r-default-r2-$TAG:pr:default.yaml:ok \
$r-metrics-r2-$TAG:pr:metrics.yaml:ok \
$r-omit-$TAG:pr:omit.yaml:fail"

# Diagnosis for Q2: is the feature's step cost the trainer's or the test
# objective's? metricsfill builds every metric without a host-to-device copy.
diag="$r-default-r1-$TAG:pr:default.yaml:ok \
$r-metrics-r1-$TAG:pr:metrics.yaml:ok \
$r-metricsfill-r1-$TAG:pr:metricsfill.yaml:ok \
$r-default-r2-$TAG:pr:default.yaml:ok \
$r-metrics-r2-$TAG:pr:metrics.yaml:ok \
$r-metricsfill-r2-$TAG:pr:metricsfill.yaml:ok"

# Q3 and Q4 alone, to recheck correctness at a new #1151 head.
correct="$r-metrics-r1-$TAG:pr:metrics.yaml:ok $r-omit-$TAG:pr:omit.yaml:fail"

case $mode in
  preflight) submit "$p-$TAG" "$preflight" --time=00:45:00 ;;
  run) submit "$r-$TAG" "$run" --time=02:00:00 ;;
  correct) submit "$r-correct-$TAG" "$correct" --time=00:45:00 ;;
  diag) submit "$r-diag-$TAG" "$diag" --time=01:30:00 ;;
  both)
    pre=$(submit "$p-$TAG" "$preflight" --time=00:45:00)
    main=$(submit "$r-$TAG" "$run" --time=02:00:00 \
      --dependency=afterok:"$pre" --kill-on-invalid-dep=yes)
    echo "preflight $pre, run $main"
    ;;
  *) echo "unknown mode $mode" >&2; exit 2 ;;
esac
