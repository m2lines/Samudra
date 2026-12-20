#!/bin/bash
# SPDX-FileCopyrightText: 2026 Samudra Authors
#
# SPDX-License-Identifier: Apache-2.0
#
# Submit the benchmark suite on Empire AI Beta: a one-GPU preflight on beta_test (two
# timed steps of every run), then, if it succeeds, the full suite on one 4-B200 node at
# 1, 2 and 4 GPUs. Run from a clean checkout of LIB_SHA on Beta scratch, with main's
# checkout at MAIN_SHA beside it.
set -euo pipefail
export PATH=/cm/local/apps/slurm/current/bin:$PATH
SCR=/ddn/scratch/nyu/$USER
LIB_SHA=$1 MAIN_SHA=$2 NAME=${3:-$(date +%F)-library-gpu-bench}
CODE_DIR=$SCR/code/samudra-${LIB_SHA:0:9} MAIN_CODE=$SCR/code/samudra-${MAIN_SHA:0:9}
for d in "$CODE_DIR:$LIB_SHA" "$MAIN_CODE:$MAIN_SHA"; do
  [[ $(git -C "${d%%:*}" rev-parse HEAD) == "${d#*:}" ]]
  test -z "$(git -C "${d%%:*}" status --porcelain)"
done
LOGS=$SCR/agent-logs RUNS=$SCR/runs
SUITE=/opt/samudra-code/experiments/library_gpu_benchmarks/run_suite.sh
for out in "$RUNS/$NAME-preflight" "$RUNS/$NAME"; do
  test ! -e "$out"
  mkdir -p "$out"
  echo "$LIB_SHA" > "$out/LIB_COMMIT"
  echo "$MAIN_SHA" > "$out/MAIN_COMMIT"
done
export CODE_DIR MODE=bash SCRIPT=$SUITE
pf=$(ARGS="$RUNS/$NAME-preflight $MAIN_CODE 2 1 1" sbatch --parsable \
  --account=ny_lz1955_multiscale --partition=beta_test --qos=test --gres=gpu:1 \
  --cpus-per-task=41 --mem=300G --time=01:00:00 --job-name=bench-preflight \
  --output="$LOGS/$NAME-preflight-%j.out" "$LOGS/beta_job.sbatch")
full=$(ARGS="$RUNS/$NAME $MAIN_CODE 40 10 1,2,4" sbatch --parsable \
  --account=ny_lz1955_multiscale --partition=beta --qos=standard \
  --time=03:00:00 --job-name=bench-suite --dependency=afterok:$pf --kill-on-invalid-dep=yes \
  --output="$LOGS/$NAME-%j.out" "$LOGS/beta_job.sbatch")
printf 'preflight\t%s\t%s\nsuite\t%s\t%s\n' "$pf" "$RUNS/$NAME-preflight" "$full" "$RUNS/$NAME" | tee "$LOGS/$NAME-jobs.tsv"
