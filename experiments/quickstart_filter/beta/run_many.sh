#!/bin/bash
# SPDX-FileCopyrightText: 2026 Samudra Authors
#
# SPDX-License-Identifier: Apache-2.0
#
# Inside the container: run one command per GPU, side by side, and wait for all.
# Usage: run_many.sh LOGDIR "name|python args" ...
set -uo pipefail
logdir=$1
shift
mkdir -p "$logdir"
pids=()
gpu=0
for run in "$@"; do
  name=${run%%|*}
  args=${run#*|}
  echo "GPU $gpu: $name: python $args"
  # shellcheck disable=SC2086  # args is a list of words on purpose
  CUDA_VISIBLE_DEVICES=$gpu /workspace/.venv/bin/python $args >"$logdir/$name.log" 2>&1 &
  pids+=($!)
  gpu=$((gpu + 1))
done
status=0
for pid in "${pids[@]}"; do
  wait "$pid" || status=1
done
exit $status
