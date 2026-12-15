#!/bin/bash
# SPDX-FileCopyrightText: 2026 Samudra Authors
# SPDX-License-Identifier: Apache-2.0
# Submits one arm's six stages as a dependency chain; each stage starts from the
# previous stage's endpoint. Usage: MSFT_RUN_ROOT=... MSFT_CODE=... submit_arm.sh <arm> <base train.yaml> <base ckpt>
set -euo pipefail
arm=${1:?arm} base=${2:?base train.yaml} parent=${3:?base checkpoint}
: "${MSFT_RUN_ROOT:?}" "${MSFT_CODE:?}"
# MSFT_AFTER=<job id> holds stage 1 until that job (for example the base run) succeeds.
dependency=(${MSFT_AFTER:+--dependency=afterok:$MSFT_AFTER})
for stage in 1 2 3 4 5 6; do
  job=$(sbatch --parsable "${dependency[@]}" --job-name="msft-$arm-$stage" \
    --output="$MSFT_RUN_ROOT/logs/%x-%j.log" \
    "$MSFT_CODE/experiments/llc-obs-multistep-finetune/stage.sbatch" "$arm" "$stage" "$base" "$parent")
  echo "$arm $stage $job $parent"
  dependency=(--dependency=afterok:$job)
  parent=$MSFT_RUN_ROOT/msft-$arm-stage$stage/saved_nets/endpoint.pt
done
