#!/bin/bash
# SPDX-FileCopyrightText: 2026 Samudra Authors
#
# SPDX-License-Identifier: Apache-2.0
#
# The benchmark suite, run inside the physicsnemo container on one Beta node through
# beta_job.sbatch (MODE=bash). The library stack is the checkout mounted at
# /opt/samudra-code; main's checkout is MAIN_CODE, on scratch.
#
#   run_suite.sh OUT_DIR MAIN_CODE STEPS WARMUP GPU_COUNTS [ONLY]
#
# GPU_COUNTS is a comma-separated list, e.g. 1,4. ONLY, if given, is a regular expression:
# only runs whose label matches it run. Each run appends a JSON line to
# OUT_DIR/results.jsonl; a failed run is listed in OUT_DIR/failures.txt and the suite
# goes on.
set -euo pipefail
OUT=$1 MAIN_CODE=$2 STEPS=$3 WARMUP=$4 GPU_COUNTS=$5 ONLY=${6:-}
PY=/workspace/.venv/bin/python
LIB_CODE=/opt/samudra-code
BENCH=$LIB_CODE/experiments/library_gpu_benchmarks
DATA=/ddn/scratch/nyu/amerose/data/v2026-09
mkdir -p "$OUT"
LIB_COMMIT=$(cat "$OUT/LIB_COMMIT") MAIN_COMMIT=$(cat "$OUT/MAIN_COMMIT")

# run LABEL GPUS MODEL CODE COMMIT CONFIG DATA_ROOT [CONFIG_OVERRIDES...]
run() {
  local label=$1 gpus=$2 model=$3 code=$4 commit=$5 config=$6 root=$7
  shift 7
  [[ -z $ONLY || $label =~ $ONLY ]] || return 0
  echo "== $label on $gpus GPU(s), $(date -Is)"
  if ! PYTHONPATH=$code/src CODE_COMMIT=$commit BENCH_MODEL=$model BENCH_LABEL=$label \
    BENCH_STEPS=$STEPS BENCH_WARMUP=$WARMUP BENCH_OUT=$OUT/results.jsonl \
    $PY -m torch.distributed.run --standalone --nproc_per_node="$gpus" \
    "$BENCH/bench.py" "$BENCH/$config" --experiment.data_root="$root" \
    --experiment.base_output_dir="$OUT/runs" --experiment.name="$label-$gpus" \
    --backend=nccl "$@"; then
    echo "$label $gpus" | tee -a "$OUT/failures.txt"
  fi
}

for gpus in ${GPU_COUNTS//,/ }; do
  run samudra2-main-python "$gpus" samudra2 "$MAIN_CODE" "$MAIN_COMMIT" train.yaml "$DATA/om4_onedeg"
  run samudra2-library-python "$gpus" samudra2 "$LIB_CODE" "$LIB_COMMIT" train.yaml "$DATA/om4_onedeg"
  run samudra2-main-rust "$gpus" samudra2 "$MAIN_CODE" "$MAIN_COMMIT" train_rust.yaml "$DATA/om4_onedeg_rust"
  run samudra2-library-rust "$gpus" samudra2 "$LIB_CODE" "$LIB_COMMIT" train_rust.yaml "$DATA/om4_onedeg_rust"
  run convlstm-library-rust "$gpus" convlstm "$LIB_CODE" "$LIB_COMMIT" train_rust.yaml "$DATA/om4_onedeg_rust"
  # The conservative column predicts one step from one state.
  run column-library-rust "$gpus" column "$LIB_CODE" "$LIB_COMMIT" train_rust.yaml "$DATA/om4_onedeg_rust" \
    --data.input_steps=1 --data.output_steps=1
done
echo "== done, $(date -Is)"
