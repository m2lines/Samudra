#!/bin/bash
# SPDX-FileCopyrightText: 2026 Samudra Authors
#
# SPDX-License-Identifier: Apache-2.0
#
# After the fine-tune: evaluate each stage-end checkpoint and score it. Runs
# inside the container (beta_job.sbatch MODE=bash) on a 4-GPU node.
#
#   beta_post.sh NAME TRUTH_DIR
#
# NAME is the training run under $OUTPUT_BASE; TRUTH_DIR holds the unstaged
# OM4.zarr used for scoring. For each stage end (epochs 6, 12, ..., 36), it
# writes the EMA weights as an inference checkpoint, rolls out eight years with
# samudra.eval (four at a time, one per GPU), then scores every rollout's OHC
# trends, yearly heat content and SST/SSS drift against OM4.
set -euo pipefail
NAME=$1
TRUTH=$2/OM4.zarr
: "${OUTPUT_BASE:?}" "${DATA_ROOT:?}"
PY=/workspace/.venv/bin/python
EXP=/opt/samudra-code/experiments/delta_norm_main_controls
NETS=$OUTPUT_BASE/$NAME/saved_nets
OUT=$OUTPUT_BASE/$NAME-scores
mkdir -p "$OUT"

epochs=(6 12 18 24 30 36)
for e in "${epochs[@]}"; do
  [[ -e $NETS/ema_ckpt_$e.pt ]] || $PY "$EXP/scoring/ema_from_ckpt.py" "$NETS/ckpt_$e.pt" "$NETS/ema_ckpt_$e.pt"
done
# The last stage end is the final epoch, whose EMA weights train.py also saved.
$PY - "$NETS/ema_ckpt_36.pt" "$NETS/ema_ckpt.pt" <<'EOF'
import sys, torch
a, b = (torch.load(p, map_location="cpu", weights_only=False) for p in sys.argv[1:])
assert a["epoch"] == b["epoch"], (a["epoch"], b["epoch"])
bad = [k for k in a["model"] if not torch.equal(a["model"][k], b["model"][k])]
assert not bad, f"{len(bad)} tensors differ, e.g. {bad[:3]}"
print("ema_ckpt_36.pt matches ema_ckpt.pt")
EOF

run_eval() {  # epoch gpu
  local e=$1 gpu=$2
  [[ -e $OUTPUT_BASE/$NAME-eval-ep$e/predictions.zarr/.zmetadata ]] && return 0
  CUDA_VISIBLE_DEVICES=$gpu $PY -m samudra.eval "$EXP/onedeg_2to1_late_long_ft/eval.yaml" \
    --ckpt_path="$NETS/ema_ckpt_$e.pt" --experiment.name="$NAME-eval-ep$e" \
    --experiment.data_root="$DATA_ROOT" --experiment.base_output_dir="$OUTPUT_BASE" \
    --experiment.wandb.mode=disabled --backend=cuda > "$OUT/eval-ep$e.log" 2>&1
}
pids=()
for i in "${!epochs[@]}"; do
  run_eval "${epochs[$i]}" $((i % 4)) &
  pids+=($!)
  if (( ${#pids[@]} == 4 )); then
    for p in "${pids[@]}"; do wait "$p"; done
    pids=()
  fi
done
for p in "${pids[@]}"; do wait "$p"; done

runs=()
for e in "${epochs[@]}"; do runs+=("ep$e=$OUTPUT_BASE/$NAME-eval-ep$e"); done
export OMP_NUM_THREADS=16
pids=()
for s in ohc_trends:ohc ohc_yearly:ohc_yearly drift_stats:drift; do
  $PY "$EXP/scoring/${s%%:*}.py" "$TRUTH" "$OUT/${s##*:}.json" "${runs[@]}" > "$OUT/${s##*:}.log" 2>&1 &
  pids+=($!)
done
for p in "${pids[@]}"; do wait "$p"; done
echo "scores in $OUT"
