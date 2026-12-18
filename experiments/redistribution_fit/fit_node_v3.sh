#!/bin/bash
# Runs fit_redistribution.py on one Beta node: the five OM4 step pairs in parallel over its 4 GPUs.
set -euo pipefail
SCR=/ddn/scratch/nyu/amerose
S=$SCR/data/v2026-09/om4_onedeg/OM4.zarr G=$SCR/data/v2026-09/om4_onedeg_rust/om4_onedeg_closure_geometry.npz
O=$SCR/compression_baselines/fit_redistribution_v3
mkdir -p $O
for p in 0 1 2 3 4; do
  CUDA_VISIBLE_DEVICES=$((p % 4)) ONLY_PAIR=$p /workspace/.venv/bin/python $SCR/analysis/fit_redistribution_v3.py $S $G $O/pair$p.json > $O/pair$p.log 2>&1 &
done
wait
tail -n 4 $O/pair*.log
