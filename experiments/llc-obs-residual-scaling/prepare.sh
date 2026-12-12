#!/bin/bash
# SPDX-FileCopyrightText: 2026 Samudra Authors
# SPDX-License-Identifier: Apache-2.0
# Runs inside the #1037 container (prepare.sbatch): writes the six-hour increment
# RMS, then preflights the mixed residual arm for 100 updates. Beta's test QOS
# (the only one under four GPUs) was full, so this takes one standard node; the
# 5-day observation normalization refit for OM4 v2026-09 (#1077) shares it, from
# a main checkout at /main-code.
set -euo pipefail
python=/workspace/.venv/bin/python
: "${SCREEN_INCREMENT_RMS:?}" "${REFIT_OBS:?}" "${REFIT_OM4:?}"
(cd /main-code && PYTHONPATH=/main-code/src PYTHONUNBUFFERED=1 "$python" \
  data/prepare_observation_normalization.py "$REFIT_OBS" --om4 "$REFIT_OM4") \
  > "$SCREEN_RUN_ROOT/logs/obs-normalization-refit.log" 2>&1 &
refit=$!
if [[ ! -f "$SCREEN_INCREMENT_RMS" ]]; then
  PYTHONPATH=/spike-code/src PYTHONUNBUFFERED=1 "$python" -m samudra.observations.snapshot_increments \
    /spike-code/experiments/llc-observation-six-hour/long-mixed.yaml "$SCREEN_INCREMENT_RMS"
fi
SCREEN_STOP_AFTER=100 bash /spike-code/experiments/llc-obs-residual-scaling/run_screen.sh \
  mixed-residual preflight-mixed-residual
wait "$refit"
echo "refit finished"
