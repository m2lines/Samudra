#!/bin/bash
# SPDX-FileCopyrightText: 2026 Samudra Authors
#
# SPDX-License-Identifier: Apache-2.0
#
# Score forecasts that launch_forecast.sh wrote, with the scorecard
# (samudra.metrics.scorecard), against the Samudra 2 paper model's published
# 1° scorecard. The truth and the training-split climatology come from the
# official v2026-09 store on OSN, as the paper's scorecard did. The
# climatology is built once, into $SCR/data/scorecard/, by a first job that
# the scoring jobs wait for; an existing one is reused. Run on a Beta login
# node from a clean checkout:
#
#   bash experiments/lstm-vs-samudra2/launch_score.sh RUN[:LABEL] ...
#
# Each scores RUN/LABEL (forecast-8yr by default) into RUN/LABEL/scorecard/. One
# that exists is refused. A forecast that fails the gate exits 1, so Slurm marks
# its job FAILED even though the scorecard is written.
set -euo pipefail
export PATH=/cm/local/apps/slurm/current/bin:$PATH
SCR=/ddn/scratch/nyu/$USER
CODE_DIR=$(git -C "$(dirname "$0")" rev-parse --show-toplevel)
CODE_COMMIT=$(git -C "$CODE_DIR" rev-parse HEAD)
RUNS=$SCR/runs
LOGS=$SCR/agent-logs
TRACK=om4-v2026-09-onedeg-thermo_dynamic_all
CLIM=$SCR/data/scorecard/$TRACK-climatology.zarr
CHAMPION=https://nyu1.osn.mghpcc.org/m2lines-pubs/Samudra/experiments/scorecard/$TRACK/samudra2-paper
COMMON="samudra_om4_v2/eval.yaml \
--data=@/opt/samudra-code/src/samudra/configs/scorecard/data_om4_v2026-09_onedeg.yaml \
--scorecard.track=$TRACK --scorecard.climatology_location=$CLIM"
test -z "$(git -C "$CODE_DIR" status --porcelain)"
(($# > 0))

submit() {  # submit NAME MODULE ARGS [SBATCH_OPTIONS...]
  local name=$1 module=$2 args=$3
  shift 3
  CODE_DIR="$CODE_DIR" CODE_COMMIT="$CODE_COMMIT" SCRIPT="-m $module" ARGS="$args" \
    sbatch --parsable --account=ny_lz1955_multiscale --partition=beta_test --qos=test \
    --gres=gpu:1 --time=01:00:00 --job-name="$name" --output="$LOGS/%x-%j.out" \
    --export=ALL "$@" "$CODE_DIR/experiments/lstm-vs-samudra2/beta.sbatch"
}

after=()
if [[ ! -e $CLIM ]]; then
  mkdir -p "$(dirname "$CLIM")"
  clim_job=$(submit climatology-onedeg samudra.metrics.scorecard.climatology "$COMMON \
--experiment.base_output_dir=$RUNS/forecasts --experiment.name=climatology-onedeg")
  echo "climatology: $clim_job"
  after=(--dependency=afterok:"$clim_job" --kill-on-invalid-dep=yes)
fi

for spec in "$@"; do
  IFS=: read -r run label <<<"$spec"
  label=${label:-forecast-8yr}
  test -e "$RUNS/$run/$label/predictions.zarr" && test ! -e "$RUNS/$run/$label/scorecard"
  job=$(submit "score-$run-$label" samudra.metrics.scorecard "$COMMON \
--experiment.base_output_dir=$RUNS/$run --experiment.name=$label \
--scorecard.champion=$CHAMPION" "${after[@]}")
  echo "$spec: $job"
done
