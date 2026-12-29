#!/bin/bash
# SPDX-FileCopyrightText: 2026 Samudra Authors
#
# SPDX-License-Identifier: Apache-2.0
#
# Forecast trained runs over the inference window (2014-10-10 to 2022-12-24,
# about 600 five-day steps) from each run's EMA weights, on one Beta GPU in the
# test QOS. Each forecast writes RUN/forecast-8yr/predictions.zarr. Run on a
# Beta login node from a clean checkout:
#
#   bash experiments/lstm-vs-samudra2/launch_forecast.sh RUN:ARM[:CKPT[:LABEL]] ...
#
# e.g. lstm-vs-samudra2-q1-control-3d0ad7f4b:control. CKPT is a file in
# RUN/saved_nets/, ema_ckpt.pt by default; any other is a training checkpoint
# whose EMA weights are used. LABEL names the output directory, RUN/LABEL:
# forecast-8yr for ema_ckpt.pt, forecast-8yr-<CKPT without .pt> otherwise. ARM
# may differ from the run's own (mem's weights run as reset zero the state every
# call). A memory arm also logs its cells' state, to RUN/LABEL/state-stats.csv.
# An existing output directory is refused.
#
# The forecast reads the run's saved config.yaml, which names its model type and
# the plugin that registers it, so any question's runs forecast the same way
# (SCRIPT no longer picks one). ARM sets only whether memory carries: reset and
# markov run with --model.carry=false, mem, latent, anchored and rolled with
# --model.carry=true.
set -euo pipefail
export PATH=/cm/local/apps/slurm/current/bin:$PATH
SCR=/ddn/scratch/nyu/$USER
CODE_DIR=$(git -C "$(dirname "$0")" rev-parse --show-toplevel)
CODE_COMMIT=$(git -C "$CODE_DIR" rev-parse HEAD)
DATA_ROOT=$SCR/data/v2026-09/om4_onedeg_rust
RUNS=$SCR/runs
LOGS=$SCR/agent-logs
test -z "$(git -C "$CODE_DIR" status --porcelain)"
(($# > 0))

for spec in "$@"; do
  IFS=: read -r run arm ckpt label <<<"$spec"
  ckpt=${ckpt:-ema_ckpt.pt}
  if [[ $ckpt == ema_ckpt.pt ]]; then ema="" default=forecast-8yr
  else ema=--ema default=forecast-8yr-${ckpt%.pt}; fi
  label=${label:-$default}
  weights=$RUNS/$run/saved_nets/$ckpt
  out=$RUNS/$run/$label
  test -n "$arm" && test -e "$weights" && test -e "$RUNS/$run/config.yaml" && test ! -e "$out"
  case $arm in
    control) carry="" ;;
    reset | markov) carry=--model.carry=false ;;
    mem | latent | anchored | rolled) carry=--model.carry=true ;;
    *) echo "unknown arm $arm" >&2; exit 2 ;;
  esac
  stats=""
  [[ $arm == control ]] || stats="--state-stats $out/state-stats.csv"
  args="$RUNS/$run/config.yaml --weights $weights --out $out $ema $stats -- \
--experiment.name=forecast-$run-$label --experiment.data_root=$DATA_ROOT \
--experiment.base_output_dir=$RUNS/forecasts --experiment.wandb.mode=disabled $carry"
  CODE_DIR="$CODE_DIR" CODE_COMMIT="$CODE_COMMIT" SCRIPT=forecast ARGS="$args" \
    sbatch --parsable --account=ny_lz1955_multiscale --partition=beta_test --qos=test \
    --gres=gpu:1 --time=01:00:00 --job-name="forecast-$run-$label" --output="$LOGS/%x-%j.out" \
    --export=ALL "$CODE_DIR/experiments/lstm-vs-samudra2/beta.sbatch"
done

