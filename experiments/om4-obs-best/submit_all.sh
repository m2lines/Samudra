#!/bin/bash
# SPDX-FileCopyrightText: 2026 Samudra Authors
# SPDX-License-Identifier: Apache-2.0
# Submit the base arms, the whole-state arm, and the forks that start from each base
# arm's main.pt once it finishes. Run on the Beta login node from anywhere.
# Usage: submit_all.sh <run_root> <code_dir> <source data root>
set -euo pipefail
root=${1:?run root} code=${2:?code dir} data=${3:?data root}
export OOB_RUN_ROOT=$root OOB_CODE=$code OOB_DATA_ROOT=$data
train=$code/experiments/om4-obs-best/train.sbatch
submit() { sbatch --parsable --output="$root/logs/%x-%j.out" "$@"; }
a=$(submit --job-name=oob-om4obs "$train" om4obs)
b=$(submit --job-name=oob-obs "$train" obs)
w=$(submit --job-name=oob-om4obs-whole "$train" om4obs-whole)
af=$(submit --job-name=oob-om4obs-ft --time=12:00:00 --dependency=afterok:"$a" \
  "$train" om4obs-ft "$root/om4obs/saved_nets/main.pt")
bf=$(submit --job-name=oob-obs-ft --time=12:00:00 --dependency=afterok:"$b" \
  "$train" obs-ft "$root/obs/saved_nets/main.pt")
ar=$(submit --job-name=oob-om4obs-rehearsal --time=06:00:00 --dependency=afterok:"$a" \
  "$train" om4obs-rehearsal "$root/om4obs/saved_nets/main.pt")
echo "code $(basename "$code") base $a $b whole $w ft $af $bf rehearsal $ar" | tee -a "$root/logs/jobs.txt"
