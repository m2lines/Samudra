#!/bin/bash
# SPDX-FileCopyrightText: 2026 Samudra Authors
#
# SPDX-License-Identifier: Apache-2.0

# One-off backfill: write OM4_increment_rms.zarr beside each v2026-09 OM4
# dataset, over the full record that the published means and stds cover.
# Run from the repository root on the Torch login node:
#   bash experiments/increment_rms_backfill/submit.sh twodeg            # pilot
#   bash experiments/increment_rms_backfill/submit.sh onedeg halfdeg quarterdeg
set -euo pipefail

BASE="s3://m2lines-pubs/Samudra/v2026-09"
LOGS="/scratch/${USER}/agent-logs"
mkdir -p "${LOGS}"
export NORM_ARGS="--statistics increment_rms --start 1958-01-03 --end 2022-12-29"

if (( $# )); then resolutions=("$@"); else resolutions=(twodeg onedeg halfdeg quarterdeg); fi
for res in "${resolutions[@]}"; do
  for variant in "" _filter _snapshots; do
    name="om4_${res}${variant}"
    case "${res}" in
      quarterdeg) mem=240G; cpus=32 ;;
      *) mem=120G; cpus=16 ;;
    esac
    OUTPUT_PATH="${BASE}/${name}/OM4.zarr" REPO_DIR="${PWD}" \
      /opt/slurm/bin/sbatch --parsable --job-name="irms-${name}" \
      --cpus-per-task="${cpus}" --mem="${mem}" --time=12:00:00 \
      --output="${LOGS}/irms-${name}-%j.out" \
      --export=ALL scripts/slurm_make_norm_om4.sbatch | sed "s/^/${name}\t/"
  done
done
