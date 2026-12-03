#!/bin/bash
# SPDX-FileCopyrightText: 2026 Samudra Authors
#
# SPDX-License-Identifier: Apache-2.0

# One-off backfill: write OM4_increment_rms.zarr beside each v2026-09 OM4
# dataset, over the full record that the published means and stds cover. The
# averaged datasets' record runs 1958-01-03 to 2022-12-29 (interval midpoints);
# the snapshots' runs 1958-01-06 to 2023-01-01 (interval ends).
# Run from the repository root on the Torch login node:
#   bash experiments/increment_rms_backfill/submit.sh twodeg            # pilot
#   bash experiments/increment_rms_backfill/submit.sh onedeg halfdeg quarterdeg
#   VARIANTS=snapshots bash experiments/increment_rms_backfill/submit.sh twodeg
set -euo pipefail

BASE="s3://m2lines-pubs/Samudra/v2026-09"
LOGS="/scratch/${USER}/agent-logs"
mkdir -p "${LOGS}"

if (( $# )); then resolutions=("$@"); else resolutions=(twodeg onedeg halfdeg quarterdeg); fi
read -r -a variants <<< "${VARIANTS:-averaged filter snapshots}"
for res in "${resolutions[@]}"; do
  for kind in "${variants[@]}"; do
    case "${kind}" in
      averaged) variant="" ;;
      filter|snapshots) variant="_${kind}" ;;
      *) echo "Unknown variant ${kind}" >&2; exit 2 ;;
    esac
    name="om4_${res}${variant}"
    if [[ "${variant}" == _snapshots ]]; then
      interval="--start 1958-01-06 --end 2023-01-01"
    else
      interval="--start 1958-01-03 --end 2022-12-29"
    fi
    case "${res}" in
      quarterdeg) mem=240G; cpus=32; hours=24 ;;  # 2°'s chunk count, 64x the bytes
      *) mem=120G; cpus=16; hours=12 ;;
    esac
    NORM_ARGS="--statistics increment_rms ${interval}" \
      OUTPUT_PATH="${BASE}/${name}/OM4.zarr" REPO_DIR="${PWD}" \
      /opt/slurm/bin/sbatch --parsable --job-name="irms-${name}" \
      --cpus-per-task="${cpus}" --mem="${mem}" --time="${hours}:00:00" \
      --output="${LOGS}/irms-${name}-%j.out" \
      --export=ALL scripts/slurm_make_norm_om4.sbatch | sed "s/^/${name}\t/"
  done
done
