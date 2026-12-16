#!/bin/bash
# SPDX-FileCopyrightText: 2026 Samudra Authors
# SPDX-License-Identifier: Apache-2.0
# Copy OM4 to node-local NVMe and build a data root there; print its path.
# OM4.zarr is ~380k uncompressed one-frame files: from /projects an OM4 update spends
# 60-90 s opening them, locally a few seconds. The path is fixed, so run manifests
# (which record resolved paths) match across jobs and forks can resume.
# Usage: stage_data.sh <source data root>
set -euo pipefail
src=${1:?source data root}
dst=/tmp/oob-data
if [[ ! -f $dst/STAGED ]]; then
  rm -rf "$dst" && mkdir -p "$dst/om4_onedeg/OM4.zarr"
  ln -s "$src/obs" "$dst/obs"
  ln -s "$src/cm4_onedeg" "$dst/cm4_onedeg"
  om4=$(readlink -f "$src/om4_onedeg/OM4.zarr")
  for name in OM4_means.zarr OM4_stds.zarr OM4_increment_rms.zarr; do
    cp -rL "$src/om4_onedeg/$name" "$dst/om4_onedeg/$name"
  done
  cp "$om4"/.z* "$dst/om4_onedeg/OM4.zarr/"
  ls "$om4" | xargs -P 48 -I{} cp -r "$om4/{}" "$dst/om4_onedeg/OM4.zarr/{}"
  diff <(cd "$om4" && find . -type f | sort | xargs stat -c '%n %s') \
       <(cd "$dst/om4_onedeg/OM4.zarr" && find . -type f | sort | xargs stat -c '%n %s') \
    > /dev/null || { echo "OM4 copy differs from source" >&2; exit 1; }
  touch "$dst/STAGED"
fi
echo "$dst"
