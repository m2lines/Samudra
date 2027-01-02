#!/bin/bash
# SPDX-FileCopyrightText: 2026 Samudra Authors
# SPDX-License-Identifier: Apache-2.0
# Copy OM4 and the daily observation archive to node-local NVMe and build a data
# root there; print its path. OM4.zarr is ~380k uncompressed one-frame files: from
# /projects an OM4 update spends 60-90 s opening them, locally ~1 s. Replay and
# multi-month examples read the daily archive (26 GB, 33k files) the same way.
# The path is fixed and copies keep mtimes, so run manifests (which record resolved
# daily paths and file mtimes) match across jobs and forks can resume.
# Usage: stage_data.sh <source data root>
set -euo pipefail
src=${1:?source data root}
dst=/tmp/oob-data
if [[ ! -f $dst/STAGED-v2 ]]; then
  rm -rf "$dst" && mkdir -p "$dst/om4_onedeg/OM4.zarr" "$dst/obs/daily"
  for item in "$src"/obs/*; do
    [[ $(basename "$item") == daily ]] || ln -s "$item" "$dst/obs/$(basename "$item")"
  done
  daily=$(readlink -f "$src/obs/daily")
  ls "$daily" | xargs -P 16 -I{} cp -r --preserve=timestamps "$daily/{}" "$dst/obs/daily/{}"
  diff <(cd "$daily" && find . -type f | sort | xargs stat -c '%n %s %Y') \
       <(cd "$dst/obs/daily" && find . -type f | sort | xargs stat -c '%n %s %Y') \
    > /dev/null || { echo "Daily copy differs from source" >&2; exit 1; }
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
  touch "$dst/STAGED-v2"
fi
echo "$dst"
