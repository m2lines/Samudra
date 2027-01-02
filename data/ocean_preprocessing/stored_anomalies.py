#!/usr/bin/env python3

# SPDX-FileCopyrightText: 2026 Samudra Authors
#
# SPDX-License-Identifier: Apache-2.0

"""Store anomaly channels in a copy of a local dataset, for Samudra's Rust loader.

Samudra's Python reader derives channels such as ``hfds_anomalies`` (``hfds``
minus its day-of-year climatology) when it opens a dataset, and the Rust loader
reads only stored arrays. This writes each channel, and its mean and standard
deviation, into a copy of the data and statistics stores, so ``loading.type:
rust`` can train on the ``tau_hfds_hfds_anom`` boundary set.

    python -m ocean_preprocessing.stored_anomalies SOURCE_DIR OUTPUT_DIR

SOURCE_DIR holds ``OM4.zarr``, ``OM4_means.zarr`` and ``OM4_stds.zarr`` (see
``--stem``). The copy links every array of the source rather than copying it,
and links every other entry of SOURCE_DIR, such as ``OM4_increment_rms.zarr``,
unchanged, so it costs only the new channels. Point ``experiment.data_root`` at
OUTPUT_DIR, and keep SOURCE_DIR in place. Both must be local: the Rust loader
reads only local stores.

The channels come from ``samudra.utils.data.compute_anomalies``, the function
the Python reader derives them with, over the source read without Dask as the
reader reads it. So the stored values are exactly what the reader would derive,
and, since it leaves a stored channel alone, both loaders read the same values.
That also means the climatology and the statistics cover the whole record, land
included, unlike ``make_norm_datasets``'s, and that ``hfds`` and its anomaly are
held in memory (about 20 GB each at 1/4 degree).
"""

from __future__ import annotations

import argparse
import datetime
import json
import sys
import tempfile
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import xarray as xr
import zarr
from numcodecs import Blosc

from ocean_preprocessing.utils import get_git_url_hash
from samudra.utils.data import compute_anomalies


def store_channels(
    source: Path, target: Path, derived: xr.Dataset, attrs: dict[str, str]
) -> None:
    """Link ``source``'s entries into a new store at ``target``, and write
    ``derived``'s variables there as Zarr v2 arrays carrying ``attrs``.
    """
    stored = [str(name) for name in derived.data_vars if (source / str(name)).exists()]
    if stored:
        raise FileExistsError(f"{source} already stores {stored}")
    target.mkdir()
    for entry in source.iterdir():
        if entry.name != ".zmetadata":
            (target / entry.name).symlink_to(entry.resolve())
    for name, values in derived.data_vars.items():
        # Written array by array: writing the store through xarray would also
        # write its attributes, which are links into the source.
        array = zarr.open_array(
            str(target / str(name)),
            mode="w",
            shape=values.shape,
            chunks=(1, *values.shape[1:]) if values.ndim else (),
            dtype=values.dtype,
            fill_value=np.nan,
            # As ocean_preprocessing.utils.zstd_encoding compresses fields.
            compressor=Blosc(cname="zstd", clevel=5, shuffle=Blosc.SHUFFLE)
            if values.ndim
            else None,
        )
        array[...] = values.values
        array.attrs.update({**attrs, "_ARRAY_DIMENSIONS": list(values.dims)})
    consolidated = source / ".zmetadata"
    if consolidated.exists():
        metadata = json.loads(consolidated.read_text())
        for name in derived.data_vars:
            for key in (".zarray", ".zattrs"):
                metadata["metadata"][f"{name}/{key}"] = json.loads(
                    (target / str(name) / key).read_text()
                )
        (target / ".zmetadata").write_text(json.dumps(metadata))


def main(
    source: Path,
    output: Path,
    *,
    stem: str = "OM4",
    variables: Sequence[str] = ("hfds_anomalies",),
) -> None:
    """Stage ``source`` at ``output`` with ``variables`` stored."""
    if output.exists():
        raise FileExistsError(output)
    if output.resolve().is_relative_to(source.resolve()):
        # The copy links every entry of the source, which would include itself.
        raise ValueError(f"{output} is inside {source}: stage it elsewhere")
    names = list(variables)
    stores = [f"{stem}{suffix}.zarr" for suffix in ("", "_means", "_stds")]
    data, means, stds = (xr.open_zarr(source / store, chunks=None) for store in stores)
    derived = [ds[names] for ds in compute_anomalies(data, means, stds, tuple(names))]
    attrs = {
        # Provenance, as the pipeline records it on the stores it writes.
        "m2lines/samudra_git_hash": get_git_url_hash(),
        "m2lines/date_created": datetime.datetime.now().isoformat(),
        "m2lines/cli_args": " ".join(sys.argv),
        "m2lines/derived_from": str(source),
        "m2lines/derived_by": "samudra.utils.data.compute_anomalies",
    }

    with tempfile.TemporaryDirectory(dir=output.parent) as temporary:
        staged = Path(temporary) / output.name
        staged.mkdir()
        for store, dataset in zip(stores, derived, strict=True):
            store_channels(source / store, staged / store, dataset, attrs)
        for entry in source.iterdir():
            if entry.name not in stores:
                (staged / entry.name).symlink_to(entry.resolve())
        # Check the write before the copy appears at ``output``.
        for store, dataset in zip(stores, derived, strict=True):
            reopened = xr.open_zarr(staged / store, chunks=None)
            for name in names:
                np.testing.assert_array_equal(
                    reopened[name].values, dataset[name].values
                )
        staged.rename(output)
    print(f"Stored {', '.join(names)} in {output}.")


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("source_dir", type=Path, help="local directory of the stores")
    parser.add_argument("output_dir", type=Path, help="new local directory to create")
    parser.add_argument("--stem", default="OM4", help="store name stem (default: OM4)")
    parser.add_argument(
        "--variables",
        nargs="+",
        default=["hfds_anomalies"],
        help="anomaly channels to store (default: hfds_anomalies)",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    main(args.source_dir, args.output_dir, stem=args.stem, variables=args.variables)
