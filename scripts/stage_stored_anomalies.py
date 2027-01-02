# SPDX-FileCopyrightText: 2026 Samudra Authors
#
# SPDX-License-Identifier: Apache-2.0

"""Stage a local OM4 dataset with stored anomaly channels for the Rust loader.

The Python reader derives channels such as ``hfds_anomalies`` (``hfds`` minus
its day-of-year climatology) when it opens a dataset; the Rust loader can only
read stored arrays. This writes the derived channel, and its mean and std, into
a copy of the data and statistics stores, so ``loading.type: rust`` can train
on ``tau_hfds_hfds_anom``. The copy links every source array rather than
copying it, so it costs only the new channel (~1 GiB at 1°).

    uv run python scripts/stage_stored_anomalies.py SOURCE_DIR OUTPUT_DIR

SOURCE_DIR holds ``OM4.zarr``, ``OM4_means.zarr`` and ``OM4_stds.zarr`` (see
``--stem``). Every other entry in it, such as ``OM4_increment_rms.zarr``, is
linked into OUTPUT_DIR unchanged. Point ``experiment.data_root`` at OUTPUT_DIR.
Since the links point into SOURCE_DIR, keep it in place.
"""

import argparse
import json
import tempfile
from pathlib import Path

import numpy as np
import xarray as xr
import zarr  # type: ignore[import-untyped]

from samudra.utils.data import compute_anomalies


def stage_store(source: Path, target: Path, derived: xr.Dataset) -> None:
    """Link ``source``'s arrays into ``target`` and store ``derived``'s variables."""
    stored = [str(name) for name in derived.data_vars if (source / str(name)).exists()]
    if stored:
        raise FileExistsError(f"{source} already stores {stored}")
    target.mkdir()
    for entry in source.iterdir():
        if entry.name != ".zmetadata":
            (target / entry.name).symlink_to(entry.resolve())
    for name, values in derived.data_vars.items():
        array = zarr.open_array(
            str(target / str(name)),
            mode="w",
            shape=values.shape,
            chunks=(1, *values.shape[1:]) if values.ndim else (),
            dtype=values.dtype,
            fill_value=np.nan,
            compressor=None,
        )
        array[...] = values.values
        array.attrs["_ARRAY_DIMENSIONS"] = list(values.dims)
    consolidated = source / ".zmetadata"
    if consolidated.exists():
        metadata = json.loads(consolidated.read_text())
        for name in derived.data_vars:
            for key in (".zarray", ".zattrs"):
                metadata["metadata"][f"{name}/{key}"] = json.loads(
                    (target / str(name) / key).read_text()
                )
        (target / ".zmetadata").write_text(json.dumps(metadata))


def main(args: argparse.Namespace) -> None:
    source, output = args.source_dir, args.output_dir
    if output.exists():
        raise FileExistsError(output)
    if output.resolve().is_relative_to(source.resolve()):
        # The copy links every entry of the source, which would include itself.
        raise ValueError(f"{output} is inside {source}: stage it elsewhere")
    names = list(args.variables)
    stores = [f"{args.stem}{suffix}.zarr" for suffix in ("", "_means", "_stds")]
    data, means, stds = (xr.open_zarr(source / store, chunks=None) for store in stores)
    derived = [ds[names] for ds in compute_anomalies(data, means, stds, tuple(names))]

    with tempfile.TemporaryDirectory(dir=output.parent) as temporary:
        staged = Path(temporary) / output.name
        staged.mkdir()
        for store, dataset in zip(stores, derived, strict=True):
            stage_store(source / store, staged / store, dataset)
        for entry in source.iterdir():
            if entry.name not in stores:
                (staged / entry.name).symlink_to(entry.resolve())

        # The Python reader skips a stored anomaly channel, so reading the
        # staged stores must return exactly what it derives from the source.
        for store, dataset in zip(stores, derived, strict=True):
            reopened = xr.open_zarr(staged / store, chunks=None)
            for name in names:
                np.testing.assert_array_equal(
                    reopened[name].values, dataset[name].values
                )
        staged.rename(output)
    print(f"Staged {', '.join(names)} in {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("source_dir", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--stem", default="OM4", help="Store name stem (OM4).")
    parser.add_argument(
        "--variables",
        nargs="+",
        default=["hfds_anomalies"],
        help="Derived channels to store (hfds_anomalies).",
    )
    main(parser.parse_args())
