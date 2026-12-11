# SPDX-FileCopyrightText: 2026 Samudra Authors
#
# SPDX-License-Identifier: Apache-2.0

"""Write an LLC store's increment RMS, for ``model.residual: {scale: increment_rms}``.

OM4's increment RMS comes from ``ocean_preprocessing.make_norm_datasets``. LLC
stores embed their means and stds, so this writes the increment RMS in the same
layout (``U_increment_rms(k)``, ..., ``Eta_increment_rms(one)``) to
``<stem>_increment_rms.zarr`` beside the store, where an LLC source looks for it.
Give the training interval: the RMS covers every change between consecutive
stored steps in it.

    uv run python scripts/llc_increment_rms.py LLC4320_samudra_1deg.zarr \\
        --start 2011-09-13T00:00 --end 2012-09-13T23:00
"""

import argparse
import datetime
import sys
from pathlib import Path

import xarray as xr

from samudra.utils.llc import llc_increment_rms


def write(store: Path, start: str, end: str, output: Path | None = None) -> Path:
    output = output or store.with_name(f"{store.stem}_increment_rms{store.suffix}")
    if output.exists():
        raise FileExistsError(f"{output} exists; remove it to recompute")
    data = xr.open_zarr(store).sel(time=slice(start, end))
    if not data.sizes.get("time", 0):
        raise ValueError(f"[{start}, {end}] selects no timestamps from {store}")
    result = llc_increment_rms(data).compute()
    result.attrs.update(
        {
            "m2lines/date_created": datetime.datetime.now().isoformat(),
            "m2lines/cli_args": " ".join(sys.argv),
            "normalization_source": str(store),
            "normalization_start": str(data.time.values[0]),
            "normalization_end": str(data.time.values[-1]),
            # The RMS averages the changes between the steps, one fewer.
            "normalization_steps": data.sizes["time"] - 1,
            "normalization_method": "root-mean-square one-step change over finite "
            "wet-ocean samples, weighted by wet_area",
            # Read by samudra, which rejects an increment RMS averaged otherwise.
            "over": "wet",
        }
    )
    result.to_zarr(output)  # Zarr v2, as every store here.
    return output


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("store", type=Path)
    parser.add_argument("--start", required=True, help="First training timestamp")
    parser.add_argument("--end", required=True, help="Last training timestamp")
    parser.add_argument("--output", type=Path, help="Default: beside the store")
    args = parser.parse_args()
    print(write(args.store, args.start, args.end, args.output))


if __name__ == "__main__":
    main()
