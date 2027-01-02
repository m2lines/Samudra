# SPDX-FileCopyrightText: 2026 Samudra Authors
#
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pandas as pd
import pytest
import xarray as xr
from ocean_preprocessing.stored_anomalies import main

from samudra.utils.data import compute_anomalies


def write_source(root):
    rng = np.random.default_rng(0)
    time = pd.date_range("2000-01-03", periods=146, freq="5D")
    data = xr.Dataset(
        {"hfds": (("time", "y", "x"), rng.normal(size=(146, 3, 4)).astype("f4"))},
        coords={"time": time},
    )
    data.to_zarr(root / "OM4.zarr", zarr_format=2)
    data.mean().to_zarr(root / "OM4_means.zarr", zarr_format=2)
    data.std().to_zarr(root / "OM4_stds.zarr", zarr_format=2)
    (root / "OM4_increment_rms.zarr").mkdir()


def stores(root) -> tuple[xr.Dataset, xr.Dataset, xr.Dataset]:
    data, means, stds = (
        xr.open_zarr(root / f"OM4{suffix}.zarr", chunks=None)
        for suffix in ("", "_means", "_stds")
    )
    return data, means, stds


def test_staged_stores_hold_what_the_python_reader_derives(tmp_path):
    source, output = tmp_path / "source", tmp_path / "staged"
    source.mkdir()
    write_source(source)

    main(source, output)

    expected = compute_anomalies(*stores(source), anomalies_vars=("hfds_anomalies",))
    staged = stores(output)
    for want, got in zip(expected, staged, strict=True):
        np.testing.assert_array_equal(
            got["hfds_anomalies"].values, want["hfds_anomalies"].values
        )
        assert got["hfds_anomalies"].attrs["m2lines/derived_from"] == str(source)
    # The Python reader leaves a stored channel alone, so both loaders agree.
    rederived = compute_anomalies(*staged, anomalies_vars=("hfds_anomalies",))
    for want, got in zip(staged, rederived, strict=True):
        xr.testing.assert_identical(got, want)
    np.testing.assert_array_equal(staged[0].hfds.values, expected[0].hfds.values)
    assert (output / "OM4_increment_rms.zarr").resolve() == (
        source / "OM4_increment_rms.zarr"
    )
    assert not (source / "OM4.zarr" / "hfds_anomalies").exists()


def test_staging_refuses_a_store_that_already_holds_the_channel(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    write_source(source)
    main(source, tmp_path / "once")
    with pytest.raises(FileExistsError, match="already stores"):
        main(tmp_path / "once", tmp_path / "twice")
    with pytest.raises(ValueError, match="stage it elsewhere"):
        main(source, source / "staged")
