# SPDX-FileCopyrightText: 2026 Samudra Authors
#
# SPDX-License-Identifier: Apache-2.0

import json
import shutil
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest
import xarray as xr
from numcodecs import Blosc
from ocean_preprocessing.make_norm_datasets import write_zarrs_with_retries


def test_write_zarrs_computes_every_store_at_once_with_dask_task_retries():
    stores = {}
    for name in ("means", "stds"):
        ds = Mock()
        ds.variables = {}
        ds.to_zarr.return_value = name
        stores[f"s3://test/OM4_{name}.zarr"] = ds
    client = Mock()

    write_zarrs_with_retries(stores, client, write_retries=7)

    for path, ds in stores.items():
        ds.to_zarr.assert_called_once_with(
            path,
            mode="w",
            zarr_format=2,
            consolidated=True,
            encoding={},
            compute=False,
        )
    client.compute.assert_called_once_with(["means", "stds"], retries=7, sync=True)


@pytest.mark.parametrize("statistic", ["mean", "std"])
def test_compressed_normalization_round_trip(tmp_path: Path, statistic: str) -> None:
    output = tmp_path / f"CM4_{statistic}.zarr"
    source = xr.Dataset(
        {
            "thetao": (("time", "lev"), np.array([[1, 10], [3, 20]], dtype=np.float32)),
            "wfo": ("time", np.array([2, 4], dtype=np.float32)),
        },
        coords={"lev": [5.0, 20.0], "dz": ("lev", [10.0, 20.0])},
    )
    ds = getattr(source, statistic)("time")
    ds.attrs["normalization_steps"] = 2
    for field in ds.variables.values():
        field.encoding["compressor"] = Blosc(cname="lz4")
    client = Mock()
    client.compute.side_effect = lambda tasks, **kwargs: [t.compute() for t in tasks]

    write_zarrs_with_retries({str(output): ds}, client, 5)

    assert json.loads((output / ".zgroup").read_text())["zarr_format"] == 2

    for name, field in ds.variables.items():
        metadata = json.loads((output / name / ".zarray").read_text())
        if field.ndim:
            assert metadata["compressor"]["id"] == "blosc"
            assert metadata["compressor"]["cname"] == "zstd"
            assert metadata["compressor"]["clevel"] == 5
            assert metadata["compressor"]["shuffle"] == Blosc.SHUFFLE
        else:
            # The writer explicitly leaves zero-dimensional scalars uncompressed.
            assert metadata["compressor"] is None
    with xr.open_zarr(output) as actual:
        xr.testing.assert_identical(actual.load(), ds)


def test_compact_normalization_keeps_depth_and_excludes_land() -> None:
    import numpy as np
    import xarray as xr
    from ocean_preprocessing.make_norm_datasets import normalization_fields

    source = xr.Dataset(
        {
            "thetao": (
                ("time", "lev", "y", "x"),
                [[[[1.0, 999.0]], [[10.0, 999.0]]], [[[3.0, 999.0]], [[20.0, 999.0]]]],
            ),
            "hfds": (("time", "y", "x"), [[[4.0, 999.0]], [[6.0, 999.0]]]),
        },
        coords={"wetmask": (("lev", "y", "x"), [[[True, False]], [[True, False]]])},
    )
    masked = normalization_fields(source)
    mean = masked.mean(["time", "y", "x"])
    std = masked.std(["time", "y", "x"])
    np.testing.assert_allclose(mean.thetao, [2.0, 15.0])
    np.testing.assert_allclose(std.thetao, [1.0, 5.0])
    assert mean.hfds.item() == 5.0
    assert std.hfds.item() == 1.0


def test_flat_normalization_uses_each_depth_mask() -> None:
    import xarray as xr
    from ocean_preprocessing.make_norm_datasets import normalization_fields

    source = xr.Dataset(
        {
            "thetao_1": (("time", "y", "x"), [[[999.0, 10.0]], [[999.0, 20.0]]]),
            "mask_0": (("y", "x"), [[True, True]]),
            "mask_1": (("y", "x"), [[False, True]]),
        }
    )
    masked = normalization_fields(source)
    assert set(masked.data_vars) == {"thetao_1"}
    assert masked.mean().thetao_1.item() == 15.0


@pytest.mark.parametrize("flattened", [False, True])
def test_normalization_with_depth_dependent_grid_coordinates(flattened: bool) -> None:
    import numpy as np
    import xarray as xr
    from ocean_preprocessing.make_norm_datasets import normalization_fields

    source = xr.Dataset(
        {
            "thetao": (
                ("time", "lev", "y", "x"),
                [[[[1.0, 999.0]], [[10.0, 999.0]]], [[[3.0, 999.0]], [[20.0, 999.0]]]],
                {"units": "degC"},
            ),
            "hfds": (("time", "y", "x"), [[[4.0, 999.0]], [[6.0, 999.0]]]),
        },
        coords={
            "lev": [5.0, 20.0],
            "wetmask": (("lev", "y", "x"), [[[True, False]], [[True, False]]]),
            "ocean_fraction": (("lev", "y", "x"), [[[1.0, 0.0]], [[0.5, 0.0]]]),
        },
        attrs={"grid_type": "gaussian"},
    )
    if flattened:
        for level in range(2):
            source[f"thetao_{level}"] = source.thetao.isel(lev=level, drop=True)
        source = source.drop_vars("thetao")

    masked = normalization_fields(source)
    means = masked.mean(["time", "y", "x"])
    stds = masked.std(["time", "y", "x"])
    assert masked.attrs == source.attrs
    assert means.hfds.item() == 5.0
    assert stds.hfds.item() == 1.0
    if flattened:
        assert means.thetao_0.item() == 2.0
        assert means.thetao_1.item() == 15.0
        assert stds.thetao_0.item() == 1.0
        assert stds.thetao_1.item() == 5.0
        assert masked.thetao_1.attrs["units"] == "degC"
    else:
        np.testing.assert_allclose(means.thetao, [2.0, 15.0])
        np.testing.assert_allclose(stds.thetao, [1.0, 5.0])
        xr.testing.assert_identical(masked.lev, source.lev)
        xr.testing.assert_identical(masked.ocean_fraction, source.ocean_fraction)
        assert masked.thetao.attrs["units"] == "degC"


@pytest.mark.parametrize("flattened", [False, True])
def test_increment_rms_is_wet_one_step_change_retaining_depth(flattened: bool) -> None:
    from ocean_preprocessing.make_norm_datasets import (
        increment_rms,
        normalization_fields,
    )

    # One wet and one land column; land values would dominate if counted.
    source = xr.Dataset(
        {
            "thetao": (
                ("time", "lev", "y", "x"),
                [
                    [[[1.0, 999.0]], [[10.0, -999.0]]],
                    [[[3.0, -999.0]], [[10.0, 999.0]]],
                    [[[6.0, 999.0]], [[14.0, -999.0]]],
                ],
            ),
        },
        coords={"wetmask": (("lev", "y", "x"), [[[True, False]], [[True, False]]])},
    )
    if flattened:
        for level in range(2):
            source[f"thetao_{level}"] = source.thetao.isel(lev=level, drop=True)
            source[f"mask_{level}"] = source.wetmask.isel(lev=level, drop=True)
        source = source.drop_vars(["thetao", "wetmask"])

    rms = increment_rms(normalization_fields(source))
    # Level 0 changes by 2 then 3; level 1 by 0 then 4.
    expected = [np.sqrt((4 + 9) / 2), np.sqrt((0 + 16) / 2)]
    if flattened:
        assert [rms.thetao_0.item(), rms.thetao_1.item()] == pytest.approx(expected)
    else:
        np.testing.assert_allclose(rms.thetao, expected)


def run_main(tmp_path: Path, monkeypatch, **kwargs) -> Mock:
    """Run main on a four-step store in ``tmp_path``, computing in-process."""
    import dask.distributed
    from ocean_preprocessing import make_norm_datasets

    src = tmp_path / "OM4.zarr"
    if not src.exists():
        xr.Dataset(
            {"zos": (("time", "y", "x"), np.arange(8.0).reshape(4, 1, 2))},
            coords={
                "time": np.arange(4),
                "mask_0": (("y", "x"), [[True, True]]),
            },
        ).to_zarr(src, zarr_format=2)
    client = Mock()
    client.compute.side_effect = lambda tasks, **kwargs: [t.compute() for t in tasks]
    monkeypatch.setattr(
        dask.distributed, "LocalCluster", lambda: Mock(get_client=lambda: client)
    )
    monkeypatch.setattr(make_norm_datasets, "get_git_url_hash", lambda: "hash")
    make_norm_datasets.main(str(src), **kwargs)
    return client


def test_main_writes_every_statistic_with_provenance(tmp_path: Path, monkeypatch):
    client = run_main(tmp_path, monkeypatch)

    client.compute.assert_called_once()
    for statistic in ("means", "stds", "increment_rms"):
        with xr.open_zarr(tmp_path / f"OM4_{statistic}.zarr") as stats:
            assert stats.attrs["m2lines/samudra_git_hash"] == "hash"
            assert {"m2lines/cli_args", "m2lines/date_created"} <= stats.attrs.keys()
            assert stats.zos.size == 1


def test_one_statistic_is_added_over_the_means_interval(tmp_path: Path, monkeypatch):
    run_main(tmp_path, monkeypatch, start=1, end=2)
    means_before = (tmp_path / "OM4_means.zarr" / ".zattrs").read_text()
    shutil.rmtree(tmp_path / "OM4_stds.zarr")

    run_main(tmp_path, monkeypatch, statistics=["increment_rms"])

    assert (tmp_path / "OM4_means.zarr" / ".zattrs").read_text() == means_before
    assert not (tmp_path / "OM4_stds.zarr").exists()
    with xr.open_zarr(tmp_path / "OM4_increment_rms.zarr") as rms:
        assert rms.attrs["normalization_steps"] == 1  # one increment


@pytest.mark.parametrize("statistics", [["increment_rms"], ["means", "stds"]])
def test_a_partial_rewrite_cannot_change_the_interval(
    tmp_path: Path, monkeypatch, statistics: list[str]
):
    run_main(tmp_path, monkeypatch, start=1, end=2)

    with pytest.raises(ValueError, match="were computed over"):
        run_main(tmp_path, monkeypatch, start=0, end=3, statistics=statistics)


def test_one_statistic_needs_an_interval_a_kept_store_does_not_record(
    tmp_path: Path, monkeypatch
):
    # The stds record an interval, but it can't vouch for the means.
    run_main(tmp_path, monkeypatch, start=1, end=2, statistics=["means", "stds"])
    means = tmp_path / "OM4_means.zarr"
    attrs = json.loads((means / ".zattrs").read_text())
    del attrs["normalization_start"], attrs["normalization_end"]
    (means / ".zattrs").write_text(json.dumps(attrs))
    (means / ".zmetadata").unlink()

    with pytest.raises(ValueError, match="pass --start and --end"):
        run_main(tmp_path, monkeypatch, statistics=["increment_rms"])
