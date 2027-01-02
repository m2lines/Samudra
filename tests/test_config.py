# SPDX-FileCopyrightText: 2026 Samudra Authors
#
# SPDX-License-Identifier: Apache-2.0


import pathlib
from typing import ClassVar

import cftime
import numpy as np
import pytest
import torch
import yaml
from pydantic import ValidationError

from samudra.config import (
    AdamConfig,
    AdamWConfig,
    Cm4DataSourceConfig,
    CpuDataLoadingConfig,
    DataConfig,
    EvalConfig,
    GlobePaddingConfig,
    GpuDataLoadingConfig,
    IncrementsConfig,
    JulianDate,
    LlcDataSourceConfig,
    LlcTimeConfig,
    Om4DataSourceConfig,
    Om4TimeConfig,
    RolloutValidationConfig,
    RustDataLoadingConfig,
    SamudraConfig,
    SamudraMiniConfig,
    SamudraMultiConfig,
    StatesConfig,
    TrainConfig,
)
from samudra.config_schema import get_pydantic_models
from samudra.utils.location import LocalLocation, S3Location, UnresolvedLocation
from tests.conftest import DEFAULT_CONFIG, TEST_CONFIGS_DIR
from tests.llc_fixtures import write_coarse_llc_dataset


def om4_source_config(**kwargs) -> Om4DataSourceConfig:
    return Om4DataSourceConfig(
        train_time=Om4TimeConfig(
            start=JulianDate("1975-01-03"), end=JulianDate("2013-09-30")
        ),
        val_time=Om4TimeConfig(
            start=JulianDate("2013-10-05"), end=JulianDate("2014-10-05")
        ),
        **{
            "data_location": UnresolvedLocation(path="data.zarr"),
            "data_means_location": UnresolvedLocation(path="means.zarr"),
            "data_stds_location": UnresolvedLocation(path="stds.zarr"),
            **kwargs,
        },
    )


@pytest.mark.parametrize(
    "data_location, expected_means",
    [
        (
            UnresolvedLocation(path="om4_onedeg/OM4.zarr"),
            UnresolvedLocation(path="om4_onedeg/OM4_means.zarr"),
        ),
        (
            LocalLocation(path=pathlib.Path("/data/om4_onedeg/OM4.zarr")),
            LocalLocation(path=pathlib.Path("/data/om4_onedeg/OM4_means.zarr")),
        ),
        (
            S3Location(
                bucket="m2lines-pubs", path="Samudra/v2026-09/om4_onedeg/OM4.zarr"
            ),
            S3Location(
                bucket="m2lines-pubs", path="Samudra/v2026-09/om4_onedeg/OM4_means.zarr"
            ),
        ),
    ],
)
def test_statistics_default_to_the_release_naming_convention(
    data_location, expected_means
):
    source = om4_source_config(
        data_location=data_location, data_means_location=None, data_stds_location=None
    )
    assert source.statistic_locations()["means"] == expected_means
    # Filled in at validation, so a saved run config records the stores used.
    assert source.data_means_location == expected_means
    explicit = UnresolvedLocation(path="elsewhere/means.zarr")
    overridden = om4_source_config(
        data_location=data_location, data_means_location=explicit
    )
    assert overridden.statistic_locations()["means"] == explicit


@pytest.mark.parametrize("path", [".", "", "./"])
def test_statistics_beside_a_path_without_a_name_need_explicit_locations(path):
    with pytest.raises(ValidationError, match="set its location explicitly"):
        om4_source_config(
            data_location=UnresolvedLocation(path=path),
            data_means_location=None,
            data_stds_location=None,
        )


def test_llc_statistics_default_to_the_data_store():
    # The LLC producer embeds *_mean and *_std arrays in its data store.
    source = LlcDataSourceConfig.model_validate(
        {
            "train_time": {
                "start": "2011-09-13T00:00:00Z",
                "end": "2012-09-13T23:00:00Z",
            },
            "val_time": {
                "start": "2012-09-14T00:00:00Z",
                "end": "2012-11-15T14:00:00Z",
            },
            "data_location": "LLC4320.zarr",
        }
    )
    assert source.statistic_locations() == {
        "means": UnresolvedLocation(path="LLC4320.zarr"),
        "stds": UnresolvedLocation(path="LLC4320.zarr"),
    }


def test_data_config_rejects_legacy_num_workers_field():
    with pytest.raises(ValidationError, match="num_workers"):
        DataConfig.model_validate(
            {
                "sources": [
                    {
                        "type": "om4",
                        "train_time": {
                            "start": "1975-01-03",
                            "end": "2013-09-30",
                        },
                        "val_time": {
                            "start": "2013-10-05",
                            "end": "2014-10-05",
                        },
                        "data_location": "data.zarr",
                        "data_means_location": "means.zarr",
                        "data_stds_location": "stds.zarr",
                    }
                ],
                "num_workers": 4,
            }
        )


def test_rollout_validation_config_disables_via_null_train_field():
    with open(TEST_CONFIGS_DIR / DEFAULT_CONFIG) as f:
        cfg = TrainConfig.model_validate(yaml.safe_load(f))

    assert cfg.rollout_validation is None


def test_rollout_validation_config_rejects_zero_model_steps():
    with pytest.raises(ValidationError, match="rollout_validation.model_steps"):
        RolloutValidationConfig(model_steps=0)


def test_rollout_validation_config_accepts_nested_horizon_options():
    cfg = RolloutValidationConfig(
        days=[30, 90],
        model_steps=12,
        steps_forward=3,
        frequency=5,
    )

    assert cfg.days == [30, 90]
    assert cfg.model_steps == 12
    assert cfg.steps_forward == 3
    assert cfg.frequency == 5


def test_data_config_defaults_to_cpu_loading():
    cfg = DataConfig(sources=[om4_source_config()])

    assert isinstance(cfg.loading, CpuDataLoadingConfig)
    assert cfg.loading.num_workers == 4
    assert isinstance(cfg.sources[0], Om4DataSourceConfig)


def test_data_config_accepts_rust_loading():
    cfg = DataConfig(
        sources=[om4_source_config()],
        loading=RustDataLoadingConfig(
            prefetch_batches=3,
            max_concurrent_reads=12,
            prefetch_to_device=False,
        ),
    )

    assert isinstance(cfg.loading, RustDataLoadingConfig)
    assert cfg.loading.prefetch_batches == 3
    assert cfg.loading.max_concurrent_reads == 12
    assert cfg.loading.prefetch_to_device is False


@pytest.mark.parametrize("field", ["pin_mem", "concurrent_compute"])
def test_rust_loading_rejects_pytorch_options(field):
    with pytest.raises(ValidationError, match=field):
        RustDataLoadingConfig.model_validate({field: True})


@pytest.mark.parametrize("field", ["prefetch_batches", "max_concurrent_reads"])
def test_rust_loading_requires_positive_bounds(field):
    with pytest.raises(ValidationError, match=field):
        RustDataLoadingConfig.model_validate({field: 0})


def test_rust_loading_rejects_non_local_locations_before_open(tmp_path):
    source = om4_source_config()
    source.data_location = S3Location(bucket="example", path="data.zarr")
    cfg = DataConfig(sources=[source], loading=RustDataLoadingConfig())

    with pytest.raises(ValueError, match="requires local data"):
        cfg.build(LocalLocation(path=tmp_path), include_inference=False)


def test_rust_loading_rejects_a_source_it_cannot_read_when_the_config_loads():
    class OpaqueConfig(Om4DataSourceConfig):
        native_readable: ClassVar[bool] = False

    source = OpaqueConfig.model_validate(om4_source_config().model_dump())
    DataConfig(sources=[source])  # The Python loaders read any source.
    with pytest.raises(ValidationError, match="reads only OM4-family stores"):
        DataConfig(sources=[source], loading=RustDataLoadingConfig())


def test_data_config_output_steps_default_and_override():
    default = DataConfig(sources=[om4_source_config()])
    explicit = DataConfig(sources=[om4_source_config()], input_steps=2)
    one_step = DataConfig(sources=[om4_source_config()], input_steps=2, output_steps=1)

    assert default.input_steps == explicit.input_steps == 2
    assert default.output_steps == explicit.output_steps == 2
    assert one_step.output_steps == 1


def test_data_config_rejects_legacy_hist_field():
    with pytest.raises(ValidationError, match="hist"):
        DataConfig.model_validate({"sources": [om4_source_config()], "hist": 1})


def test_data_config_rejects_more_outputs_than_inputs():
    with pytest.raises(ValidationError, match="cannot exceed"):
        DataConfig(sources=[om4_source_config()], input_steps=2, output_steps=3)


def test_om4_dataset_config_retains_selected_variable_keys():
    cfg = om4_source_config(
        prognostic_vars_key="thetao_1",
        boundary_vars_key="hfds",
    )

    assert cfg.prognostic_vars_key == "thetao_1"
    assert cfg.boundary_vars_key == "hfds"


def test_data_source_time_configs_use_native_types():
    om4_time = Om4TimeConfig.model_validate(
        {"start": "2011-09-10", "end": "2011-09-20"}
    )
    llc_time = LlcTimeConfig.model_validate(
        {"start": "2011-09-10T14:00:00+02:00", "end": "2011-09-20T18:00:00Z"}
    )

    assert isinstance(om4_time.start.datetime, cftime.datetime)
    assert om4_time.start.datetime.calendar == "julian"
    assert str(om4_time.start) == "2011-09-10"
    assert isinstance(llc_time.start, np.datetime64)
    assert llc_time.start == np.datetime64("2011-09-10T12:00:00", "ns")
    assert llc_time.model_dump(mode="json")["start"].endswith("Z")


def test_llc_time_config_serializes_as_safe_yaml():
    time = LlcTimeConfig.model_validate(
        {"start": "2011-09-10T12:00:00Z", "end": "2011-09-20T12:00:00Z"}
    )

    serialized = yaml.dump(time.model_dump())

    assert yaml.safe_load(serialized) == {
        "start": "2011-09-10T12:00:00.000000000Z",
        "end": "2011-09-20T12:00:00.000000000Z",
    }


@pytest.mark.parametrize("kwargs", [{}, {"inference_time": None}])
def test_data_source_inference_time_is_optional(kwargs):
    assert om4_source_config(**kwargs).inference_time is None


def test_data_source_inference_time_rejects_multiple_ranges():
    time = {"start": "2014-10-10", "end": "2014-10-20"}
    with pytest.raises(ValidationError):
        om4_source_config(inference_time=[time, time])


def test_data_source_time_fields_are_immutable():
    source = om4_source_config(
        inference_time=Om4TimeConfig(
            start=JulianDate("2014-10-10"), end=JulianDate("2014-10-20")
        )
    )
    replacement = Om4TimeConfig(
        start=JulianDate("1980-01-01"), end=JulianDate("1981-01-01")
    )

    assert isinstance(source.inference_time, Om4TimeConfig)
    with pytest.raises(ValidationError, match="Field is frozen"):
        source.inference_time = replacement
    with pytest.raises(ValidationError, match="Instance is frozen"):
        source.inference_time.start = JulianDate("1980-01-01")
    with pytest.raises(ValidationError, match="Field is frozen"):
        source.train_time = replacement
    with pytest.raises(ValidationError, match="Instance is frozen"):
        source.train_time.start = JulianDate("1980-01-01")


def test_om4_time_config_accepts_julian_leap_day():
    time = Om4TimeConfig.model_validate({"start": "1900-02-29", "end": "1900-03-01"})

    assert str(time.start) == "1900-02-29"


def test_llc_time_config_rejects_date_only():
    with pytest.raises(ValidationError, match="should have timezone info"):
        LlcTimeConfig.model_validate({"start": "2011-09-10", "end": "2011-09-20"})


def test_llc_time_config_requires_utc_offset():
    with pytest.raises(ValidationError, match="should have timezone info"):
        LlcTimeConfig.model_validate(
            {"start": "2011-09-10T12:00:00", "end": "2011-09-20T18:00:00Z"}
        )


def test_data_config_accepts_llc_dataset_type():
    source = LlcDataSourceConfig.model_validate(
        {
            "train_time": {
                "start": "2011-09-13T00:00:00Z",
                "end": "2012-09-13T23:00:00Z",
            },
            "val_time": {
                "start": "2012-09-14T00:00:00Z",
                "end": "2012-11-15T14:00:00Z",
            },
            "data_location": "data.zarr",
            "data_means_location": "data.zarr",
            "data_stds_location": "data.zarr",
        }
    )
    assert source.grid_type == "gaussian"
    assert source.prognostic_vars_key == "all"
    assert len(source.build_layout().prognostic_var_names) == 205
    assert source.build_layout().boundary_var_names == [
        "oceTAUX",
        "oceTAUY",
        "oceQnet",
        "oceFWflx",
    ]


@pytest.mark.parametrize(
    "val_start, overlaps",
    [
        ("2012-09-13T22:00:00Z", True),
        ("2012-09-13T23:00:00Z", True),
        ("2012-09-14T00:00:00Z", False),
    ],
)
def test_llc_inclusive_split_boundaries(val_start, overlaps):
    values = {
        "train_time": {"start": "2011-09-13T00:00:00Z", "end": "2012-09-13T23:00:00Z"},
        "val_time": {"start": val_start, "end": "2012-11-15T14:00:00Z"},
        "data_location": "data.zarr",
        "data_means_location": "data.zarr",
        "data_stds_location": "data.zarr",
    }
    if overlaps:
        with pytest.raises(ValidationError, match="Training time range.*overlaps"):
            LlcDataSourceConfig.model_validate(values)
    else:
        LlcDataSourceConfig.model_validate(values)


def test_data_source_rejects_overlapping_time_splits():
    with pytest.raises(ValidationError, match="Training time range.*overlaps"):
        Om4DataSourceConfig(
            train_time=Om4TimeConfig(
                start=JulianDate("1975-01-03"), end=JulianDate("2013-09-30")
            ),
            val_time=Om4TimeConfig(
                start=JulianDate("2013-01-01"), end=JulianDate("2014-10-05")
            ),
            data_location=UnresolvedLocation(path="data.zarr"),
            data_means_location=UnresolvedLocation(path="means.zarr"),
            data_stds_location=UnresolvedLocation(path="stds.zarr"),
        )


@pytest.mark.parametrize("source_class", [Om4DataSourceConfig, Cm4DataSourceConfig])
@pytest.mark.parametrize(
    "val_start,val_end,overlaps",
    [
        ("2000-01-11", "2000-01-21", True),  # shared training end
        ("2000-01-01", "2000-01-06", True),  # shared training start
        ("2000-01-11", "2000-01-11", True),  # single shared timestamp
        ("2000-01-08", "2000-01-16", True),  # interior overlap
        ("2000-01-16", "2000-01-21", False),  # next five-day sample
        ("1999-12-27", "2000-01-01", False),  # disjoint earlier range
    ],
)
def test_ocean_source_splits_use_inclusive_endpoints(
    source_class: type[Om4DataSourceConfig] | type[Cm4DataSourceConfig],
    val_start: str,
    val_end: str,
    overlaps: bool,
) -> None:
    config = {
        "train_time": {"start": "2000-01-06", "end": "2000-01-11"},
        "val_time": {"start": val_start, "end": val_end},
        "data_location": "data.zarr",
        "data_means_location": "means.zarr",
        "data_stds_location": "stds.zarr",
    }
    if overlaps:
        with pytest.raises(ValidationError, match="Training time range.*overlaps"):
            source_class.model_validate(config)
    else:
        source_class.model_validate(config)


def test_data_config_builds_llc_source_from_local_files(tmp_path):
    write_coarse_llc_dataset(tmp_path)
    cfg = DataConfig.model_validate(
        {
            "sources": [
                {
                    "type": "llc",
                    "prognostic_vars_key": "single_1",
                    "boundary_vars_key": "single_1",
                    "train_time": {
                        "start": "2011-09-13T00:00:00Z",
                        "end": "2011-09-13T01:00:00Z",
                    },
                    "val_time": {
                        "start": "2011-09-13T02:00:00Z",
                        "end": "2011-09-13T03:00:00Z",
                    },
                    "inference_time": {
                        "start": "2011-09-13T00:00:00Z",
                        "end": "2011-09-13T01:00:00Z",
                    },
                    "data_location": "data.zarr",
                    "data_means_location": "data.zarr",
                    "data_stds_location": "data.zarr",
                }
            ],
        }
    )

    container = cfg.build(LocalLocation(path=tmp_path), include_inference=True).bundle
    source = container.train_sources[0]
    source_data, _, _ = source._xarray_datasets_for_testing()

    assert source.data_layout.prognostic_var_names == ["Theta_0"]
    assert "Theta_0" in source_data.variables
    assert "mask_0" in source_data.variables
    assert "face" not in source_data.dims
    assert source_data["Theta_0"].dims == ("time", "lat", "lon")
    assert source_data["mask_0"].dims == ("lat", "lon")
    assert source_data["Theta_0"].shape == (2, 3, 4)
    assert np.issubdtype(source.time.dtype, np.datetime64)
    assert container.train_sources[0].time.size == 2
    assert container.val_sources[0].time.size == 2
    assert container.inference_source is not None
    assert container.inference_source.time.size == 2

    training_container = cfg.build(
        LocalLocation(path=tmp_path), include_inference=False
    ).bundle
    assert training_container.inference_source is None
    assert training_container.train_sources[0].time.size == 2
    assert training_container.val_sources[0].time.size == 2

    without_inference = (
        cfg.model_copy(
            update={
                "sources": [cfg.sources[0].model_copy(update={"inference_time": None})]
            }
        )
        .build(LocalLocation(path=tmp_path), include_inference=True)
        .bundle
    )
    assert without_inference.inference_source is None
    assert without_inference.train_sources[0].time.size == 2
    assert without_inference.val_sources[0].time.size == 2

    sliced = source.slice_time(
        LlcTimeConfig(
            start=np.datetime64("2011-09-13T00:00:00", "ns"),
            end=np.datetime64("2011-09-13T01:00:00", "ns"),
        )
    )
    assert sliced.time.size == 2


def test_data_config_rejects_multiple_data_layouts(tmp_path):
    write_coarse_llc_dataset(tmp_path)
    source = {
        "type": "llc",
        "train_time": {
            "start": "2011-09-13T00:00:00Z",
            "end": "2011-09-13T01:00:00Z",
        },
        "val_time": {
            "start": "2011-09-13T02:00:00Z",
            "end": "2011-09-13T03:00:00Z",
        },
        "data_location": "data.zarr",
        "data_means_location": "data.zarr",
        "data_stds_location": "data.zarr",
        "prognostic_vars_key": "single_1",
    }
    cfg = DataConfig.model_validate(
        {
            "sources": [
                source,
                source | {"prognostic_vars_key": "all"},
            ]
        }
    )

    with pytest.raises(ValueError, match="same data layout"):
        cfg.build(LocalLocation(path=tmp_path), include_inference=False)


def test_data_config_accepts_gpu_loading():
    cfg = DataConfig.model_validate(
        {
            "sources": [
                {
                    "type": "om4",
                    "train_time": {
                        "start": "1975-01-03",
                        "end": "2013-09-30",
                    },
                    "val_time": {
                        "start": "2013-10-05",
                        "end": "2014-10-05",
                    },
                    "data_location": "data.zarr",
                    "data_means_location": "means.zarr",
                    "data_stds_location": "stds.zarr",
                }
            ],
            "loading": {
                "type": "gpu",
                "kvikio_task_size": 32 * 1024 * 1024,
                "kvikio_num_threads": 4,
            },
        }
    )

    assert isinstance(cfg.loading, GpuDataLoadingConfig)
    assert cfg.loading.kvikio_task_size == 32 * 1024 * 1024
    assert cfg.loading.kvikio_num_threads == 4


def test_data_config_accepts_loader_version_from_saved_run_configs():
    cfg = DataConfig.model_validate(
        {
            "sources": [
                {
                    "type": "om4",
                    "train_time": {
                        "start": "1975-01-03",
                        "end": "2013-09-30",
                    },
                    "val_time": {
                        "start": "2013-10-05",
                        "end": "2014-10-05",
                    },
                    "data_location": "data.zarr",
                    "data_means_location": "means.zarr",
                    "data_stds_location": "stds.zarr",
                }
            ],
            # Saved run configs carry the only loader version there was.
            "loader_version": "om4-torch",
        }
    )

    assert "loader_version" not in cfg.model_dump()


def test_data_config_rejects_unknown_loader_version():
    with pytest.raises(ValueError, match="loader_version"):
        DataConfig.model_validate(
            {"sources": [{"data_location": "data.zarr"}], "loader_version": "dask"}
        )


def test_train_config_allows_cli_override_for_cpu_loading_options(tmp_path):
    config_path = TEST_CONFIGS_DIR / "train_default.yaml"

    cfg = TrainConfig.from_yaml_and_cli(
        [
            str(config_path),
            "--experiment.data_root",
            str(tmp_path),
            "--experiment.base_output_dir",
            str(tmp_path / "outputs"),
            "--data.loading.num_workers",
            "2",
            "--data.loading.pin_mem",
            "false",
            "--data.loading.concurrent_compute",
            "true",
        ]
    )

    assert isinstance(cfg.data.loading, CpuDataLoadingConfig)
    assert cfg.data.loading.num_workers == 2
    assert cfg.data.loading.pin_mem is False
    assert cfg.data.loading.concurrent_compute is True


def test_get_pydantic_models_collects_loading_variants():
    models = get_pydantic_models(TrainConfig)

    assert models["CpuDataLoadingConfig"] is CpuDataLoadingConfig
    assert models["GpuDataLoadingConfig"] is GpuDataLoadingConfig


@pytest.mark.parametrize(
    "preset",
    sorted(
        path
        for path in (pathlib.Path(__file__).parents[1] / "src/samudra/configs").glob(
            "*/eval.yaml"
        )
    ),
    ids=lambda path: path.parent.name,
)
def test_shipped_eval_presets_load(preset: pathlib.Path):
    """Every shipped eval preset must parse and satisfy its own validators.

    The presets are what an installed user runs by name, and they carry
    cross-field rules -- an `observations` block requires `save_zarr` -- that
    nothing else exercises. Without this, a preset could stop validating and
    only a real eval job would notice.
    """
    EvalConfig.from_yaml_and_cli([str(preset)])


@pytest.mark.parametrize(
    "preset",
    sorted(
        (pathlib.Path(__file__).parents[1] / "src/samudra/configs").glob("*/train.yaml")
    ),
    ids=lambda path: path.parent.name,
)
def test_shipped_train_presets_load(preset: pathlib.Path):
    if preset.parent.name == "observations":
        from samudra.observations.config import ObservationTrainConfig

        ObservationTrainConfig.from_yaml_and_cli([str(preset)])
        return
    TrainConfig.from_yaml_and_cli([str(preset)])


def test_saved_train_config_reloads_to_an_equal_config(tmp_path):
    """Training saves its config so the run can be reproduced from it.

    A structured local location holds a `pathlib.Path`, which must not be
    written as a Python-specific YAML tag that the loader rejects.
    """
    cfg = TrainConfig.from_yaml_and_cli(["samudra_om4/train.yaml"])
    cfg.data.sources[0].data_location = LocalLocation(
        path=pathlib.Path("/scratch/om4/OM4.zarr")
    )
    path = tmp_path / "config.yaml"

    cfg.save_yaml(path)

    assert TrainConfig.from_yaml_and_cli([str(path)]) == cfg


def test_rust_loading_rejects_derived_channels_before_opening_data(
    tmp_path, monkeypatch
):
    source = om4_source_config(boundary_vars_key="tau_hfds_hfds_anom")
    cfg = DataConfig(sources=[source], loading=RustDataLoadingConfig())

    def unexpected_open(*args, **kwargs):
        pytest.fail("Unsupported native config opened data before validation")

    monkeypatch.setattr(LocalLocation, "open", unexpected_open)
    with pytest.raises(ValueError, match="only when stored in the data, means"):
        cfg.build(LocalLocation(path=tmp_path), include_inference=False)


def test_rust_loading_reads_derived_channels_stored_in_every_store(tmp_path):
    """Rust can't derive hfds_anomalies, but it can read it once stored.

    It must be stored in the data and both statistics stores; a channel missing
    from any of them would otherwise reach the reader unnormalized or unread.
    """
    source = om4_source_config(boundary_vars_key="tau_hfds_hfds_anom")
    backend = RustDataLoadingConfig().build_source_backend()
    stores = {
        role: LocalLocation(path=tmp_path / f"{role}.zarr")
        for role in ("data", "means", "stds")
    }

    def validate():
        backend.validate_source(
            data_location=stores["data"],
            means_location=stores["means"],
            stds_location=stores["stds"],
            source_type="om4",
            native_readable=source.native_readable,
            data_layout=source.build_layout(),
        )

    for role in ("data", "means"):
        (stores[role].path / "hfds_anomalies").mkdir(parents=True)
        (stores[role].path / "hfds_anomalies" / ".zarray").write_text("{}")
    with pytest.raises(ValueError, match="only when stored in the data, means"):
        validate()

    (stores["stds"].path / "hfds_anomalies").mkdir(parents=True)
    (stores["stds"].path / "hfds_anomalies" / ".zarray").write_text("{}")
    validate()


def test_rollout_checkpoint_selection_requires_supported_validation():
    with open(TEST_CONFIGS_DIR / DEFAULT_CONFIG) as f:
        data = yaml.safe_load(f)
    data["validation_score"] = "rollout_rmse"
    with pytest.raises(ValidationError, match="requires rollout_validation"):
        TrainConfig.model_validate(data)
    data["rollout_validation"] = {"days": [360]}
    assert TrainConfig.model_validate(data).validation_score == "rollout_rmse"
    data["data"]["sources"] *= 2
    with pytest.raises(ValidationError, match="requires a single data source"):
        TrainConfig.model_validate(data)


def test_validation_loss_score_rejects_dynamic_weighting():
    value = TrainConfig.from_yaml_and_cli(
        [str(TEST_CONFIGS_DIR / DEFAULT_CONFIG)]
    ).model_dump()
    value.update(loss={"type": "dynamic"}, validation_score="validation_loss")
    with pytest.raises(ValidationError, match="dynamically weighted"):
        TrainConfig.model_validate(value)
    value["validation_score"] = "one_step_rmse"
    assert TrainConfig.model_validate(value).validation_score == "one_step_rmse"


def test_multi_source_preset_uses_one_step_rmse():
    cfg = TrainConfig.from_yaml_and_cli(["samudra_multi_om4/train.yaml"])
    assert cfg.validation_score == "one_step_rmse"


def _train_config(**overrides) -> TrainConfig:
    with open(TEST_CONFIGS_DIR / DEFAULT_CONFIG) as f:
        raw = yaml.safe_load(f)
    return TrainConfig.model_validate({**raw, **overrides})


@pytest.mark.parametrize(
    "overrides",
    [
        {"steps": [{"length": 1, "from_epoch": 2}]},
        {"steps": [{"length": 1}, {"length": 2}]},
        {
            "steps": [
                {"length": 1},
                {"length": 2, "from_epoch": 9},
                {"length": 4, "from_epoch": 9},
            ]
        },
        {"steps": 0},
        {"steps": [{"length": 1}, {"length": 2, "from_epoch": 3, "batch_size": 0}]},
        {"steps": [1, 2], "step_transition": []},
        {"steps": 4, "step_transition": [3]},
    ],
    ids=[
        "first-stage-after-epoch-1",
        "later-stage-without-from_epoch",
        "from_epoch-not-increasing",
        "zero-length",
        "zero-stage-batch",
        "legacy-transitions-wrong-count",
        "transitions-with-new-form-steps",
    ],
)
def test_train_config_rejects_inconsistent_curriculum(overrides):
    with pytest.raises(ValidationError):
        _train_config(**overrides)


def test_stage_at_follows_from_epoch_and_defaults_to_top_level_batch():
    cfg = _train_config(
        epochs=100,
        batch_size=4,
        gradient_accumulation_steps=1,
        steps=[
            {"length": 1},
            {"length": 16, "from_epoch": 30, "batch_size": 2},
            {"length": 32, "from_epoch": 40, "gradient_accumulation_steps": 4},
        ],
    )

    def resolved(epoch):
        stage = cfg.stage_at(epoch)
        return stage.length, stage.batch_size, stage.gradient_accumulation_steps

    assert resolved(1) == resolved(29) == (1, 4, 1)
    assert resolved(30) == resolved(39) == (16, 2, 1)
    assert resolved(40) == resolved(10_000) == (32, 4, 4)
    with pytest.raises(ValueError, match="1-based"):
        cfg.stage_at(0)


def test_legacy_parallel_lists_mean_the_same_stages():
    with pytest.warns(FutureWarning, match="step_transition"):
        legacy = _train_config(epochs=100, steps=[1, 4, 8], step_transition=[20, 30])
    stages = _train_config(
        epochs=100,
        steps=[
            {"length": 1},
            {"length": 4, "from_epoch": 20},
            {"length": 8, "from_epoch": 30},
        ],
    )
    assert legacy.steps == stages.steps


@pytest.mark.parametrize(
    "arg,lengths",
    [
        ("--steps=64", [64]),
        ('--steps=[{"length": 1}, {"length": 4, "from_epoch": 20}]', [1, 4]),
    ],
)
def test_cli_sets_steps_as_a_length_or_stages(arg, lengths):
    cfg = TrainConfig.from_yaml_and_cli([str(TEST_CONFIGS_DIR / DEFAULT_CONFIG), arg])
    assert [stage.length for stage in cfg.steps.stages] == lengths


def test_new_form_steps_over_an_old_config_drop_its_empty_step_transition():
    # An old YAML (`steps: [4]`, `step_transition: []`) with a `--steps=64` override.
    cfg = _train_config(steps=64, step_transition=[])
    assert [stage.length for stage in cfg.steps.stages] == [64]


def test_stage_after_the_last_epoch_warns():
    with pytest.warns(UserWarning, match="never run"):
        _train_config(epochs=10, steps=[{"length": 1}, {"length": 4, "from_epoch": 11}])


@pytest.mark.parametrize(
    "residual,expected",
    [
        (True, IncrementsConfig()),
        (False, StatesConfig()),
        ({"scale": "increment_rms"}, IncrementsConfig(scale="increment_rms")),
    ],
)
def test_the_old_residual_setting_is_the_target_it_meant(residual, expected):
    assert SamudraConfig.model_validate({"residual": residual}).target == expected
    with pytest.raises(ValidationError, match="not both"):
        SamudraConfig.model_validate({"residual": residual, "target": "states"})


def test_pred_residuals_true_names_its_replacement_and_false_is_the_default():
    with pytest.raises(ValidationError, match="replaced by model.target"):
        SamudraConfig.model_validate({"pred_residuals": True})
    # Saved run configs spell out the old default.
    target = SamudraConfig.model_validate({"pred_residuals": False}).target
    assert target == StatesConfig()


@pytest.mark.parametrize(
    "use_bfloat16,precision",
    [(True, "bf16"), (False, "fp32"), ("false", "fp32"), ("true", "bf16")],
)
def test_use_bfloat16_is_a_deprecated_spelling_of_precision(use_bfloat16, precision):
    with pytest.warns(FutureWarning, match="model.precision"):
        config = SamudraConfig.model_validate({"use_bfloat16": use_bfloat16})
    assert config.precision == precision
    with pytest.warns(FutureWarning):
        SamudraConfig.model_validate(
            {"use_bfloat16": use_bfloat16, "precision": precision}
        )
    other = "fp32" if precision == "bf16" else "bf16"
    with pytest.raises(ValidationError, match="set model.precision only"):
        SamudraConfig.model_validate({"use_bfloat16": use_bfloat16, "precision": other})


@pytest.mark.parametrize(
    "preset,expected",
    [
        ("samudra_mini_om4", SamudraMiniConfig),
        ("samudra_multi_om4", SamudraMultiConfig),
    ],
)
def test_presets_with_the_old_unet_settings_infer_their_model(preset, expected):
    # The presets set `last_kernel_size: 3` and `pad: circular`, and no type.
    cfg = TrainConfig.from_yaml_and_cli([f"{preset}/train.yaml"])
    assert type(cfg.model) is expected


def test_a_unet_setting_a_model_does_not_read_fails_unless_the_old_default():
    with pytest.raises(ValidationError, match="doesn't read it"):
        SamudraMiniConfig.model_validate({"last_kernel_size": 5})
    # The old default however spelled: from the command line, or as saved now.
    SamudraMiniConfig.model_validate(
        {
            "last_kernel_size": "3",
            "add_3d_coordinates": "false",
            "pad": {"mode": "circular"},
        }
    )


@pytest.mark.parametrize("pad", ["reflect", {"mode": "reflect"}])
def test_a_padding_mode_alone_is_the_globe_padding_with_that_mode(pad):
    config = SamudraConfig.model_validate({"pad": pad})
    assert config.pad == GlobePaddingConfig(mode="reflect")


@pytest.mark.parametrize("target", ["states", "increments"])
def test_a_nonzero_land_fill_needs_an_increments_target(target):
    with open(TEST_CONFIGS_DIR / DEFAULT_CONFIG) as f:
        values = yaml.safe_load(f)
    values["data"]["masked_fill_value"] = -1.0
    values["model"] = {**values["model"], "target": target}
    if target == "states":
        with pytest.raises(ValidationError, match="writes 0 on land"):
            TrainConfig.model_validate(values)
    else:
        TrainConfig.model_validate(values)


def test_the_old_data_stride_setting_is_data_strides(tmp_path):
    with open(TEST_CONFIGS_DIR / DEFAULT_CONFIG) as f:
        values = yaml.safe_load(f)
    old = TrainConfig.model_validate({**values, "data_stride": [1, 2]})
    assert old.data.strides == [1, 2]
    same = {**values, "data_stride": [2], "data": {**values["data"], "strides": ["2"]}}
    assert TrainConfig.model_validate(same).data.strides == [2]
    for set_strides, old_strides in (([2], [1]), ([1], [2])):
        with pytest.raises(ValidationError, match="set one"):
            TrainConfig.model_validate(
                {
                    **values,
                    "data_stride": old_strides,
                    "data": {**values["data"], "strides": set_strides},
                }
            )
    # A data config built in code keeps its sources.
    data = DataConfig.model_validate(values["data"])
    built = TrainConfig.model_validate({**values, "data": data, "data_stride": [2]})
    assert built.data.strides == [2] and built.data.sources == data.sources
    with pytest.raises(ValidationError, match="set one"):
        TrainConfig.model_validate(
            {
                **values,
                "data": data.model_copy(update={"strides": [1]}),
                "data_stride": [2],
            }
        )
    # A config that spells it the old way is overridden the old way.
    path = tmp_path / "old.yaml"
    path.write_text(yaml.safe_dump({**values, "data_stride": [1]}))
    cfg = TrainConfig.from_yaml_and_cli([str(path), "--data_stride=[1,2]"])
    assert cfg.data.strides == [1, 2]
    with pytest.raises(ValidationError, match="pass --data_stride"):
        TrainConfig.from_yaml_and_cli([str(path), "--data.strides=[1,2]"])


def test_optimizer_config_builds_the_optimizer_it_describes():
    parameter = torch.nn.Parameter(torch.zeros(1))
    default = AdamConfig().build(1e-3)([parameter])
    assert type(default) is torch.optim.Adam
    assert default.defaults == torch.optim.Adam([parameter], lr=1e-3).defaults

    adamw = AdamWConfig(betas=(0.9, 0.95), weight_decay=0.1)
    group = adamw.build(2e-4)([parameter]).param_groups[0]
    assert (group["lr"], group["betas"], group["weight_decay"]) == (
        2e-4,
        (0.9, 0.95),
        0.1,
    )


def test_a_use_bfloat16_that_is_not_a_bool_is_an_error():
    with pytest.raises(ValidationError, match="bool"):
        SamudraConfig.model_validate({"use_bfloat16": "nonsense"})


@pytest.mark.parametrize("from_cli", [False, True])
def test_validation_every_updates_loads_from_yaml_and_the_command_line(
    tmp_path, from_cli
):
    with open(TEST_CONFIGS_DIR / DEFAULT_CONFIG) as f:
        values = yaml.safe_load(f)
    args = ["--validation_every.updates", "10"] if from_cli else []
    if not from_cli:
        values["validation_every"] = {"updates": 10}
    path = tmp_path / "train.yaml"
    path.write_text(yaml.safe_dump(values))

    cfg = TrainConfig.from_yaml_and_cli([str(path), *args])

    assert (cfg.validation_every.epochs, cfg.validation_every.updates) == (None, 10)


def test_an_include_names_a_bundled_preset_unless_a_file_is_there(tmp_path):
    config = tmp_path / "train.yaml"
    config.write_text("data: !include data/om4.yaml\n")
    bundled = pathlib.Path(__file__).parents[1] / "src/samudra/configs/data/om4.yaml"

    def load() -> object:
        with open(config) as f:
            return yaml.safe_load(f)["data"]

    assert load() == yaml.safe_load(bundled.read_text())
    (tmp_path / "data").mkdir()
    (tmp_path / "data/om4.yaml").write_text("local: true\n")
    assert load() == {"local": True}
    config.write_text("data: !include data/missing.yaml\n")
    with pytest.raises(FileNotFoundError, match="data/missing.yaml"):
        load()
