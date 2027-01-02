# SPDX-FileCopyrightText: 2026 Samudra Authors
#
# SPDX-License-Identifier: Apache-2.0

import abc
import dataclasses
import datetime
import re
import warnings
from collections.abc import Callable, Iterable
from functools import cached_property, partial
from pathlib import Path
from typing import (
    TYPE_CHECKING,
    Annotated,
    Any,
    ClassVar,
    Literal,
    Self,
    TypeVar,
    assert_never,
)

import cftime
import numpy as np
import pandas as pd
import pydantic
import torch
from pydantic import (
    Field,
    PlainSerializer,
    PlainValidator,
    WithJsonSchema,
    model_validator,
)
from pydantic_settings import CliSuppress
from torch import nn
from torch.nn import GELU

from samudra.config_base import BaseConfig, TopLevelConfig
from samudra.constants import (
    DataLayout,
    GridType,
    build_llc_layout,
    build_om4_layout,
    is_rectilinear,
)
from samudra.curriculum import Curriculum, TrainStage
from samudra.emulator import Emulator, Precision
from samudra.models import NetworkSpec, Samudra, SamudraMini, SamudraMulti
from samudra.models.modules import (
    AvgPool,
    BilinearUpsample,
    CappedGELU,
    ConvBlock,
    ConvNeXtBlock,
    CoreBlock,
    CoreBlockBuilder,
    MaxPool,
    Perceiver,
    PerceiverDecoder,
    PerceiverEncoder,
    PerceiverIO,
    ReLU,
    TransposedConvUpsample,
    UNetBackbone,
)
from samudra.models.modules.augment_input import (
    Concat3dCoordinates,
    FourierFeatures2D,
    fourier_features_2d_dim,
)
from samudra.models.modules.blocks import ZonallyPeriodicBilinearUpsample
from samudra.models.modules.encoder import patch_from
from samudra.models.modules.padding import GlobePadding, Padding
from samudra.objective import Objective, Rollout
from samudra.post_train_eval import CheckpointSweep
from samudra.registry import infer_from_fields, new_registry, open_registries
from samudra.targets import Increments, ResidualScale, States, Target
from samudra.utils.data import (
    CanonicalReader,
    CanonicalSource,
    DataBundle,
    SourceSplits,
    SourceTree,
    XarrayCanonicalReader,
    compute_anomalies,
    expand_compact_levels,
    extract_wet_mask,
    flatten_masks,
    get_anomalies_vars,
    with_lat_lon_coords,
    with_level_index_vars,
)
from samudra.utils.llc import canonicalize_llc_datasets
from samudra.utils.location import (
    LocalLocation,
    Location,
    ResolvedLocation,
    S3Location,
    UnresolvedLocation,
    sibling_location,
)
from samudra.utils.loss import (
    DynamicLoss,
    GradientLoss,
    LossFnWithContext,
    LossMetric,
    loss_fn_from_metric,
)
from samudra.utils.rollout_validation import should_run_on_epoch_freq
from samudra.utils.schedule import ScheduleConfig, ScheduleSlot, register_schedule
from samudra.utils.score import ScoreMode, TargetMode, describe_mode
from samudra.utils.train import CheckpointPaths

if TYPE_CHECKING:
    from samudra.callbacks import Callback
    from samudra.data import OceanData
    from samudra.data_backend import TrainingSourceBackend
    from samudra.datasets import ModelBatch, TrainBatchLoader, TrainingWindows
    from samudra.utils.profiler import Profiler
    from samudra.utils.samplers import BatchSchedule

__all__ = [
    "ActivationType",
    "AdamConfig",
    "AdamWConfig",
    "AnyTopLevelConfig",
    "BaseConfig",
    "BaseDataSourceConfig",
    "BaseModelConfig",
    "BlockConfig",
    "BlockType",
    "CallbackConfig",
    "CallbackSlot",
    "Checkpointing",
    "Cm4DataSourceConfig",
    "Cm4TimeConfig",
    "CpuDataLoadingConfig",
    "DataConfig",
    "DataLoadingConfig",
    "DataSourceConfig",
    "DDPConfig",
    "DecoderConfig",
    "DistributedConfig",
    "DownSamplingBlocks",
    "DynamicLossConfig",
    "EncoderConfig",
    "EvalBackendConfig",
    "EvalConfig",
    "ExperimentConfig",
    "GlobePaddingConfig",
    "GpuDataLoadingConfig",
    "GradientLossConfig",
    "IncrementsConfig",
    "InferenceDataLoadingConfig",
    "JulianDate",
    "JulianDateConfig",
    "LegacyMSELossConfig",
    "LlcDataSourceConfig",
    "LlcDatetimeConfig",
    "LlcTimeConfig",
    "LocalLocation",
    "Location",
    "LossConfig",
    "LossSlot",
    "MAELossConfig",
    "MetricLossConfig",
    "ModelSlot",
    "MSEDiffWeightedLossConfig",
    "MSELossConfig",
    "MSEMAELossConfig",
    "NoLeapDate",
    "NoLeapDateConfig",
    "NormType",
    "ObjectiveConfig",
    "ObjectiveSlot",
    "ObsMetricsConfig",
    "Om4DataSourceConfig",
    "Om4FamilyDataSourceConfig",
    "Om4TimeConfig",
    "OptimizerConfig",
    "OptimizerSlot",
    "PaddingConfig",
    "PaddingSlot",
    "PerceiverConfig",
    "PerceiverImpl",
    "PostTrainEvalCliConfig",
    "PostTrainEvalConfig",
    "ProfilerConfig",
    "register_callback",
    "register_data_source",
    "register_loss",
    "register_model",
    "register_objective",
    "register_optimizer",
    "register_padding",
    "register_schedule",
    "register_target",
    "ResolvedLocation",
    "RolloutCurriculum",
    "RolloutObjectiveConfig",
    "RolloutStage",
    "RolloutValidationConfig",
    "RustDataLoadingConfig",
    "S3Location",
    "SamudraConfig",
    "SamudraMiniConfig",
    "SamudraMultiConfig",
    "ScheduleConfig",
    "ScheduleSlot",
    "ScoreMode",
    "ScoreMonitor",
    "SearchRunConfig",
    "StatesConfig",
    "TargetConfig",
    "TargetMode",
    "TargetSlot",
    "TimeConfig",
    "TopLevelConfig",
    "TrainBackendConfig",
    "TrainConfig",
    "UNetBackboneConfig",
    "UnresolvedLocation",
    "UpSamplingBlocks",
    "ValidationEvery",
    "ValidationScoreConfig",
    "ValidationScoreName",
    "WandBConfig",
]


class WandBConfig(BaseConfig):
    mode: Literal["online", "disabled"] = "disabled"
    project: str = "default"
    entity: str = "ocean_emulators"
    group: str | None = None
    tags: list[str] | None = None
    notes: str | None = None


class JulianDate:
    """Represents a Julian date as a cftime.datetime at noon on the relevant day.

    This is the format the OM4 data uses, so we match that here.
    TODO(jder): probably worth asserting the date format when opening the data.
    """

    datetime: cftime.datetime

    def __init__(self, value: str):
        parsed = cftime.datetime.strptime(value, "%Y-%m-%d", calendar="julian")
        self.datetime = parsed.replace(hour=12)

    def __str__(self) -> str:
        return self.datetime.strftime("%Y-%m-%d")

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, JulianDate):
            return NotImplemented
        return self.datetime == other.datetime

    def __hash__(self) -> int:
        return hash(self.datetime)


def _julian_date_validator(value: str | JulianDate) -> JulianDate:
    return JulianDate(value) if isinstance(value, str) else value


JulianDateConfig = Annotated[
    JulianDate,
    PlainValidator(_julian_date_validator),
    PlainSerializer(JulianDate.__str__),
    WithJsonSchema({"type": "string", "format": "date"}),
]


class NoLeapDate:
    """A CM4 simulation date at midnight on the 365-day calendar."""

    datetime: cftime.datetime

    def __init__(self, value: str) -> None:
        self.datetime = cftime.datetime.strptime(value, "%Y-%m-%d", calendar="noleap")

    def __str__(self) -> str:
        return self.datetime.strftime("%Y-%m-%d")

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, NoLeapDate):
            return NotImplemented
        return self.datetime == other.datetime

    def __hash__(self) -> int:
        return hash(self.datetime)


def _no_leap_date_validator(value: str | NoLeapDate) -> NoLeapDate:
    return NoLeapDate(value) if isinstance(value, str) else value


NoLeapDateConfig = Annotated[
    NoLeapDate,
    PlainValidator(_no_leap_date_validator),
    PlainSerializer(NoLeapDate.__str__),
    WithJsonSchema({"type": "string", "format": "date"}),
]


# We reuse pydantic's AwareDatetime to match JSONSchema's expected RFC3339 format
_aware_datetime_adapter = pydantic.TypeAdapter(pydantic.AwareDatetime)


def _datetime64_validator(value: str | np.datetime64) -> np.datetime64:
    if isinstance(value, np.datetime64):
        return value.astype("datetime64[ns]")
    parsed = _aware_datetime_adapter.validate_python(value)
    utc = parsed.astimezone(datetime.UTC).replace(tzinfo=None)
    return np.datetime64(utc, "ns")


def _serialize_datetime64(value: np.datetime64) -> str:
    return str(np.datetime_as_string(value, unit="ns", timezone="UTC"))


LlcDatetimeConfig = Annotated[
    np.datetime64,
    PlainValidator(_datetime64_validator),
    PlainSerializer(_serialize_datetime64),
    WithJsonSchema({"type": "string", "format": "date-time"}),
]


class Om4TimeConfig(BaseConfig):
    model_config = pydantic.ConfigDict(frozen=True)

    start: JulianDateConfig
    end: JulianDateConfig

    @property
    def time_slice(self) -> slice:
        return slice(self.start.datetime, self.end.datetime)

    def overlaps(self, other: Self) -> bool:
        """Match the inclusive endpoints used by xarray time selection."""
        return (
            self.start.datetime <= other.end.datetime
            and self.end.datetime >= other.start.datetime
        )

    def __str__(self) -> str:
        return f"{self.start} to {self.end}"


class LlcTimeConfig(BaseConfig):
    model_config = pydantic.ConfigDict(frozen=True)

    start: LlcDatetimeConfig
    end: LlcDatetimeConfig

    @property
    def time_slice(self) -> slice:
        return slice(self.start, self.end)

    def overlaps(self, other: Self) -> bool:
        return bool(self.start <= other.end and self.end >= other.start)

    def __str__(self) -> str:
        return f"{self.start} to {self.end}"


class Cm4TimeConfig(BaseConfig):
    """Date bounds for CM4's native no-leap, interval-end timestamps."""

    model_config = pydantic.ConfigDict(frozen=True)

    start: NoLeapDateConfig
    end: NoLeapDateConfig

    @property
    def time_slice(self) -> slice:
        return slice(self.start.datetime, self.end.datetime)

    def overlaps(self, other: Self) -> bool:
        """Match the inclusive endpoints used by xarray time selection."""
        return (
            self.start.datetime <= other.end.datetime
            and self.end.datetime >= other.start.datetime
        )

    def __str__(self) -> str:
        return f"{self.start} to {self.end}"


TimeConfig = Om4TimeConfig | Cm4TimeConfig | LlcTimeConfig


LOCATION_DOCS = (
    "Use a string relative to the `data_root` or use a structured location "
    "see location.py for possible types."
)


class BaseDataSourceConfig[SourceTimeConfigT: TimeConfig](BaseConfig, abc.ABC):
    """A data source: a store of one simulation's or product's data, its
    statistics, and its time splits.

    Each source registers under a name (``samudra.register_data_source``),
    which ``data.sources[].type`` picks. A source subclasses this and says how
    to read its store into canonical channels.
    """

    # Whether the Rust loader can read the store: OM4-family stores only.
    native_readable: ClassVar[bool] = False

    type: str = Field(default="", description="The data source type.")
    train_time: SourceTimeConfigT = Field(frozen=True)
    val_time: SourceTimeConfigT = Field(frozen=True)
    inference_time: SourceTimeConfigT | None = Field(default=None, frozen=True)
    data_location: Location = Field(
        description="Location of the data; " + LOCATION_DOCS
    )
    data_means_location: Location | None = Field(
        default=None,
        description=(
            "Location of the data means. Defaults to the source type's naming "
            "convention (for OM4 and CM4, ``<stem>_means.zarr`` beside the data); "
            + LOCATION_DOCS
        ),
    )
    data_stds_location: Location | None = Field(
        default=None,
        description=(
            "Location of the data standard deviations. Defaults to the source "
            "type's naming convention (for OM4 and CM4, ``<stem>_stds.zarr`` "
            "beside the data); " + LOCATION_DOCS
        ),
    )
    data_increment_rms_location: Location | None = Field(
        default=None,
        description=(
            "Location of the per-channel RMS one-step change over wet cells, "
            "written with the means and stds by "
            "``ocean_preprocessing.make_norm_datasets``. Read only when set. A "
            "training or eval config whose model needs it "
            "(``model.target: {type: increments, scale: increment_rms}``) sets it by the naming "
            "convention when unset: for OM4 and CM4, "
            "``<stem>_increment_rms.zarr`` beside the data; " + LOCATION_DOCS
        ),
    )

    @abc.abstractmethod
    def build_layout(self) -> DataLayout:
        raise NotImplementedError

    @abc.abstractmethod
    def default_statistic_location(self, statistic: str) -> Location:
        """Where this source type keeps ``statistic`` when not configured."""
        raise NotImplementedError

    @pydantic.model_validator(mode="after")
    def fill_statistic_locations(self) -> Self:
        """Apply the naming convention now, so a saved config records the stores."""
        if self.data_means_location is None:
            self.data_means_location = self.default_statistic_location("means")
        if self.data_stds_location is None:
            self.data_stds_location = self.default_statistic_location("stds")
        return self

    def require_increment_rms(self) -> None:
        """Read the increment RMS, from the naming convention unless configured."""
        if self.data_increment_rms_location is None:
            self.data_increment_rms_location = self.default_statistic_location(
                "increment_rms"
            )

    def statistic_locations(self) -> dict[str, Location]:
        """The store of each statistic, by statistic name."""
        locations = {"means": self.data_means_location, "stds": self.data_stds_location}
        unset = [name for name, location in locations.items() if location is None]
        if unset:
            raise ValueError(f"Statistics locations are unset: {unset}")
        if self.data_increment_rms_location is not None:
            locations["increment_rms"] = self.data_increment_rms_location
        return {name: location for name, location in locations.items() if location}

    @abc.abstractmethod
    def canonicalize_datasets(
        self, source: SourceTree
    ) -> tuple[SourceTree, DataLayout]:
        """Put the data and every statistic in canonical channel form."""
        raise NotImplementedError

    def build(
        self,
        data_root: ResolvedLocation,
        *,
        is_primary: bool,
        include_inference: bool,
        source_backend: "TrainingSourceBackend",
    ) -> SourceSplits:
        source = self._build_source(
            data_root,
            turn_on_dask=False,
            source_backend=source_backend,
        )
        inference_source = None
        if include_inference and is_primary and self.inference_time is not None:
            # Inference reads lazily through dask and keeps the xarray reader.
            inference_source = self._build_source(
                data_root,
                turn_on_dask=True,
                source_backend=source_backend,
            ).slice_time(self.inference_time)

        return SourceSplits(
            train=source.slice_time(self.train_time),
            val=source.slice_time(self.val_time),
            inference=inference_source,
        )

    def _build_source(
        self,
        data_root: ResolvedLocation,
        *,
        turn_on_dask: bool,
        source_backend: "TrainingSourceBackend",
    ) -> CanonicalSource:
        resolved_data_location = data_root.resolve(self.data_location)
        resolved_statistics = {
            name: data_root.resolve(location)
            for name, location in self.statistic_locations().items()
        }

        source_backend.validate_source(
            data_location=resolved_data_location,
            means_location=resolved_statistics["means"],
            stds_location=resolved_statistics["stds"],
            source_type=self.type,
            native_readable=self.native_readable,
            data_layout=self.build_layout(),
        )
        chunks: dict[str, int] | None = {} if turn_on_dask else None
        opened = SourceTree.open(resolved_data_location, resolved_statistics, chunks)
        if "increment_rms" in opened.statistic_names:
            over = opened.statistic("increment_rms").attrs.get("over")
            # An RMS averaged over the full grid with land counted as zero is
            # smaller by sqrt(wet fraction) per level, and would train normally
            # with wrong channel weights.
            if over != "wet":
                raise ValueError(
                    f"Increment RMS dataset {resolved_statistics['increment_rms']} "
                    f"has over={over!r}, but it must be the RMS over wet cells "
                    "(over='wet'), as ocean_preprocessing.make_norm_datasets "
                    "writes it"
                )
            # q = tau / sigma mixes two stores, so they must share an interval.
            # Stores from before intervals were recorded can't be checked.
            rms_interval, stds_interval = (
                (attrs.get("normalization_start"), attrs.get("normalization_end"))
                for attrs in (
                    opened.statistic("increment_rms").attrs,
                    opened.statistic("stds").attrs,
                )
            )
            if None not in rms_interval + stds_interval and (
                rms_interval != stds_interval
            ):
                raise ValueError(
                    f"Increment RMS dataset {resolved_statistics['increment_rms']} "
                    f"was computed over {rms_interval}, but the stds over "
                    f"{stds_interval}: compute both over one interval, as "
                    "ocean_preprocessing.make_norm_datasets does"
                )
        source_tree, data_layout = self.canonicalize_datasets(opened)
        data = source_tree.data
        channels = tuple(
            dict.fromkeys(
                (*data_layout.prognostic_var_names, *data_layout.boundary_var_names)
            )
        )
        xarray_reader = XarrayCanonicalReader.from_source_tree(source_tree, channels)
        reader: CanonicalReader = xarray_reader
        if not turn_on_dask:
            reader = source_backend.build_reader(
                xarray_reader,
                data_location=resolved_data_location,
                data_layout=data_layout,
            )
        return CanonicalSource(
            name=f"{resolved_data_location}-{turn_on_dask}",
            _reader=reader,
            masks=extract_wet_mask(
                data, data_layout.prognostic_var_names, data_layout.boundary_var_names
            ),
            data_layout=data_layout,
        )


class CpuDataLoadingConfig(BaseConfig):
    type: Literal["cpu"] = "cpu"
    num_workers: int = Field(default=4, ge=0)
    persistent_workers: bool = True
    pin_mem: bool = True
    concurrent_compute: bool = False

    def build_source_backend(self) -> "TrainingSourceBackend":
        from samudra.data_backend import PythonSourceBackend

        return PythonSourceBackend()

    def build_batch_loader(
        self,
        windows: list["TrainingWindows"],
        batch_sampler: "BatchSchedule",
        device: torch.device,
        *,
        seed: int,
    ) -> "TrainBatchLoader[ModelBatch]":
        from samudra.train_data_loader import build_torch_batch_loader

        return build_torch_batch_loader(
            windows,
            batch_sampler,
            device,
            num_workers=self.num_workers,
            persistent_workers=self.persistent_workers,
            pin_memory=self.pin_mem,
            worker_seed=seed,
            concurrent_compute=self.concurrent_compute,
        )


class GpuDataLoadingConfig(BaseConfig):
    type: Literal["gpu"] = "gpu"
    kvikio_task_size: int = Field(default=64 * 1024 * 1024, gt=0)
    kvikio_num_threads: int = Field(default=8, gt=0)
    pin_mem: bool = True
    concurrent_compute: bool = False

    def build_source_backend(self) -> "TrainingSourceBackend":
        from samudra.data_backend import PythonSourceBackend

        return PythonSourceBackend()

    def build_batch_loader(
        self,
        windows: list["TrainingWindows"],
        batch_sampler: "BatchSchedule",
        device: torch.device,
        *,
        seed: int,
    ) -> "TrainBatchLoader[ModelBatch]":
        from samudra.train_data_loader import build_torch_batch_loader

        return build_torch_batch_loader(
            windows,
            batch_sampler,
            device,
            # Direct GPU reads run in the main process.
            num_workers=0,
            persistent_workers=False,
            pin_memory=self.pin_mem,
            worker_seed=seed,
            concurrent_compute=self.concurrent_compute,
        )


class RustDataLoadingConfig(BaseConfig):
    """Configuration for the local Rust Zarr data loader."""

    type: Literal["rust"] = "rust"
    max_concurrent_reads: int = Field(
        default=32,
        ge=1,
        description="Shared Rayon Zarr read concurrency limit for this process/rank.",
    )

    prefetch_batches: int = Field(default=2, ge=1)
    prefetch_to_device: bool = True

    def build_source_backend(self) -> "TrainingSourceBackend":
        from samudra.data_backend import NativeOm4SourceBackend
        from samudra.rust_reader import RustIoRuntime

        return NativeOm4SourceBackend(
            "rust", partial(RustIoRuntime, self.max_concurrent_reads)
        )

    def build_batch_loader(
        self,
        windows: list["TrainingWindows"],
        batch_sampler: "BatchSchedule",
        device: torch.device,
        *,
        seed: int,
    ) -> "TrainBatchLoader[ModelBatch]":
        from samudra.native_loader import CudaPrefetch, HostPrefetch, NativeBatchLoader

        if requested := sorted({name for w in windows for name in w.inputs}):
            raise ValueError(
                f"the Rust loader can't supply step inputs ({requested}) yet; "
                "load with the Torch backend"
            )
        prefetch = (
            CudaPrefetch()
            if device.type == "cuda" and self.prefetch_to_device
            else HostPrefetch()
        )
        return NativeBatchLoader(
            windows,
            batch_sampler,
            device,
            prefetch_batches=self.prefetch_batches,
            prefetch=prefetch,
        )


DataLoadingConfig = Annotated[
    CpuDataLoadingConfig | GpuDataLoadingConfig | RustDataLoadingConfig,
    Field(discriminator="type"),
]


class InferenceDataLoadingConfig(BaseConfig):
    """PyTorch worker policy for inference, independent of training I/O."""

    num_workers: int = Field(default=4, ge=0)
    persistent_workers: bool = True


SOURCES = new_registry(
    "data source",
    BaseDataSourceConfig,
    decorator="samudra.register_data_source",
)
DS = TypeVar("DS", bound=BaseDataSourceConfig)


def register_data_source(
    name: str, *, replace: bool = False
) -> Callable[[type[DS]], type[DS]]:
    """Register a data source config under ``name``, which a source's
    ``type`` then picks. The class subclasses ``BaseDataSourceConfig``. The
    Python loaders (``loading.type`` ``cpu`` and ``gpu``) read any source; the
    Rust loader reads only sources whose class sets ``native_readable``. See
    ``samudra.registry`` for how plugins load.
    """
    return SOURCES.register(name, replace=replace)


class Om4FamilyDataSourceConfig[Om4FamilyTimeConfigT: Om4TimeConfig | Cm4TimeConfig](
    BaseDataSourceConfig[Om4FamilyTimeConfigT]
):
    native_readable: ClassVar[bool] = True

    """Shared physical channels and layouts for the OM4 and CM4 oceans."""

    prognostic_vars_key: str = "thermo_dynamic_all"
    boundary_vars_key: str = "tau_hfds"
    grid_type: GridType = "gaussian"

    @pydantic.model_validator(mode="after")
    def validate_time_splits(self) -> Self:
        # Label slices include both endpoints, so touching ranges share a state.
        if (
            self.train_time.start.datetime <= self.val_time.end.datetime
            and self.train_time.end.datetime >= self.val_time.start.datetime
        ):
            raise ValueError(
                f"Training time range {self.train_time} overlaps "
                f"with validation time range {self.val_time}"
            )
        return self

    def build_layout(self) -> DataLayout:
        return build_om4_layout(
            self.prognostic_vars_key,
            self.boundary_vars_key,
            grid_type=self.grid_type,
        )

    def default_statistic_location(self, statistic: str) -> Location:
        return sibling_location(self.data_location, statistic)

    def canonicalize_datasets(
        self, source: SourceTree
    ) -> tuple[SourceTree, DataLayout]:
        """Normalize OM4 coordinates and statistics while retaining compact arrays."""
        data_layout = self.build_layout()
        data = with_lat_lon_coords(source.data.copy())
        data = with_level_index_vars(data, depth_levels=data_layout.depth_levels)
        data = flatten_masks(data)
        statistics = {
            name: with_level_index_vars(
                dataset.copy(), depth_levels=data_layout.depth_levels
            )
            for name, dataset in source.statistics().items()
        }

        anomalies_vars = get_anomalies_vars(data_layout.boundary_var_names)
        if anomalies_vars:
            data, statistics["means"], statistics["stds"] = compute_anomalies(
                data, statistics["means"], statistics["stds"], anomalies_vars
            )

        canonical = SourceTree.from_datasets(
            data,
            **{name: expand_compact_levels(ds) for name, ds in statistics.items()},
        )
        return canonical, data_layout


@register_data_source("om4")
class Om4DataSourceConfig(Om4FamilyDataSourceConfig[Om4TimeConfig]):
    pass


@register_data_source("cm4")
class Cm4DataSourceConfig(Om4FamilyDataSourceConfig[Cm4TimeConfig]):
    boundary_vars_key: str = "tau_hfds_wfo"

    def canonicalize_datasets(
        self, source: SourceTree
    ) -> tuple[SourceTree, DataLayout]:
        data = source.data
        if data.sizes.get("time", 0) == 0 or getattr(
            data.time.values[0], "calendar", None
        ) not in {"noleap", "365_day"}:
            raise ValueError("CM4 data must use the no-leap calendar")
        return super().canonicalize_datasets(source)


@register_data_source("llc")
class LlcDataSourceConfig(BaseDataSourceConfig[LlcTimeConfig]):
    prognostic_vars_key: str = "all"
    boundary_vars_key: str = "all"

    @property
    def grid_type(self) -> GridType:
        return "gaussian"

    @pydantic.model_validator(mode="after")
    def validate_time_splits(self) -> Self:
        if self.train_time.overlaps(self.val_time):
            raise ValueError(
                f"Training time range {self.train_time} overlaps "
                f"with validation time range {self.val_time}"
            )
        return self

    def build_layout(self) -> DataLayout:
        return build_llc_layout(self.prognostic_vars_key, self.boundary_vars_key)

    def default_statistic_location(self, statistic: str) -> Location:
        # The LLC producer embeds *_mean and *_std arrays in the data store.
        if statistic not in ("means", "stds"):
            raise ValueError(f"LLC sources do not support the {statistic} statistic")
        return self.data_location

    def canonicalize_datasets(
        self, source: SourceTree
    ) -> tuple[SourceTree, DataLayout]:
        extra = set(source.statistic_names).difference(("means", "stds"))
        if extra:
            raise ValueError(f"LLC sources do not support statistics {sorted(extra)}")
        data, means, stds, layout = canonicalize_llc_datasets(
            source.data,
            source.means,
            source.stds,
            prognostic_vars_key=self.prognostic_vars_key,
            boundary_vars_key=self.boundary_vars_key,
        )
        return SourceTree.from_datasets(data, means=means, stds=stds), layout


DataSourceConfig = Annotated[BaseDataSourceConfig, SOURCES.slot]


class DataConfig(BaseConfig):
    sources: list[DataSourceConfig] = Field(
        description=(
            "Data sources to include, each with a data location and, by "
            "default, statistics stores named after it (see "
            "data_means_location). These are resolved relative to data_root."
        ),
        min_length=1,
    )
    loading: DataLoadingConfig = Field(default_factory=CpuDataLoadingConfig)
    inference_loading: InferenceDataLoadingConfig = Field(
        default_factory=InferenceDataLoadingConfig
    )
    input_steps: int = Field(
        default=2,
        ge=1,
        description="Number of raw timesteps consumed by each model call.",
    )
    output_steps: int = Field(
        default=2,
        ge=1,
        description="Number of future raw timesteps emitted by each model call.",
    )
    strides: list[int] = Field(
        default=[1],
        min_length=1,
        description=(
            "Spacings, in stored time steps, between the states of a window. "
            "Training and one-step validation sample windows at every stride; "
            "validation and inference rollouts use the stored spacing."
        ),
    )
    normalize_before_mask: bool = Field(
        default=True,
        description=(
            "Fill land with masked_fill_value after normalizing, rather than "
            "before. A model that predicts states (model.target: states) needs "
            "true: it writes 0 on land in normalized units."
        ),
    )
    masked_fill_value: float = Field(
        default=0.0,
        description=(
            "The value land cells take in the inputs and labels. A model that "
            "predicts states (model.target: states) needs 0, the value it "
            "writes on land."
        ),
    )

    @pydantic.model_validator(mode="before")
    @classmethod
    def drop_loader_version(cls, data: Any) -> Any:
        """Accept ``loader_version`` from saved run configs, at its only value.

        ``om4-torch`` was the only loader version, so the setting chose nothing.
        Any other value names a loader that doesn't exist.
        """
        if not isinstance(data, dict) or "loader_version" not in data:
            return data
        if data["loader_version"] != "om4-torch":
            raise ValueError(
                f"data.loader_version {data['loader_version']!r} is not supported; "
                "remove the setting"
            )
        return {k: v for k, v in data.items() if k != "loader_version"}

    @pydantic.model_validator(mode="after")
    def _loader_reads_the_sources(self) -> Self:
        if isinstance(self.loading, RustDataLoadingConfig):
            unreadable = [s.type for s in self.sources if not s.native_readable]
            if unreadable:
                raise ValueError(
                    f"loading.type='rust' reads only OM4-family stores; source "
                    f"types {unreadable} need loading.type='cpu' or 'gpu'"
                )
        return self

    @pydantic.model_validator(mode="after")
    def validate_step_configuration(self) -> Self:
        if self.output_steps > self.input_steps:
            raise ValueError(
                "data.output_steps cannot exceed the number of input timesteps "
                f"({self.input_steps}); got {self.output_steps}"
            )
        return self

    def build(
        self,
        data_root: ResolvedLocation,
        *,
        include_inference: bool,
    ) -> "OceanData":
        """The data: its sources, read from ``data_root``, and how to load
        windows of them. ``include_inference`` also reads the primary source's
        held-out inference window.
        """
        from samudra.data import OceanData

        return OceanData(
            self._bundle(data_root, include_inference=include_inference),
            self.loading,
            input_steps=self.input_steps,
            output_steps=self.output_steps,
            strides=self.strides,
            normalize_before_mask=self.normalize_before_mask,
            masked_fill_value=self.masked_fill_value,
        )

    def _bundle(
        self, data_root: ResolvedLocation, *, include_inference: bool
    ) -> DataBundle:
        source_backend = self.loading.build_source_backend()
        source_splits = [
            source_cfg.build(
                data_root,
                is_primary=index == 0,
                include_inference=include_inference,
                source_backend=source_backend,
            )
            for index, source_cfg in enumerate(self.sources)
        ]
        train_sources = [splits.train for splits in source_splits]
        val_sources = [splits.val for splits in source_splits]
        primary_source = train_sources[0]
        data_layout = primary_source.data_layout
        if any(source.data_layout != data_layout for source in train_sources[1:]):
            raise ValueError("All data sources must use the same data layout")

        return DataBundle(
            train_sources=train_sources,
            val_sources=val_sources,
            inference_source=source_splits[0].inference,
            data_layout=data_layout,
        )


BlockType = Literal["conv_next_block", "conv_block"]
ActivationType = Literal["relu", "gelu", "capped_gelu"]
NormType = Literal["batch", "instance", "layer"]


class BlockConfig(BaseConfig):
    block_type: BlockType = "conv_next_block"
    kernel_size: int = 3
    activation: ActivationType = "capped_gelu"
    upscale_factor: int = 4
    norm: NormType = "batch"
    instance_norm_affine: bool = False
    pointwise_linear: bool = False

    def build(self) -> CoreBlockBuilder:
        match self.activation:
            case "relu":
                activation: type[nn.Module] = ReLU
            case "capped_gelu":
                activation = CappedGELU
            case "gelu":
                activation = GELU
            case _:
                assert_never(self.activation)

        def create_block(
            in_channels: int,
            out_channels: int,
            dilation: int,
            n_layers: int,
            pad: "str | Padding",
            checkpoint_simple: bool,
        ) -> CoreBlock:
            match self.block_type:
                case "conv_block":
                    return ConvBlock(
                        in_channels=in_channels,
                        out_channels=out_channels,
                        dilation=dilation,
                        n_layers=n_layers,
                        pad=pad,
                        checkpoint_simple=checkpoint_simple,
                        kernel_size=self.kernel_size,
                        activation=activation,
                    )
                case "conv_next_block":
                    return ConvNeXtBlock(
                        in_channels=in_channels,
                        out_channels=out_channels,
                        dilation=dilation,
                        n_layers=n_layers,
                        pad=pad,
                        checkpoint_simple=checkpoint_simple,
                        kernel_size=self.kernel_size,
                        upscale_factor=self.upscale_factor,
                        norm=self.norm,
                        instance_norm_affine=self.instance_norm_affine,
                        activation=activation,
                        pointwise_linear=self.pointwise_linear,
                    )
                case _:
                    assert_never(self.block_type)

        return create_block


PerceiverImpl = Literal["auto", "naive", "flash"]


class PerceiverConfig(BaseConfig):
    """A standard config interface to various perceiver implementations.

    Builds either a regular Perceiver (for the encoder, via ``build``) or a
    PerceiverIO (for the decoder, via ``build_io``).  Both respect the shared
    ``implementation`` setting from ``SamudraMultiConfig.perceiver_implementation``.
    """

    depth: int = 6
    latent_dim: int = Field(
        default=128,
        description="The small, latent dimension of the Perceiver. This is the `N` dimension for the Perceiver's `O(M*N)` complexity",
    )
    num_latents: int = Field(
        default=512,
        description="The number of latent vectors in the Perceiver. This is the `M` dimension for the Perceiver's `O(M*N)` complexity",
    )

    def build(
        self,
        in_channels: int,
        out_channels: int,
        max_patch_size: tuple[int, int],
        implementation: PerceiverImpl,
    ) -> nn.Module:
        """Build a regular Perceiver (used by the encoder)."""
        # This is not really a "frequency" but a maximum of the width appears to be reasonable from looking at the code.
        max_freq = max(*max_patch_size)

        num_freq_bands = 4
        fourier_dim = fourier_features_2d_dim(num_freq_bands)
        # Use the same explicit 2D Fourier features in both implementations so
        # intra-patch positions are encoded equivalently.
        return nn.Sequential(
            FourierFeatures2D(num_freq_bands=num_freq_bands, max_freq=max_freq),
            Perceiver(
                # Retained for compatibility with the original constructor;
                # positional features are added explicitly above.
                num_freq_bands=num_freq_bands,
                max_freq=max_freq,
                depth=self.depth,
                input_axis=2,
                input_channels=in_channels + fourier_dim,
                num_classes=out_channels,
                latent_dim=self.latent_dim,
                num_latents=self.num_latents,
                weight_tie_layers=True,
                fourier_encode_data=False,
                self_per_cross_attn=2,
                attention_backend=_attention_backend(implementation),
            ),
        )

    def build_io(
        self,
        in_channels: int,
        queries_dim: int,
        out_channels: int,
        implementation: PerceiverImpl,
    ) -> nn.Module:
        """Build a PerceiverIO (used by the decoder)."""
        return PerceiverIO(
            depth=self.depth,
            dim=in_channels,
            queries_dim=queries_dim,
            logits_dim=out_channels,
            num_latents=self.num_latents,
            latent_dim=self.latent_dim,
            weight_tie_layers=True,
            decoder_ff=True,
            attention_backend=_attention_backend(implementation),
        )


def _attention_backend(
    implementation: PerceiverImpl,
) -> Literal["auto", "math", "flash"]:
    match implementation:
        case "auto":
            return "auto"
        case "naive":
            return "math"
        case "flash":
            return "flash"
        case _:
            assert_never(implementation)


class EncoderConfig(BaseConfig):
    perceiver: PerceiverConfig = PerceiverConfig()

    def build(
        self,
        in_channels: int,
        out_channels: int,
        patch_extent: tuple[float, float],
        max_lat_size: int,
        max_lon_size: int,
        implementation: PerceiverImpl,
    ) -> PerceiverEncoder:
        max_patch_size = patch_from(patch_extent, max_lat_size, max_lon_size)
        return PerceiverEncoder(
            in_channels=in_channels,
            out_channels=out_channels,
            patch_extent=patch_extent,
            perceiver=self.perceiver.build(
                in_channels, out_channels, max_patch_size, implementation
            ),
        )


class DecoderConfig(BaseConfig):
    """A PerceiverIO-based decoder configuration.

    Uses PerceiverIO (with an explicit query mechanism) rather than a regular
    Perceiver.  Output pixel positions are encoded as queries, so the output
    size is determined by the query count — not by ``num_latents``.

    When ``window_patches`` is set, the decoder tiles the output grid into
    spatial blocks of that many patches per side.  Each block's PerceiverIO
    call receives only the overlapping latent tokens plus ``context_patches``
    extra rings of neighbors, keeping cost bounded even when the latent grid
    is large (i.e. fine ``patch_extent``).
    """

    perceiver: PerceiverConfig = PerceiverConfig()
    queries_dim: int = Field(
        default=64,
        description="Embedding dimension for pixel-position queries in the PerceiverIO decoder head.",
    )
    window_patches: int | None = Field(
        default=4096,
        description="Side length (in patches) of each spatial decode window. "
        "None = decode all patches at once (global attention). "
        "E.g. window_patches=8 means each PerceiverIO call covers an 8x8 block of patches.",
    )
    context_patches: int | None = Field(
        default=1,
        description="Number of extra patch rings around each window to include as data context. "
        "Only used when window_patches is set. None = full context (every window sees all latent tokens).",
    )

    def build(
        self,
        in_channels: int,
        out_channels: int,
        patch_extent: tuple[float, float],
        implementation: PerceiverImpl,
    ) -> PerceiverDecoder:
        return PerceiverDecoder(
            in_channels=in_channels,
            out_channels=out_channels,
            patch_extent=patch_extent,
            queries_dim=self.queries_dim,
            perceiver_io=self.perceiver.build_io(
                in_channels, self.queries_dim, out_channels, implementation
            ),
            window_patches=self.window_patches,
            context_patches=self.context_patches,
        )


DownSamplingBlocks = Literal["avg_pool", "max_pool"]
UpSamplingBlocks = Literal[
    "bilinear_upsample", "transposed_conv", "zonally_periodic_upsample"
]
Checkpointing = Literal["all", "simple"]


class UNetBackboneConfig(BaseConfig):
    ch_width: list[int] = [200, 250, 300, 400]
    dilation: list[int] = [1, 2, 4, 8]
    n_layers: list[int] = [1, 1, 1, 1]
    core_block: BlockConfig = BlockConfig()
    down_sampling_block: DownSamplingBlocks = "avg_pool"
    up_sampling_block: UpSamplingBlocks = "zonally_periodic_upsample"
    drop_path_rate: float = Field(
        default=0.0,
        description="Shortcut dropout rate. The chance we turn off skip connections in the UNet. Reasonable values are 0.1-0.3. Use 0.0 to disable.",
    )

    def build(
        self,
        in_channels: int,
        pad: "str | Padding",
        checkpointing: Checkpointing | None,
    ) -> UNetBackbone:
        assert len(self.ch_width) == len(self.dilation) == len(self.n_layers), (
            "`ch_width`, `dilation`, and `n_layers` must have the same length."
        )

        def create_upsampling_block(in_channels: int, out_channels: int):
            match self.up_sampling_block:
                case "bilinear_upsample":
                    return BilinearUpsample(
                        in_channels=in_channels, out_channels=out_channels
                    )
                case "transposed_conv":
                    return TransposedConvUpsample(
                        in_channels=in_channels, out_channels=out_channels
                    )
                case "zonally_periodic_upsample":
                    return ZonallyPeriodicBilinearUpsample()
                case _:
                    assert_never(self.up_sampling_block)

        match self.down_sampling_block:
            case "avg_pool":
                downsampling_block: nn.Module = AvgPool()
            case "max_pool":
                downsampling_block = MaxPool()
            case _:
                assert_never(self.down_sampling_block)

        return UNetBackbone(
            in_channels=in_channels,
            ch_width=self.ch_width,
            dilation=self.dilation,
            n_layers=self.n_layers,
            pad=pad,
            create_block=self.core_block.build(),
            downsampling_block=downsampling_block,
            create_upsampling_block=create_upsampling_block,
            checkpointing=checkpointing,
            drop_path_rate=self.drop_path_rate,
        )


class PaddingConfig(BaseConfig, abc.ABC):
    """How a model's convolutions pad their input at the edges of the domain.

    Each registers under a name (``samudra.register_padding``), which a model
    config's ``pad.type`` picks. ``build`` returns the ``Padding`` module every
    block of the model uses, so a grid's topology (tripolar, say, or a
    lat-lon-cap face with its neighbours) reaches the whole network. It
    receives the network's ``NetworkSpec``, whose ``grid_type`` says which
    grid the data is on.
    """

    type: str = Field(default="", description="The padding type.")

    @abc.abstractmethod
    def build(self, spec: NetworkSpec) -> Padding:
        """The padding module the blocks of a network built for ``spec``
        share.
        """


PADDINGS = new_registry(
    "padding",
    PaddingConfig,
    # A mapping without a type, such as ``--model.pad.mode reflect`` makes
    # from the command line, is the globe padding, as a mode alone is.
    infer_type=lambda padding: "globe",
    decorator="samudra.register_padding",
)
PC = TypeVar("PC", bound=PaddingConfig)


def register_padding(
    name: str, *, replace: bool = False
) -> Callable[[type[PC]], type[PC]]:
    """Register a padding config under ``name``, which ``model.pad.type`` then
    picks. The class subclasses ``PaddingConfig`` and returns a
    ``samudra.models.Padding`` from ``build(spec)``. See ``samudra.registry`` for
    how plugins load.
    """
    return PADDINGS.register(name, replace=replace)


@register_padding("globe")
class GlobePaddingConfig(PaddingConfig):
    """A global latitude-longitude grid: ``mode`` in longitude, zeros in
    latitude (``samudra.models.GlobePadding``). Each mode alone is short for
    this type with that mode: ``pad: reflect`` is ``pad: {type: globe, mode:
    reflect}``, and so is ``pad: {mode: reflect}``, without a type.
    """

    mode: Literal["circular", "constant", "reflect", "replicate"] = Field(
        default="circular",
        description=(
            "How to pad in longitude, as torch.nn.functional.pad does; "
            "'circular' wraps around the globe."
        ),
    )

    def build(self, spec: NetworkSpec) -> Padding:
        if not is_rectilinear(spec.grid_type):
            raise ValueError(
                f"The globe padding wraps a rectilinear grid's longitude; a "
                f"{spec.grid_type} grid needs a padding registered for it"
            )
        return GlobePadding(self.mode)


def _padding_mode_shorthand(value: Any) -> Any:
    """A longitude mode alone (``"circular"``) as the globe padding with it."""
    if isinstance(value, str) and value in GlobePadding.MODES:
        return {"type": "globe", "mode": value}
    return value


PaddingSlot = Annotated[
    PaddingConfig,
    PADDINGS.slot,
    pydantic.BeforeValidator(_padding_mode_shorthand),
]


class TargetConfig(BaseConfig, abc.ABC):
    """What the network predicts, and how that becomes the next states.

    Each registers under a name (``samudra.register_target``), which a model
    config's ``target.type`` picks.
    """

    type: str = Field(default="", description="The target type.")

    @abc.abstractmethod
    def build(self, data: "OceanData") -> Target:
        """The target for ``data``'s variables and steps."""

    def configure_data(self, data: DataConfig) -> None:
        """Check the data suits this target, and request the statistics it
        needs; the training and eval configs call it when they validate.
        """


TARGETS = new_registry(
    "target",
    TargetConfig,
    decorator="samudra.register_target",
)
TC = TypeVar("TC", bound=TargetConfig)


def register_target(
    name: str, *, replace: bool = False
) -> Callable[[type[TC]], type[TC]]:
    """Register a target config under ``name``, which ``model.target.type``
    then picks. The class subclasses ``TargetConfig`` and returns its target
    from ``build(data)``. See ``samudra.registry`` for how plugins load.
    """
    return TARGETS.register(name, replace=replace)


@register_target("states")
class StatesConfig(TargetConfig):
    """The network predicts the next states themselves."""

    def configure_data(self, data: DataConfig) -> None:
        # When the config loads, before any data is read.
        States.check_land(data)

    def build(self, data: "OceanData") -> Target:
        return States()


@register_target("increments")
class IncrementsConfig(TargetConfig):
    """Predict each next state as one-step increments on the input, not the state.

    Each output step is the network's output, times a per-variable ``scale``,
    added to the step before it, starting from the newest input. The loss
    compares the network's outputs with the label in the same units, so with
    ``scale: increment_rms`` every variable's increment counts in units of its
    own typical change.
    """

    scale: ResidualScale = Field(
        default="none",
        description=(
            "'none' adds the network output unscaled, and the loss is the same "
            "as on states. 'increment_rms' multiplies it by each variable's "
            "typical one-step change in normalized units, q = tau / sigma, from "
            "the data source's increment RMS store (GraphCast-style residual "
            "scaling), so the network emits unit-scale increments and the loss "
            "compares increments in units of q (the Δ-norm recipe). Like the "
            "means and stds, q comes from the data, not the checkpoint."
        ),
    )

    @property
    def needs_increment_rms(self) -> bool:
        return self.scale == "increment_rms"

    def configure_data(self, data: DataConfig) -> None:
        """Q is the RMS of one stored step, so with ``increment_rms`` every
        model step must be one stored step: no stride.
        """
        if not self.needs_increment_rms:
            return
        if any(stride != 1 for stride in data.strides):
            # A stride of s makes each model step span s stored steps.
            raise ValueError(
                "target.scale='increment_rms' needs data.strides == [1]; q is the "
                f"RMS of a single step, got data.strides={data.strides}"
            )
        if len(data.sources) != 1:
            raise ValueError(
                "target.scale='increment_rms' is defined for a single data "
                "source's normalization"
            )
        data.sources[0].require_increment_rms()

    def build(self, data: "OceanData") -> Target:
        names = data.layout.prognostic_var_names
        if not self.needs_increment_rms:
            scale = torch.ones(len(names))
        else:
            statistics = data.primary_source.statistics(names)
            scale = torch.from_numpy(statistics.normalized_increment_rms()).float()
            if scale.numel() != len(names):
                raise ValueError(
                    f"Got {scale.numel()} scales for {len(names)} variables"
                )
        return Increments(
            scale=scale, output_steps=data.output_steps, scale_kind=self.scale
        )


TargetSlot = Annotated[TargetConfig, TARGETS.slot]


def _migrate_residual(residual: Any) -> Any:
    """The target an old ``model.residual`` setting means: ``true`` or a
    mapping of its options for increments, and ``false`` or none for states.
    """
    if residual is True:
        return {"type": "increments"}
    if residual is False or residual is None:
        return {"type": "states"}
    if isinstance(residual, dict):
        return {"type": "increments", **residual}
    raise ValueError(
        f"model.residual must be true, false or a mapping, got {residual!r}"
    )


# Settings of Samudra's U-Net that every model config once had, with their
# defaults then. Each model that reads one declares it; on any other, a config
# that sets it to that default still loads, without it.
_UNET_SETTINGS: dict[str, Any] = {
    "last_kernel_size": 3,
    "pad": GlobePaddingConfig(),
    "add_3d_coordinates": False,
}


def _is_old_unet_default(name: str, value: Any) -> bool:
    """Whether ``value`` is the U-Net setting ``name``'s old default, however
    it's spelled: ``"3"`` from the command line, or ``{type: globe}``.
    """
    default = _UNET_SETTINGS[name]
    annotation: Any = type(default)
    if name == "pad":
        annotation = Annotated[
            PADDINGS.annotation(), pydantic.BeforeValidator(_padding_mode_shorthand)
        ]
    try:
        return pydantic.TypeAdapter(annotation).validate_python(value) == default
    except pydantic.ValidationError:
        return False


class BaseModelConfig(BaseConfig, abc.ABC):
    """A model: the network and how the emulator wraps it.

    Each model registers under a name (``samudra.register_model``), which a
    config's ``model.type`` picks. ``build`` makes the emulator for the data.
    It declares only what every model has; a model declares its network's own
    settings.
    """

    type: str = Field(default="", description="The model type.")
    target: TargetSlot = Field(
        default=StatesConfig(),
        description=(
            "What the network predicts: ``states``, or ``increments`` on the "
            "input, optionally scaled (``{type: increments, scale: "
            "increment_rms}``). The old spelling, ``residual: true``, ``false`` "
            "or a mapping of the increments options, still loads."
        ),
    )
    precision: Precision = Field(
        default="fp32",
        description=(
            "The precision the emulator runs the network in, in training, "
            "validation and forecasts: ``fp32``, or ``bf16`` for bfloat16 mixed "
            "precision under autocast. A module can opt out locally, as "
            "Samudra's float32 output convolution does. Replaces "
            "``use_bfloat16``, which still loads."
        ),
    )

    @pydantic.model_validator(mode="before")
    @classmethod
    def _migrate_old_settings(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        data = dict(data)
        if "pred_residuals" in data:
            # Saved run configs spell out the old default; it means states.
            if data.pop("pred_residuals") is not False:
                raise ValueError(
                    "model.pred_residuals was replaced by model.target: use "
                    "`target: increments` for `pred_residuals: true`"
                )
        if "residual" in data:
            if "target" in data:
                raise ValueError(
                    "Set model.target or its old spelling, model.residual, not both"
                )
            data["target"] = _migrate_residual(data.pop("residual"))
        if "use_bfloat16" in data:
            # Parsed as the old bool field did, so "false" is false and an
            # unrecognized value is an error.
            old = pydantic.TypeAdapter(bool).validate_python(data.pop("use_bfloat16"))
            implied = "bf16" if old else "fp32"
            if data.setdefault("precision", implied) != implied:
                raise ValueError(
                    f"model.precision is {data['precision']!r} but its old "
                    f"spelling, model.use_bfloat16, says {implied!r}: set "
                    "model.precision only"
                )
            # FutureWarning, not DeprecationWarning: Python shows it to users by
            # default, once per place it is raised.
            warnings.warn(
                "model.use_bfloat16 is deprecated; set model.precision: "
                f"{implied} instead",
                FutureWarning,
                stacklevel=2,
            )
        # A training setting the training config reads as objective.detach_every
        # before the model validates; a config that doesn't train ignores it.
        data.pop("gradient_detach_interval", None)
        for name in _UNET_SETTINGS:
            if name not in data or name in cls.model_fields:
                continue
            # Saved run configs and presets spell out the default every model
            # once had; it means nothing to a model that doesn't read it.
            if _is_old_unet_default(name, data[name]):
                del data[name]
                continue
            readers = [n for n in MODELS.names() if name in MODELS[n].model_fields]
            raise ValueError(
                f"model.{name}={data[name]!r} has no effect on {cls.__name__}, "
                f"which doesn't read it: remove it, or pick a model that does "
                f"(type: one of {readers})"
            )
        return data

    checkpointing: Checkpointing | None = Field(
        default=None,
        description="""Strategy for storing activations for the model for use in
        the backward pass. If not set, the model will store all activations in memory
        (fast but lots of memory). If set to 'all', the model will recompute each
        top-level layer (CoreBlocks, scaling layers, etc.) in the backward pass.
        If set to 'simple', the model will recompute only cheap layers like scales
        and nonlinearities.""",
    )

    def build(self, data: "OceanData") -> Emulator:
        """The emulator this config describes, sized for ``data``: the network
        from ``build_network``, with ``target``'s target, in the emulator from
        ``build_emulator``.

        A model that builds its emulator some other way overrides this instead.
        """
        network = self.build_network(NetworkSpec.for_data(data))
        emulator = self.build_emulator(
            network, data=data, target=self.target.build(data)
        )
        if emulator.precision != self.precision:
            raise ValueError(
                f"{type(self).__name__}.build_emulator returned an emulator with "
                f"precision {emulator.precision!r}, but model.precision is "
                f"{self.precision!r}: pass precision=self.precision to it"
            )
        return emulator

    def build_emulator(
        self, network: torch.nn.Module, *, data: "OceanData", target: Target
    ) -> Emulator:
        """The emulator that runs ``network`` with ``target`` on ``data``.

        The stock one is a plain ``Emulator``. A model whose emulator predicts
        differently (with memory, a sampler or a step input such as the date)
        overrides this to return its ``Emulator`` subclass, built with
        ``precision=self.precision``.
        """
        return Emulator.for_data(network, data, target=target, precision=self.precision)

    def build_network(self, spec: NetworkSpec) -> torch.nn.Module:
        """The network alone, for the channels, steps and grid in ``spec``:
        ``network(history, forcing, ctx)`` returns the next states.

        The stock ``build`` passes it to ``build_emulator``. A model that
        overrides ``build`` needn't implement it.
        """
        raise NotImplementedError(
            f"{type(self).__name__} must override build_network, which the "
            "stock build calls, or build itself"
        )


MODELS = new_registry(
    "model",
    BaseModelConfig,
    infer_type=lambda model: _model_type(model),
    decorator="samudra.register_model",
)
M = TypeVar("M", bound=BaseModelConfig)


def register_model(name: str, *, replace: bool = False) -> Callable[[type[M]], type[M]]:
    """Register a model config under ``name``, which ``model.type`` then picks.

    The class subclasses ``BaseModelConfig``, or a registered model such as
    ``SamudraConfig`` to reuse its fields. It implements
    ``build_network(spec)``, which builds the network for the channels, steps
    and grid a ``NetworkSpec`` describes. It may override ``build_emulator``
    to wrap the network in an ``Emulator`` subclass, or ``build(data)`` to
    make its emulator another way. A name that's taken raises, unless the
    class is the same definition run again (a notebook cell run twice), which
    replaces it; ``replace=True`` replaces any, a built-in too. See
    ``samudra.registry`` for how plugins load.
    """
    return MODELS.register(name, replace=replace)


_PAD_DESCRIPTION = (
    "How every convolution pads at the domain's edges: a registered padding "
    "type (``{type: globe, mode: circular}``), or a longitude mode alone "
    "(``circular``, ``constant``, ``reflect`` or ``replicate``), short for the "
    "globe padding with that mode."
)
_ADD_3D_COORDINATES_DESCRIPTION = (
    "Add 3d coordinates representing position on the Earth (cartesian "
    "coordinates on a unit sphere) to the input channels."
)


@register_model("samudra")
class SamudraConfig(BaseModelConfig):
    unet: UNetBackboneConfig = UNetBackboneConfig()
    last_kernel_size: int = Field(
        default=3,
        description="Kernel size of the convolution that maps the U-Net's "
        "features to the output channels; odd.",
    )
    pad: PaddingSlot = Field(default=GlobePaddingConfig(), description=_PAD_DESCRIPTION)
    add_3d_coordinates: bool = Field(
        default=False, description=_ADD_3D_COORDINATES_DESCRIPTION
    )
    pos_channels: int = Field(
        default=0,
        description="""Number of channels used for a learned positional embedding""",
    )

    def build_network(self, spec: NetworkSpec) -> torch.nn.Module:
        if len(spec.grid_shapes) != 1:
            raise ValueError(
                "Samudra only supports training at a single scale! Please configure exactly one data source."
            )
        total_in_channels = (
            (spec.history_channels + spec.forcing_channels)
            + self.pos_channels
            + (3 if self.add_3d_coordinates else 0)
        )
        add_3d_coordinates = Concat3dCoordinates() if self.add_3d_coordinates else None
        padding = self.pad.build(spec)
        return Samudra(
            in_channels=total_in_channels,
            out_channels=spec.out_channels,
            last_kernel_size=self.last_kernel_size,
            pad=padding,
            unet=self.unet.build(
                in_channels=total_in_channels,
                pad=padding,
                checkpointing=self.checkpointing,
            ),
            pos_channels=self.pos_channels,
            add_3d_coordinates=add_3d_coordinates,
            grid_size=spec.grid_shapes[0],
        )


@register_model("samudra_multi")
class SamudraMultiConfig(BaseModelConfig):
    encoder: EncoderConfig = EncoderConfig()
    processor: UNetBackboneConfig = UNetBackboneConfig()
    decoder: DecoderConfig = DecoderConfig()
    perceiver_implementation: PerceiverImpl = Field(
        default="auto",
        description="Perceiver attention implementation shared by the encoder and decoder. "
        "'auto' lets PyTorch select the best SDPA kernel; 'naive' "
        "forces math attention and 'flash' forces PyTorch FlashAttention.",
    )
    patch_extent: list[float] = Field(
        default=[6.0, 10.0],
        description="Target physical extent of each patch in degrees [height_deg, width_deg]. "
        "Shared by the encoder and decoder for consistent spatial semantics.",
    )
    embedding_dim: int = 128
    precision: Precision = Field(
        default="bf16",
        description=(
            "The precision the emulator runs the network in; flash attention "
            "needs ``bf16``. Replaces ``use_bfloat16``, which still loads."
        ),
    )
    pad: PaddingSlot = Field(
        default=GlobePaddingConfig(),
        description=f"The processor's padding. {_PAD_DESCRIPTION}",
    )
    add_3d_coordinates: bool = Field(
        default=False, description=_ADD_3D_COORDINATES_DESCRIPTION
    )

    def build_network(self, spec: NetworkSpec) -> torch.nn.Module:
        assert len(self.patch_extent) == 2, "patch_extent must be a pair of floats."
        extent = self.patch_extent[0], self.patch_extent[1]

        max_lat_size, max_lon_size = (
            max(g[0] for g in spec.grid_shapes),
            max(g[1] for g in spec.grid_shapes),
        )

        impl = self.perceiver_implementation
        if impl == "flash" and self.precision != "bf16":
            raise ValueError(
                "Perceiver implementation resolves to flash attention. "
                "Please set `precision: bf16` or `perceiver_implementation='naive'`."
            )

        total_in_channels = (spec.history_channels + spec.forcing_channels) + (
            3 if self.add_3d_coordinates else 0
        )

        encoder = self.encoder.build(
            total_in_channels,
            self.embedding_dim,
            extent,
            max_lat_size,
            max_lon_size,
            impl,
        )
        if not is_rectilinear(spec.grid_type):
            # Its processor pads a latent patch grid, which a padding built
            # for the data's curvilinear grid would misread.
            raise ValueError(
                f"samudra_multi supports only rectilinear grids, not {spec.grid_type}"
            )
        processor = self.processor.build(
            self.embedding_dim,
            self.pad.build(spec),
            self.checkpointing,
        )
        decoder = self.decoder.build(
            processor.out_channels,
            spec.out_channels,
            extent,
            impl,
        )

        add_3d_coordinates = Concat3dCoordinates() if self.add_3d_coordinates else None
        return SamudraMulti(
            encoder=encoder,
            processor=processor,
            decoder=decoder,
            add_3d_coordinates=add_3d_coordinates,
            checkpointing=self.checkpointing,
        )


@register_model("samudra_mini")
class SamudraMiniConfig(BaseModelConfig):
    perceiver: PerceiverConfig = PerceiverConfig()
    perceiver_implementation: PerceiverImpl = Field(
        default="auto",
        description="Perceiver attention implementation for the single PerceiverIO model. "
        "'auto' lets PyTorch select the best SDPA kernel; 'naive' "
        "forces math attention and 'flash' forces PyTorch FlashAttention.",
    )
    embedding_dim: int = Field(
        default=128,
        description="Dimension of data-token embeddings before PerceiverIO.",
    )
    queries_dim: int = Field(
        default=128,
        description="Dimension of PerceiverIO output queries.",
    )
    coordinate_embedding_dim: int = Field(
        default=64,
        description="Hidden dimension used by learned 3D Cartesian coordinate embeddings.",
    )
    query_chunk_size: int | None = Field(
        default=None,
        description="Optional chunk size for query decoding. If set, PerceiverIO is called "
        "over query chunks to reduce memory use.",
    )
    precision: Precision = Field(
        default="bf16",
        description=(
            "The precision the emulator runs the network in; flash attention "
            "needs ``bf16``. Replaces ``use_bfloat16``, which still loads."
        ),
    )

    def build_network(self, spec: NetworkSpec) -> torch.nn.Module:
        impl = self.perceiver_implementation
        if impl == "flash" and self.precision != "bf16":
            raise ValueError(
                "Perceiver implementation resolves to flash attention. "
                "Please set `precision: bf16` or `perceiver_implementation='naive'`."
            )

        perceiver_io = self.perceiver.build_io(
            self.embedding_dim,
            self.queries_dim,
            spec.out_channels,
            impl,
        )
        return SamudraMini(
            in_channels=(spec.history_channels + spec.forcing_channels),
            input_embedding_dim=self.embedding_dim,
            coordinate_embedding_dim=self.coordinate_embedding_dim,
            queries_dim=self.queries_dim,
            query_chunk_size=self.query_chunk_size,
            perceiver_io=perceiver_io,
            checkpointing=self.checkpointing,
        )


def _model_type(model: dict[str, Any]) -> str:
    """The type of a model config written before models had ``type:``.

    The U-Net settings every model once had name none of them: a model that
    doesn't read one rejects it, if it isn't the old default, as it validates.
    """
    builtins: dict[str, type[pydantic.BaseModel]] = {
        "samudra": SamudraConfig,
        "samudra_multi": SamudraMultiConfig,
        "samudra_mini": SamudraMiniConfig,
    }
    fields = {k: v for k, v in model.items() if k not in _UNET_SETTINGS}
    return infer_from_fields(fields, builtins, "model")


ModelSlot = Annotated[BaseModelConfig, MODELS.slot]


class DistributedConfig(BaseConfig):
    dist_url: str | None = None
    world_size: int | None = None
    rank: int | None = None
    gpu: int | None = None
    dist_backend: str | None = None


class SearchRunConfig(BaseConfig):
    """Identity of a training run managed by an architecture search."""

    name: str
    run_id: str | None = None
    candidate: str
    rung: int = Field(ge=0)
    target_epochs: int = Field(ge=1)
    executor: str
    code_commit: str | None = None
    code_layer_sha256: str | None = None
    container_image_ref: str | None = None
    container_git_commit: str | None = None
    artifacts_uri: str | None = None
    job_id: str | None = None
    parent_checkpoint: str | None = None


class ExperimentConfig(BaseConfig):
    name: str = "cm4_samudra"
    rand_seed: int = 1
    base_output_dir: str = "train"
    # we require this to be set by the user but have optional here
    # so we can leave it out of config files
    data_root: Location | None = None
    wandb: WandBConfig
    search: SearchRunConfig | None = None

    @cached_property
    def output_dir(self) -> Path:
        return Path(self.base_output_dir) / f"{self.name}"

    @cached_property
    def nets_dir(self) -> Path:
        return self.output_dir / "saved_nets"

    @cached_property
    def resolved_data_root(self) -> ResolvedLocation:
        # Default to the current directory when no data_root is given. Absolute
        # data locations (e.g. an s3:// demo source) ignore the root entirely, so
        # they run flagless; relative locations resolve against cwd and still
        # fail loudly at open() if the data isn't there.
        default_root = LocalLocation(path=Path.cwd())
        if self.data_root is None:
            return default_root
        return default_root.resolve(self.data_root)


class ProfilerConfig(BaseConfig):
    # How often (in batches processed) to take a snapshot of the CUDA memory
    # (None = no snapshots)
    cuda_snapshot_frequency: int | None = None

    def build(self, output_dir: Path, device: torch.device) -> "Profiler":
        if self.cuda_snapshot_frequency is not None and device.type != "cuda":
            raise ValueError(
                "cuda_snapshot_frequency is only supported on CUDA devices, got "
                f"{device.type}"
            )
        # Imported here: the profiler is a callback, and callbacks import config.
        from samudra.utils.profiler import Profiler

        return Profiler(output_dir, self.cuda_snapshot_frequency)


class RolloutValidationConfig(BaseConfig):
    """Configuration for expensive autoregressive validation during training."""

    model_steps: int = Field(
        default=-1,
        ge=-1,
        description=(
            "Number of autoregressive model steps to run over val_time for "
            "raw-field rollout validation. Use -1 to use the full validation "
            "period. Set rollout_validation to null to disable this path. "
            "Ignored when days is set."
        ),
    )
    days: list[int] = Field(
        default_factory=list,
        description=(
            "Forecast-day horizons to run over val_time for raw-field rollout "
            "validation, e.g. [30, 90, 180, 360], measured from the newest input "
            "state. A horizon that is not a whole number of model calls rounds "
            "down. Takes precedence over model_steps."
        ),
    )
    steps_forward: int = Field(
        default=1,
        ge=1,
        description=(
            "Number of autoregressive model steps to run per rollout validation "
            "chunk before recording metrics. Higher values reduce CPU/GPU "
            "synchronization overhead but increase target materialization memory."
        ),
    )
    frequency: int = Field(
        default=1,
        ge=1,
        description=(
            "How often to run rollout validation, in epochs. Epochs are 1-based, "
            "so a value of 10 runs on epochs 1, 11, 21, ..."
        ),
    )

    @pydantic.field_validator("model_steps")
    @classmethod
    def _model_steps_must_enable_rollout(cls, model_steps: int) -> int:
        if model_steps == 0:
            raise ValueError(
                "rollout_validation.model_steps must be positive or -1; set "
                "rollout_validation to null to disable rollout validation"
            )
        return model_steps

    @pydantic.field_validator("days")
    @classmethod
    def _days_must_be_positive(cls, days: list[int]) -> list[int]:
        invalid_days = [day for day in days if day <= 0]
        if invalid_days:
            raise ValueError(
                f"rollout_validation.days must be positive, got {invalid_days}"
            )
        return days


#: The validation scores a name stands for: each is a metric to minimize.
ValidationScoreName = Literal["validation_loss", "one_step_rmse", "rollout_rmse"]

#: Rollout validation logs its metrics under this prefix.
ROLLOUT_VALIDATION_PREFIX = "rollout_val/"


class ValidationScoreConfig(BaseConfig):
    """A logged metric that selects the best checkpoint, and which way is better.

    ``metric`` is a key of the epoch's logs, such as ``val/mean/loss``,
    ``rollout_val/360d/normalized_rmse/channel_mean`` or a metric an objective
    reports, ``val/<name>``. ``mode`` is ``min``, ``max``, or ``{target: t}``
    to keep the value nearest ``t``.
    """

    metric: str = Field(min_length=1)
    mode: ScoreMode = "min"


@dataclasses.dataclass(frozen=True)
class ScoreMonitor:
    """What a checkpoint monitors for a ``validation_score``.

    ``metric`` is the log key of the score, ``every`` how often (in epochs) it
    is logged, or ``None`` when one-step validation logs it every so many
    optimizer updates instead, ``mode`` which way is better, and ``identity``
    what a resumed run compares to keep its best score.
    """

    metric: str
    every: int | None
    identity: dict[str, Any]
    mode: ScoreMode = "min"

    @property
    def needs_rollout_validation(self) -> bool:
        """Whether rollout validation logs the score."""
        return self.metric.startswith(ROLLOUT_VALIDATION_PREFIX)


def _rollout_metric_horizon(
    metric: str, rollout_validation: "RolloutValidationConfig"
) -> dict[str, Any]:
    """The horizon a ``rollout_val/`` metric scores, checked against the config.

    With ``days``, rollout validation logs each horizon under
    ``rollout_val/<days>d/``; otherwise under ``rollout_val/`` alone.
    """
    horizon = metric.removeprefix(ROLLOUT_VALIDATION_PREFIX).split("/")[0]
    if rollout_validation.days:
        valid = [
            f"{ROLLOUT_VALIDATION_PREFIX}{days}d/" for days in rollout_validation.days
        ]
        days = next(
            (days for days in rollout_validation.days if horizon == f"{days}d"), None
        )
        if days is None or "/" not in metric.removeprefix(ROLLOUT_VALIDATION_PREFIX):
            raise ValueError(
                f"validation_score {metric!r} names no configured rollout horizon: "
                f"with rollout_validation.days, its metrics start with one of {valid}"
            )
        # "origin" as the rollout_rmse shorthand records it.
        return {"days": days, "origin": "newest_input"}
    if re.fullmatch(r"\d+d", horizon):
        raise ValueError(
            f"validation_score {metric!r} names a day horizon, but "
            "rollout_validation has no days: its metrics start with "
            f"{ROLLOUT_VALIDATION_PREFIX!r} and no horizon"
        )
    return {"model_steps": rollout_validation.model_steps}


def checkpoint_monitor(
    validation_score: ValidationScoreName | ValidationScoreConfig,
    rollout_validation: "RolloutValidationConfig | None",
    validation_every: "ValidationEvery | None" = None,
) -> ScoreMonitor:
    """What a checkpoint monitors for ``validation_score``.

    The names are shorthands for a metric to minimize. ``rollout_rmse`` is the
    longest configured rollout horizon's RMSE, and is logged as often as
    rollout validation runs; so is any metric under ``rollout_val/``. A
    ``val/`` metric is logged as often as one-step validation runs
    (``validation_every``, every epoch by default): every so many epochs, or,
    every so many updates, mid-epoch, where the checkpoint scores it. Other
    metrics are compared every epoch.
    """
    one_step_every = 1 if validation_every is None else validation_every.epochs
    if isinstance(validation_score, ValidationScoreConfig):
        metric = validation_score.metric
        identity = {"metric": metric, "mode": describe_mode(validation_score.mode)}
        if metric.startswith("train/batch/"):
            raise ValueError(
                f"validation_score {metric!r} is logged per batch, and checkpoints "
                "are chosen once an epoch: use the epoch mean, "
                f"{'train/mean/' + metric.removeprefix('train/batch/')!r}, or a "
                "val/ metric"
            )
        if metric.startswith("val/"):
            return ScoreMonitor(metric, one_step_every, identity, validation_score.mode)
        if not metric.startswith(ROLLOUT_VALIDATION_PREFIX):
            return ScoreMonitor(metric, 1, identity, validation_score.mode)
        if rollout_validation is None:
            raise ValueError(
                f"validation_score {metric!r} is logged by rollout validation, "
                "which needs rollout_validation"
            )
        identity["horizon"] = _rollout_metric_horizon(metric, rollout_validation)
        return ScoreMonitor(
            metric, rollout_validation.frequency, identity, validation_score.mode
        )

    identity = {"metric": validation_score}
    match validation_score, rollout_validation:
        case "validation_loss", _:
            return ScoreMonitor("val/mean/loss", one_step_every, identity)
        case "one_step_rmse", _:
            return ScoreMonitor(
                "val/reduced/normalized_rmse/channel_mean", one_step_every, identity
            )
        case "rollout_rmse", None:
            raise ValueError(
                "rollout_rmse checkpoint selection requires rollout_validation"
            )
        case "rollout_rmse", RolloutValidationConfig(days=days) if days:
            label = f"rollout_val/{max(days)}d"
            # "origin" separates these scores from ones saved when day horizons were
            # measured from the oldest input state and so covered fewer leads.
            identity["horizon"] = {"days": max(days), "origin": "newest_input"}
        case "rollout_rmse", RolloutValidationConfig(model_steps=model_steps):
            label = "rollout_val"
            identity["horizon"] = {"model_steps": model_steps}
        case _:
            raise ValueError(f"Unknown validation_score {validation_score!r}")
    return ScoreMonitor(
        f"{label}/normalized_rmse/channel_mean",
        rollout_validation.frequency,
        identity,
    )


# See backend.py for how these are turned into concrete devices
TrainBackendConfig = Literal["cpu", "cuda", "nccl", "auto"]


class LossConfig(BaseConfig, abc.ABC):
    """A training loss. Each registers under a name (``samudra.register_loss``),
    which a config's ``loss.type`` picks; ``loss: mse`` is short for
    ``loss: {type: mse}``.
    """

    type: str = Field(default="", description="The loss type.")

    @abc.abstractmethod
    def build(
        self, data: "OceanData", model: BaseModelConfig, device: torch.device
    ) -> LossFnWithContext:
        """The loss function, for ``data`` and the model ``model`` describes."""

    def callbacks(self, loss: LossFnWithContext, data: "OceanData") -> list["Callback"]:
        """Callbacks the built ``loss`` needs while training on ``data``; none
        by default.
        """
        return []


def _loss_type(loss: dict[str, Any]) -> str:
    """The type of a loss mapping written before losses had ``type:``, as the
    old union of the dynamic and gradient losses read it.
    """
    builtins: dict[str, type[pydantic.BaseModel]] = {
        "dynamic": DynamicLossConfig,
        "gradient": GradientLossConfig,
    }
    return infer_from_fields(loss, builtins, "loss")


LOSSES = new_registry(
    "loss",
    LossConfig,
    infer_type=_loss_type,
    decorator="samudra.register_loss",
)
L = TypeVar("L", bound=LossConfig)


def register_loss(name: str, *, replace: bool = False) -> Callable[[type[L]], type[L]]:
    """Register a loss config under ``name``, which ``loss.type`` then picks.

    The class subclasses ``LossConfig`` and returns its loss function from
    ``build(data, model, device)``. See ``samudra.registry`` for how plugins load.
    """
    return LOSSES.register(name, replace=replace)


class MetricLossConfig(LossConfig):
    """A loss that computes one metric."""

    _metric: ClassVar[LossMetric]

    def build(
        self, data: "OceanData", model: BaseModelConfig, device: torch.device
    ) -> LossFnWithContext:
        return loss_fn_from_metric(self._metric)


@register_loss("mse")
class MSELossConfig(MetricLossConfig):
    """Per-channel mean squared error over wet cells."""

    _metric = "mse"


@register_loss("legacy_mse")
class LegacyMSELossConfig(MetricLossConfig):
    """Per-channel mean squared error with land zeroed, averaged over every cell."""

    _metric = "legacy_mse"


@register_loss("mae")
class MAELossConfig(MetricLossConfig):
    """Per-channel mean absolute error with land zeroed, averaged over every cell."""

    _metric = "mae"


@register_loss("mse_mae")
class MSEMAELossConfig(MetricLossConfig):
    """The average of the squared and absolute errors per channel, land zeroed."""

    _metric = "mse_mae"


@register_loss("mse_diff_weighted")
class MSEDiffWeightedLossConfig(MetricLossConfig):
    """The first channel's squared error, then twice the squared error of each
    difference between adjacent channels, land zeroed.
    """

    _metric = "mse_diff_weighted"


@register_loss("dynamic")
class DynamicLossConfig(LossConfig):
    metric: LossMetric = "mse"
    limit: float | None = Field(
        description="The ratio of the largest weight to the smallest weight across all channels which we'll allow. Default of None means no limit.",
        default=None,
        ge=1.0,
    )

    def build(
        self, data: "OceanData", model: BaseModelConfig, device: torch.device
    ) -> LossFnWithContext:
        return DynamicLoss(
            loss_fn=loss_fn_from_metric(self.metric),
            limit=self.limit,
            device=device,
            num_channels=len(data.layout.prognostic_var_names),
        )

    def callbacks(self, loss: LossFnWithContext, data: "OceanData") -> list["Callback"]:
        from samudra.callbacks import LossScales

        assert isinstance(loss, DynamicLoss)
        return [LossScales(loss, data.layout)]


@register_loss("gradient")
class GradientLossConfig(LossConfig):
    # at the moment this metric is only used for the non-gradient loss
    # (and would take a bit of refactoring to make it work for the gradient loss too)
    # so we fix it to MAE for now until it's clear we what flexibility is needed here.
    # TODO(#497): support other metrics for the gradient loss
    metric: Literal["mae"] = "mae"
    alpha: float = Field(
        description="Scaling factor for the gradient penalty term (alpha in the gradient-weighted loss).",
        default=0.1,
        ge=0.0,
    )

    def build(
        self, data: "OceanData", model: BaseModelConfig, device: torch.device
    ) -> LossFnWithContext:
        # Longitude differences wrap as the model pads. A model without a
        # padding setting is on the global grid, which every model once
        # padded circularly by default. A model may declare `pad` as a mode
        # string of its own, checked as the globe padding checks its mode.
        pad = getattr(model, "pad", GlobePaddingConfig())
        if isinstance(pad, str):
            pad = GlobePaddingConfig.model_validate({"mode": pad})
        if not isinstance(pad, GlobePaddingConfig):
            raise ValueError(
                "The gradient loss takes its longitude padding from a globe "
                f"padding's mode; model.pad is a {type(pad).__name__}"
            )
        return GradientLoss(
            loss_fn=loss_fn_from_metric(self.metric),
            gradient_weight=self.alpha,
            pad_mode=pad.mode,
        )


LossSlot = Annotated[LossConfig, LOSSES.slot]


class ObjectiveConfig(BaseConfig, abc.ABC):
    """What training minimizes, from the loss: for example, the loss summed
    over a rollout. Each registers under a name (``samudra.register_objective``),
    which a config's ``objective.type`` picks. Without a type, it's ``rollout``.
    """

    type: str = Field(default="", description="The objective type.")

    @abc.abstractmethod
    def build(
        self, loss: LossFnWithContext, data: "OceanData"
    ) -> "Objective[ModelBatch]":
        """The objective, from the loss the config's ``loss`` builds."""


OBJECTIVES = new_registry(
    "objective",
    ObjectiveConfig,
    infer_type=lambda objective: "rollout",
    decorator="samudra.register_objective",
)
OBJ = TypeVar("OBJ", bound=ObjectiveConfig)


def register_objective(
    name: str, *, replace: bool = False
) -> Callable[[type[OBJ]], type[OBJ]]:
    """Register an objective config under ``name``, which ``objective.type``
    then picks. The class subclasses ``ObjectiveConfig`` and returns its
    objective from ``build(loss, data)``. See ``samudra.registry`` for how
    plugins load.
    """
    return OBJECTIVES.register(name, replace=replace)


@register_objective("rollout")
class RolloutObjectiveConfig(ObjectiveConfig):
    """The loss summed over an autoregressive rollout's steps."""

    detach_every: int = Field(
        default=0,
        ge=0,
        description=(
            "Detach the gradient every this many rollout steps; 0 never does. "
            "The old spelling is model.gradient_detach_interval."
        ),
    )
    delayed_loss_estimate: bool = Field(
        default=False,
        description=(
            "Estimate each step's loss from the previous batch, so the rollout "
            "doesn't wait for it. The old spelling is a top-level "
            "delayed_loss_estimate."
        ),
    )

    def build(
        self, loss: LossFnWithContext, data: "OceanData"
    ) -> "Objective[ModelBatch]":
        return Rollout(
            loss,
            detach_every=self.detach_every,
            delayed_loss_estimate=self.delayed_loss_estimate,
        )


ObjectiveSlot = Annotated[ObjectiveConfig, OBJECTIVES.slot]


class CallbackConfig(BaseConfig, abc.ABC):
    """A callback that observes training. Each registers under a name
    (``samudra.register_callback``), and a config lists the ones to run under
    ``callbacks``, each picked by ``type``.
    """

    type: str = Field(default="", description="The callback type.")

    @abc.abstractmethod
    def build(self, data: "OceanData", output_dir: Path) -> "Callback":
        """The callback, for the run's data and output directory. Its hooks get
        the trainer as it runs.
        """


CALLBACKS = new_registry(
    "callback",
    CallbackConfig,
    decorator="samudra.register_callback",
)
CB = TypeVar("CB", bound=CallbackConfig)


def register_callback(
    name: str, *, replace: bool = False
) -> Callable[[type[CB]], type[CB]]:
    """Register a callback config under ``name``, which an entry of
    ``callbacks`` then picks with ``type``. The class subclasses
    ``CallbackConfig`` and returns its callback from ``build(data,
    output_dir)``. See ``samudra.registry`` for how plugins load.
    """
    return CALLBACKS.register(name, replace=replace)


CallbackSlot = Annotated[CallbackConfig, CALLBACKS.slot]


def _migrate_objective_config(data: dict[str, Any]) -> dict[str, Any]:
    """``data`` with the rollout settings training configs once spelled
    elsewhere (a top-level ``delayed_loss_estimate``, and
    ``model.gradient_detach_interval``) moved into ``objective``.
    """
    old = {}
    if "delayed_loss_estimate" in data:
        data = dict(data)
        old["delayed_loss_estimate"] = data.pop("delayed_loss_estimate")
    model = data.get("model")
    if isinstance(model, dict) and "gradient_detach_interval" in model:
        model = dict(model)
        old["detach_every"] = model.pop("gradient_detach_interval")
        data = {**data, "model": model}
    if not old:
        return data
    objective = data.get("objective", {})
    if isinstance(objective, str):
        objective = {"type": objective}
    elif isinstance(objective, pydantic.BaseModel):
        objective = objective.model_dump()
    objective = dict(objective)
    defaults = RolloutObjectiveConfig.model_fields
    if objective.get("type", "rollout") != "rollout":
        # Saved configs spell out the defaults, which mean nothing to another
        # objective; anything else would be lost.
        changed = {k: v for k, v in old.items() if v != defaults[k].default}
        if changed:
            raise ValueError(
                f"{sorted(changed)} configure the rollout objective, but "
                f"objective.type is {objective['type']!r}"
            )
        return data
    for key, value in old.items():
        if key in objective and objective[key] != value:
            raise ValueError(
                f"objective.{key} is {objective[key]!r} but its old spelling "
                f"says {value!r}: set only objective.{key}"
            )
        objective[key] = value
    return {**data, "objective": objective}


def _as_ints(values: Any) -> Any:
    """``values`` as a list of ints, as validation will read them; as given if
    they don't read as ints, for validation to reject.
    """
    try:
        return pydantic.TypeAdapter(list[int]).validate_python(values)
    except pydantic.ValidationError:
        return values


class RolloutStage(BaseConfig):
    """One stage of the training rollout curriculum."""

    length: int = Field(
        ge=1,
        description="Model calls per training rollout, all backpropagated through.",
    )
    from_epoch: int = Field(
        default=1,
        ge=1,
        description="First epoch of this stage (1-based). The stage lasts until the "
        "next stage's `from_epoch`.",
    )
    batch_size: int | None = Field(
        default=None,
        ge=1,
        description="Micro-batch size in this stage; defaults to the top-level "
        "`batch_size`. Memory grows with rollout length times batch size, so long "
        "stages can shrink it and raise `gradient_accumulation_steps` to keep the "
        "effective batch. That keeps the batch each gradient averages over, but not "
        "per-micro-batch statistics such as BatchNorm's (`norm: batch`).",
    )
    gradient_accumulation_steps: int | None = Field(
        default=None,
        ge=1,
        description="Gradient accumulation in this stage; defaults to the top-level "
        "`gradient_accumulation_steps`.",
    )


class RolloutCurriculum(BaseConfig):
    """Training rollout lengths over epochs, as a list of stages.

    Written in YAML either as one length (``steps: 4``) or as a list of stages
    (``steps: [{length: 1}, {length: 4, from_epoch: 30}]``).
    """

    stages: list[RolloutStage] = Field(min_length=1)

    @pydantic.model_validator(mode="before")
    @classmethod
    def from_shorthand(cls, data: Any) -> Any:
        if isinstance(data, int) and not isinstance(data, bool):
            return {"stages": [{"length": data}]}
        if isinstance(data, list):
            return {"stages": data}
        return data

    @pydantic.model_validator(mode="after")
    def validate_epochs(self) -> Self:
        starts = [stage.from_epoch for stage in self.stages]
        if starts[0] != 1:
            raise ValueError(
                f"the first stage must start at epoch 1, got from_epoch={starts[0]}"
            )
        if any(b <= a for a, b in zip(starts, starts[1:])):
            raise ValueError(
                f"stages' from_epoch must strictly increase, got {starts}; give every "
                "stage after the first a from_epoch"
            )
        return self


class OptimizerConfig(BaseConfig, abc.ABC):
    """The optimizer. The learning rate is the top-level ``learning_rate``.

    Each registers under a name (``samudra.register_optimizer``), which a
    config's ``optimizer.type`` picks. Without a type, it's ``adam``.
    """

    type: str = Field(default="", description="The optimizer type.")

    @abc.abstractmethod
    def build(
        self, learning_rate: float
    ) -> Callable[[Iterable[torch.nn.Parameter]], torch.optim.Optimizer]:
        """A function from parameters to the optimizer this config describes."""


OPTIMIZERS = new_registry(
    "optimizer",
    OptimizerConfig,
    infer_type=lambda optimizer: "adam",
    decorator="samudra.register_optimizer",
)
OC = TypeVar("OC", bound=OptimizerConfig)


def register_optimizer(
    name: str, *, replace: bool = False
) -> Callable[[type[OC]], type[OC]]:
    """Register an optimizer config under ``name``, which ``optimizer.type``
    then picks. The class subclasses ``OptimizerConfig`` and returns, from
    ``build(learning_rate)``, a function from parameters to the optimizer. See
    ``samudra.registry`` for how plugins load.
    """
    return OPTIMIZERS.register(name, replace=replace)


@register_optimizer("adam")
class AdamConfig(OptimizerConfig):
    """Adam."""

    _optimizer: ClassVar[Callable[..., torch.optim.Optimizer]] = torch.optim.Adam
    betas: tuple[float, float] = Field(
        default=(0.9, 0.999),
        description=(
            "Decay rates of the moving averages of the gradient and its square. "
            "A lower second rate (such as 0.95) adapts faster to sudden large "
            "gradients."
        ),
    )
    eps: float = Field(default=1e-8, gt=0)
    weight_decay: float = Field(default=0.0, ge=0)

    def build(
        self, learning_rate: float
    ) -> Callable[[Iterable[torch.nn.Parameter]], torch.optim.Optimizer]:
        return partial(
            self._optimizer,
            lr=learning_rate,
            betas=self.betas,
            eps=self.eps,
            weight_decay=self.weight_decay,
        )


@register_optimizer("adamw")
class AdamWConfig(AdamConfig):
    """AdamW: Adam with decoupled weight decay."""

    _optimizer: ClassVar[Callable[..., torch.optim.Optimizer]] = torch.optim.AdamW


OptimizerSlot = Annotated[OptimizerConfig, OPTIMIZERS.slot]


class DDPConfig(BaseConfig):
    """Settings for DistributedDataParallel (DDP), which trains on several GPUs."""

    find_unused_parameters: bool = Field(
        default=False,
        description=(
            "Let some parameters get no gradient on a step, as with drop-path "
            "(randomly skipped blocks) or idle experts. It costs a pass over "
            "the autograd graph each step, so it is off by default."
        ),
    )


class ValidationEvery(BaseConfig):
    """How often one-step validation runs: every ``epochs`` epochs (1-based,
    so epochs 1, 1 + N, ...), or every ``updates`` optimizer updates. Set one.
    """

    epochs: int | None = Field(default=None, ge=1)
    updates: int | None = Field(default=None, ge=1)

    @pydantic.model_validator(mode="after")
    def _one_cadence(self) -> Self:
        if (self.epochs is None) == (self.updates is None):
            raise ValueError(
                "validation_every takes one of epochs or updates, as "
                "{epochs: N} or {updates: N}"
            )
        return self


class TrainConfig(TopLevelConfig):
    # Training parameters
    disk_mode: bool = True
    save_freq: int = 5
    validation_image_log_freq: int = Field(
        default=10,
        ge=1,
        description=(
            "How often to log expensive validation images. Epochs are 1-based, so "
            "a value of 10 logs on epochs 1, 11, 21, ..."
        ),
    )
    rollout_validation: RolloutValidationConfig | None = None
    validation_every: ValidationEvery = Field(
        # A factory, not an instance: the settings loader merges an instance
        # default into what the user gives, so {updates: N} would gain epochs: 1.
        default_factory=lambda: ValidationEvery(epochs=1),
        description=(
            "How often one-step validation runs: ``{epochs: N}`` (every epoch "
            "by default) or ``{updates: N}`` optimizer updates, for runs whose "
            "epochs are long. With updates, validation runs mid-epoch, its "
            "metrics are logged with that batch, the best checkpoint is "
            "chosen there, and images are logged every "
            "``validation_image_log_freq`` validations. Rollout validation "
            "keeps its own ``rollout_validation.frequency``."
        ),
    )
    validation_score: ValidationScoreName | ValidationScoreConfig = Field(
        default="validation_loss",
        description=(
            "Score for checkpoint selection and search: any logged metric with a "
            "direction, {metric: <log key>, mode: min | max | {target: <value>}}, "
            "or a name for a metric to minimize. validation_loss is val/mean/loss. "
            "one_step_rmse uses normalized, "
            "area-weighted RMSE averaged over channels and validation samples. "
            "rollout_rmse uses normalized, "
            "area-weighted RMSE averaged over channels and time at the longest "
            "configured rollout horizon. A metric under rollout_val/ is compared "
            "only on rollout epochs."
        ),
    )

    epochs: int = 120
    preemptible: bool = True
    batch_size: int = 2
    learning_rate: float = 2e-4
    optimizer: OptimizerSlot = AdamConfig()
    grad_clip: float = Field(
        default=1.0,
        gt=0,
        description=(
            "The largest gradient norm an optimizer step uses; larger gradients "
            "are scaled down to it. A non-finite norm stops training."
        ),
    )
    gradient_accumulation_steps: int = 1
    scheduler: ScheduleSlot | None = None
    ddp: DDPConfig = Field(
        default=DDPConfig(),
        description="DistributedDataParallel settings, for training on several GPUs.",
    )
    loss: LossSlot = MSELossConfig()
    finetune: bool = False
    resume_ckpt_path: str | None = None
    debug: bool = False
    test_using_ema: bool = True
    ema_decay: float = 0.999
    faster_decay_at_start: bool = True
    objective: ObjectiveSlot = Field(
        default=RolloutObjectiveConfig(),
        description="What training minimizes, from the loss.",
    )
    backend: TrainBackendConfig = "auto"

    # Profiling parameters
    profiler: ProfilerConfig = ProfilerConfig()

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        data = kwargs.get("data")
        if isinstance(data, DataConfig):
            # The settings base dumps a config built in code with every field
            # spelled out, defaults included; pass on only the fields it set,
            # so the old data_stride can tell a set data.strides from a default.
            kwargs["data"] = {
                name: getattr(data, name) for name in data.model_fields_set
            }
        super().__init__(*args, **kwargs)

    data_stride: CliSuppress[list[int] | None] = Field(
        default=None,
        exclude=True,
        description="The way to configure data.strides, which has now moved.",
    )

    # Data parameters at root level
    steps: RolloutCurriculum = Field(
        default=RolloutCurriculum.model_validate(4),
        description=(
            "Training rollout length: one number for a fixed length, or a list of "
            "stages, each with its `length`, `from_epoch` and optionally its own "
            "`batch_size` and `gradient_accumulation_steps`."
        ),
    )
    post_train_eval: "PostTrainEvalConfig | None" = None

    # Config components
    experiment: ExperimentConfig
    data: DataConfig
    model: ModelSlot
    callbacks: list[CallbackSlot] = Field(
        default=[],
        description=(
            "Extra callbacks, each picked by ``type``; register one with "
            "``samudra.register_callback``. They run after Samudra's own "
            "validation callbacks and before ``Checkpoint`` and ``WandBLogging``, "
            "so the metrics they add are logged and can select checkpoints; one "
            "that raises at the end of an epoch stops that epoch's checkpoint."
        ),
    )

    @pydantic.model_validator(mode="before")
    @classmethod
    def _migrate_objective(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        return _migrate_objective_config(data)

    @pydantic.model_validator(mode="before")
    @classmethod
    def _migrate_data_stride(cls, data: Any) -> Any:
        """Move the old top-level ``data_stride`` to ``data.strides``.

        Both set to different strides is a conflict.
        """
        if not isinstance(data, dict) or "data_stride" not in data:
            return data
        data = dict(data)
        strides = data.pop("data_stride")
        if strides is None:
            return data
        given = data.get("data")
        if isinstance(given, DataConfig):
            # A built config keeps its sources as built.
            set_strides = given.strides if "strides" in given.model_fields_set else None
            moved: Any = given.model_copy(update={"strides": list(strides)})
        else:
            given = dict(given or {})
            set_strides = given.get("strides")
            moved = {**given, "strides": strides}
        if set_strides is not None and _as_ints(set_strides) != _as_ints(strides):
            raise ValueError(
                f"data.strides is {list(set_strides)} but its old spelling, "
                f"data_stride, says {list(strides)}: set one. To override a "
                "config that spells it the old way, pass --data_stride"
            )
        data["data"] = moved
        return data

    @pydantic.model_validator(mode="before")
    @classmethod
    def from_legacy_steps(cls, data: Any) -> Any:
        """Read the old parallel lists, ``steps: [1, 4]`` with ``step_transition``.

        ``steps[i]`` trained from epoch ``step_transition[i - 1]``, so the
        translation to stages is exact.
        """
        if not isinstance(data, dict):
            return data
        steps = data.get("steps")
        transitions = data.get("step_transition", [])
        if not (
            isinstance(steps, list)
            and all(isinstance(s, int) and not isinstance(s, bool) for s in steps)
        ):
            # New-form steps (for example a CLI `--steps=64` over an old YAML) with
            # the old default `step_transition: []` mean one stage per entry.
            if transitions:
                raise ValueError(
                    f"step_transition {transitions} only applies to steps written as "
                    "a list of lengths; give each stage a from_epoch instead"
                )
            return {k: v for k, v in data.items() if k != "step_transition"}
        if len(transitions) != len(steps) - 1:
            raise ValueError(
                f"legacy step_transition {transitions} needs one entry fewer than "
                f"steps {steps}; write steps as a list of stages instead"
            )
        # FutureWarning, not DeprecationWarning: Python shows it to users by default.
        warnings.warn(
            "steps as a list of lengths with step_transition is deprecated; write "
            "steps as one length or a list of {length, from_epoch} stages",
            FutureWarning,
            stacklevel=2,
        )
        starts = [1, *transitions]
        rest = {k: v for k, v in data.items() if k != "step_transition"}
        return {
            **rest,
            "steps": [
                {"length": n, "from_epoch": e}
                for n, e in zip(steps, starts, strict=True)
            ],
        }

    @pydantic.model_validator(mode="after")
    def warn_unreached_stages(self) -> Self:
        # A warning, not an error: search rungs shorten `epochs` on purpose.
        unreached = [s.length for s in self.steps.stages if s.from_epoch > self.epochs]
        if unreached:
            warnings.warn(
                f"stages with lengths {unreached} start after the last epoch "
                f"({self.epochs}) and never run",
                stacklevel=2,
            )
        return self

    def curriculum(self) -> Curriculum:
        """The curriculum ``steps`` describes, with the batch defaults filled in."""
        return Curriculum.from_stages(
            [
                (
                    stage.from_epoch,
                    stage.length,
                    self.batch_size if stage.batch_size is None else stage.batch_size,
                    self.gradient_accumulation_steps
                    if stage.gradient_accumulation_steps is None
                    else stage.gradient_accumulation_steps,
                )
                for stage in self.steps.stages
            ]
        )

    def stage_at(self, epoch: int) -> TrainStage:
        """The curriculum stage that trains ``epoch``, with its batch settings."""
        return self.curriculum().stage_at(epoch)

    @pydantic.model_validator(mode="after")
    def validate_checkpoint_metric(self) -> Self:
        monitor = checkpoint_monitor(self.validation_score, self.rollout_validation)
        if monitor.metric == "val/mean/loss" and isinstance(
            self.loss, DynamicLossConfig
        ):
            raise ValueError(
                "validation_loss scoring cannot use a dynamically weighted loss"
            )
        self.model.target.configure_data(self.data)
        if self.experiment.search is not None and self.validation_every.epochs != 1:
            raise ValueError(
                "An architecture search reads one-step validation every epoch: "
                "leave validation_every at {epochs: 1}"
            )
        if monitor.needs_rollout_validation:
            assert self.rollout_validation is not None, "checkpoint_monitor checks"
            if len(self.data.sources) != 1:
                raise ValueError(
                    "rollout validation checkpoint selection requires a single "
                    "data source"
                )
            search = self.experiment.search
            if search is not None and not should_run_on_epoch_freq(
                search.target_epochs, self.rollout_validation.frequency
            ):
                raise ValueError(
                    "Rollout validation must run at every rung endpoint: epoch "
                    f"{search.target_epochs} is not a rollout_validation epoch "
                    f"(every {self.rollout_validation.frequency}, from epoch 1)"
                )
        return self

    def prepare_output_dirs(self) -> None:
        self.experiment.nets_dir.mkdir(parents=True, exist_ok=True)
        self.experiment.output_dir.mkdir(parents=True, exist_ok=True)


class ObsMetricsConfig(BaseConfig):
    """Where the observation products live, and over what period to score.

    Supplying this block is what turns observation metrics on: an eval job then
    compares its rollout against DUACS, OISST and ARGO-IAP once the rollout is
    on disk. Omit it (or pass `--observations=null`) to skip that phase.
    """

    duacs_location: Location = Field(
        default=UnresolvedLocation(path="obs/duacs.zarr"),
        description="DUACS surface geostrophic velocity, on its native grid.",
    )
    oisst_location: Location = Field(
        default=UnresolvedLocation(path="obs/oisst.zarr"),
        description="OISST sea-surface temperature, on its native grid.",
    )
    argo_iap_location: Location = Field(
        default=UnresolvedLocation(path="obs/argo-iap.zarr"),
        description="ARGO-IAP gridded temperature, on its native grid.",
    )
    rmse_start: str = Field(
        default="2015-01-01",
        description=(
            "Start of the primary scoring window. Must begin a complete calendar "
            "year: the score and its bootstrap both use equal-year blocks."
        ),
    )
    rmse_end: str = Field(
        default="2022-12-31",
        description="End of the primary scoring window; must end a complete calendar year.",
    )
    bootstrap_samples: int = Field(
        default=10_000,
        ge=0,
        description="Calendar-year block-bootstrap draws for the 95% CI; 0 disables.",
    )
    velocity_kind: Literal["absolute", "anomaly"] = Field(
        default="absolute",
        description=(
            "Which DUACS geostrophic velocity to compare against. 'absolute' "
            "matches the model velocity derived from zos."
        ),
    )
    baselines: list[str] = Field(
        default_factory=lambda: ["om4"],
        description=(
            "Reference rollouts scored alongside the model. 'om4' scores the "
            "ground-truth OM4 data already staged for the eval, which is what "
            "makes the model's own numbers interpretable."
        ),
    )

    @model_validator(mode="after")
    def _check(self) -> "ObsMetricsConfig":
        unknown = set(self.baselines) - {"om4"}
        if unknown:
            raise ValueError(f"Unknown baselines {sorted(unknown)}; supported: ['om4']")
        if self.window[0] > self.window[1]:
            raise ValueError(
                f"rmse_start ({self.rmse_start}) must not be after rmse_end "
                f"({self.rmse_end})"
            )
        return self

    @property
    def window(self) -> tuple[pd.Timestamp, pd.Timestamp]:
        """The scoring window, with a date-only end bound taken to end-of-day.

        OM4 samples are stamped at 12:00, so a bare `2022-12-31` end bound would
        exclude that day's sample. Currently masked because the observation
        products end earlier and the window gets trimmed to the shared span, but
        it becomes a silent one-sample loss the moment coverage extends past
        `rmse_end` -- and the 7.5-day tolerance in the complete-calendar-year
        check is far too loose to notice.
        """
        end = pd.Timestamp(self.rmse_end)
        if end == end.normalize():
            end = end + pd.Timedelta(days=1) - pd.Timedelta(1, "ns")
        return pd.Timestamp(self.rmse_start), end


class ScorecardConfig(BaseConfig):
    """Score a finished rollout against reference forecasts and the track's champion.

    Supplying this block turns the scorecard on, like `observations`. See
    `samudra.metrics.scorecard` for what is scored and how the gate decides.
    """

    track: str = Field(
        description=(
            "The track this model competes on: one dataset version, resolution "
            "and variable set, e.g. 'om4-v2026-09-onedeg-thermo_dynamic_all'. "
            "Recorded in the scorecard so tracks are never compared by mistake."
        ),
    )
    climatology_location: Location = Field(
        description=(
            "Pentad-of-year climatology of the truth over the training split, "
            "built once per track by `python -m samudra.metrics.scorecard.climatology`."
        ),
    )
    champion: str | None = Field(
        default=None,
        description=(
            "Directory or URL of the champion's scorecard (holding scorecard.parquet "
            "and meta.json). Omit to score without a comparison."
        ),
    )
    years: tuple[int, int] = Field(
        default=(2015, 2022),
        description=(
            "First and last complete calendar years of the scoring window. "
            "They are the bootstrap blocks and the pairing unit against the champion."
        ),
    )
    bootstrap_samples: int = Field(default=10_000, ge=0)
    max_sst_above_truth: float = Field(
        default=2.0,
        description="Gate: the rollout's warmest temperature may exceed the truth's by this (degC).",
    )
    min_temperature_below_truth: float = Field(
        default=1.0,
        description="Gate: its coldest temperature may fall below the truth's by this (degC).",
    )
    gated_metrics: list[str] = Field(
        default_factory=lambda: ["skill_vs_climatology", "bias"],
        description="Layer-level window metrics whose regression against the champion fails the gate.",
    )
    regression_level: float = Field(default=0.99, gt=0.5, lt=1.0)

    @model_validator(mode="after")
    def _check(self) -> "ScorecardConfig":
        if self.years[0] > self.years[1]:
            raise ValueError(f"years {self.years} must be (first, last)")
        return self

    @property
    def year_list(self) -> list[int]:
        return list(range(self.years[0], self.years[1] + 1))


# See backend.py for how these are turned into concrete devices
EvalBackendConfig = Literal["cpu", "cuda", "auto"]


class PostTrainEvalConfig(BaseConfig):
    eval_config_path: Path
    viz_config_path: Path | None = None
    last_n_checkpoints: int | None = Field(default=None, ge=1)
    epochs: list[int] | None = Field(
        default=None,
        description="Explicit list of checkpoint epochs (matching ckpt_<epoch>.pt) "
        "to evaluate; the final EMA checkpoint is always added. Mutually "
        "exclusive with last_n_checkpoints.",
    )

    @pydantic.model_validator(mode="after")
    def _check_checkpoint_selection(self) -> "PostTrainEvalConfig":
        if self.last_n_checkpoints is not None and self.epochs is not None:
            raise ValueError("set only one of last_n_checkpoints or epochs, not both")
        if self.epochs is not None and len(self.epochs) == 0:
            raise ValueError("epochs must be a non-empty list when provided")
        return self

    def build(
        self,
        nets_dir: Path,
        output_dir: Path,
        data_root: ResolvedLocation,
    ) -> "CheckpointSweep":
        """Build the runtime sweep."""
        return CheckpointSweep(
            eval_config_path=self.eval_config_path,
            checkpoint_paths=CheckpointPaths(nets_dir),
            data_root=data_root,
            sweep_output_dir=output_dir / "evals",
            viz_config_path=self.viz_config_path,
            last_n_checkpoints=self.last_n_checkpoints,
            checkpoints=self.epochs,
        )


class PostTrainEvalCliConfig(TopLevelConfig):
    """Evaluate the saved checkpoints of an already-finished training run."""

    post_train_eval: PostTrainEvalConfig
    run_dir: Path
    data_root: Location

    def build(self) -> "CheckpointSweep":
        return self.post_train_eval.build(
            nets_dir=self.run_dir / "saved_nets",
            output_dir=self.run_dir,
            data_root=LocalLocation(path=Path.cwd()).resolve(self.data_root),
        )


class EvalConfig(TopLevelConfig):
    # Basic parameters
    debug: bool = False
    save_zarr: bool = False
    disk_mode: bool = True
    # we require this to be set by the user but have optional here
    # so we can leave it out of config files
    ckpt_path: str | None = None
    num_model_steps_forward: int = 200
    backend: EvalBackendConfig = "auto"

    # Config components
    experiment: ExperimentConfig
    data: DataConfig
    model: ModelSlot
    observations: ObsMetricsConfig | None = Field(
        default=None,
        description=(
            "Observation-based metrics computed after the rollout finishes. "
            "Present means enabled; omit to skip the phase."
        ),
    )

    scorecard: ScorecardConfig | None = Field(
        default=None,
        description=(
            "Skill against reference forecasts and the champion, computed after "
            "the rollout finishes. Present means enabled."
        ),
    )

    @pydantic.model_validator(mode="after")
    def _scorecard_needs_a_saved_rollout(self) -> Self:
        if self.scorecard is not None and not self.save_zarr:
            raise ValueError(
                "scorecard requires save_zarr=true: it scores the predictions.zarr "
                "the rollout writes."
            )
        return self

    @pydantic.model_validator(mode="after")
    def _target_fits_the_data(self) -> Self:
        self.model.target.configure_data(self.data)
        return self

    @pydantic.model_validator(mode="after")
    def _observations_need_a_saved_rollout(self) -> Self:
        # Caught here rather than after the rollout: observation metrics score a
        # rollout read back from disk, and discovering the misconfiguration at
        # the end would waste the whole job.
        if self.observations is not None and not self.save_zarr:
            raise ValueError(
                "observations requires save_zarr=true: the metrics are computed "
                "from the predictions.zarr the rollout writes."
            )
        return self

    def prepare_output_dirs(self) -> None:
        self.experiment.output_dir.mkdir(parents=True, exist_ok=True)


AnyTopLevelConfig = TrainConfig | EvalConfig

open_registries()
