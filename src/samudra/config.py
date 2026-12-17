# SPDX-FileCopyrightText: 2026 Samudra Authors
#
# SPDX-License-Identifier: Apache-2.0

import abc
import datetime
from collections.abc import Sequence
from functools import cached_property, partial
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any, Literal, Self, assert_never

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
from torch import nn
from torch.nn import GELU

from samudra.config_base import BaseConfig, TopLevelConfig
from samudra.conservation import HeatBudgetClosure, joules_per_step, load_geometry
from samudra.constants import (
    DataLayout,
    GridSize,
    GridType,
    LoaderVersion,
    build_llc_layout,
    build_om4_layout,
)
from samudra.models import Samudra, SamudraMini, SamudraMulti
from samudra.models.base import BaseModel, RolloutLabel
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
from samudra.models.residual import ResidualHead, ResidualScale
from samudra.post_train_eval import CheckpointSweep
from samudra.utils.data import (
    CanonicalReader,
    CanonicalSource,
    ChannelStatistics,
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
    UnresolvedLocation,
    sibling_location,
)
from samudra.utils.loss import (
    BandBiasPenalty,
    DynamicLoss,
    GradientLoss,
    LossFnWithContext,
    LossMetric,
    MultiscaleLoss,
    loss_fn_from_metric,
)
from samudra.utils.profiler import Profiler
from samudra.utils.schedule import SchedulerConfig
from samudra.utils.train import CheckpointPaths

if TYPE_CHECKING:
    from samudra.data_backend import TrainingSourceBackend
    from samudra.datasets import TrainBatchLoader, TrainingWindows
    from samudra.utils.samplers import BatchSchedule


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


type DataSourceType = Literal["om4", "cm4", "llc"]


class BaseDataSourceConfig[SourceTimeConfigT: TimeConfig](BaseConfig, abc.ABC):
    type: DataSourceType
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
            "(``model.residual.scale: increment_rms``) sets it by the naming "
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
        use_dask: bool,
        is_primary: bool,
        include_inference: bool,
        source_backend: "TrainingSourceBackend",
    ) -> SourceSplits:
        source = self._build_source(
            data_root,
            turn_on_dask=use_dask,
            source_backend=source_backend,
        )
        inference_source = None
        if include_inference and is_primary and self.inference_time is not None:
            if use_dask:
                full_inference_source = source
            else:
                full_inference_source = self._build_source(
                    data_root,
                    turn_on_dask=True,
                    source_backend=source_backend,
                )
            inference_source = full_inference_source.slice_time(self.inference_time)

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
    ) -> "TrainBatchLoader":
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
    ) -> "TrainBatchLoader":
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
    ) -> "TrainBatchLoader":
        from samudra.native_loader import CudaPrefetch, HostPrefetch, NativeBatchLoader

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


class Om4FamilyDataSourceConfig[Om4FamilyTimeConfigT: Om4TimeConfig | Cm4TimeConfig](
    BaseDataSourceConfig[Om4FamilyTimeConfigT]
):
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


class Om4DataSourceConfig(Om4FamilyDataSourceConfig[Om4TimeConfig]):
    type: Literal["om4"] = "om4"


class Cm4DataSourceConfig(Om4FamilyDataSourceConfig[Cm4TimeConfig]):
    type: Literal["cm4"] = "cm4"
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


class LlcDataSourceConfig(BaseDataSourceConfig[LlcTimeConfig]):
    type: Literal["llc"] = "llc"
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


DataSourceConfig = Annotated[
    Om4DataSourceConfig | Cm4DataSourceConfig | LlcDataSourceConfig,
    Field(discriminator="type"),
]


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
    loader_version: str = str(LoaderVersion.OM4_TORCH.value)
    normalize_before_mask: bool = True
    masked_fill_value: float = 0.0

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
    ) -> DataBundle:
        loader_version = LoaderVersion(self.loader_version)
        use_dask = loader_version != LoaderVersion.OM4_TORCH

        source_backend = self.loading.build_source_backend()
        source_splits = [
            source_cfg.build(
                data_root,
                use_dask=use_dask,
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
            loader_version=loader_version,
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
            pad: str,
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
        pad: str,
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


class ResidualConfig(BaseConfig):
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

    def configure_data(self, data: DataConfig, data_stride: Sequence[int]) -> None:
        """Check the data suits this head, and request the statistics it needs.

        q is the RMS of one stored step, so with ``increment_rms`` every model
        step must be one stored step: no stride.
        """
        if not self.needs_increment_rms:
            return
        if any(stride != 1 for stride in data_stride):
            # A stride of s makes each model step span s stored steps.
            raise ValueError(
                "residual.scale='increment_rms' needs data_stride == [1]; q is the "
                f"RMS of a single step, got data_stride={list(data_stride)}"
            )
        if len(data.sources) != 1:
            raise ValueError(
                "residual.scale='increment_rms' is defined for a single data "
                "source's normalization"
            )
        data.sources[0].require_increment_rms()

    def build(
        self,
        *,
        prog_channels: int,
        out_channels: int,
        input_steps: int,
        statistics: ChannelStatistics | None,
    ) -> ResidualHead:
        n_var, remainder = divmod(prog_channels, input_steps)
        if not n_var or remainder or out_channels % n_var:
            raise ValueError(
                f"Got {prog_channels} input and {out_channels} output channels for "
                f"{input_steps} input steps: not whole steps of the same variables"
            )
        if not self.needs_increment_rms:
            scale = torch.ones(n_var)
        else:
            if statistics is None:
                raise ValueError(
                    "residual.scale='increment_rms' needs the data source's "
                    "prognostic statistics"
                )
            scale = torch.from_numpy(statistics.normalized_increment_rms()).float()
            if scale.numel() != n_var:
                raise ValueError(f"Got {scale.numel()} scales for {n_var} variables")
        return ResidualHead(
            scale=scale, output_steps=out_channels // n_var, scale_kind=self.scale
        )


def _residual_flag(value: Any) -> Any:
    """Read ``residual: true`` as the default head and ``false`` as none."""
    if value is True:
        return ResidualConfig()
    if value is False:
        return None
    return value


# ``model.residual``: a ResidualConfig, ``true`` for its defaults, or
# ``false``/omitted for no residual head.
ResidualSetting = Annotated[
    ResidualConfig | None,
    pydantic.BeforeValidator(
        _residual_flag, json_schema_input_type=ResidualConfig | bool | None
    ),
]


class HeatBudgetClosureConfig(BaseConfig):
    """Close the global heat budget of every predicted step (HeatBudgetClosure).

    After each step, the change in global heat content is set to the surface
    heat flux of the newest input step times ``step_days``, plus
    ``offset_zj_per_year`` per step. The correction is spread over the ocean as
    ``spread`` says. It runs in training and in rollouts, and gradients flow
    through it. One output step only.
    """

    geometry: str = Field(
        description=(
            "An .npz written by `python -m samudra.conservation geometry`: each "
            "cell's ocean volume per level (m^3), its ocean area at the surface "
            "(m^2), and the latitudes they were built for. Relative paths resolve "
            "against experiment.data_root."
        ),
    )
    offset_zj_per_year: float = Field(
        description=(
            "Added to the budget, in ZJ/yr: the part of the stored data's heat "
            "change that the surface flux doesn't explain, measured from the data "
            "alone. Required, so that a zero is a choice."
        ),
    )
    spread: Literal["uniform", "level_shares", "learned_level_shares"] = Field(
        default="uniform",
        description=(
            "'uniform' shifts every wet cell's temperature equally; "
            "'level_shares' gives each level a fixed share of the heat; "
            "'learned_level_shares' learns the shares, starting from uniform."
        ),
    )
    level_shares: list[float] | None = Field(
        default=None,
        description="Each level's share of the heat, top down, for 'level_shares'.",
    )
    step_days: float = Field(
        default=5.0,
        gt=0.0,
        description=(
            "One step's length. Fixed: OM4's 16 six-day steps across leap-year "
            "boundaries get a five-day budget."
        ),
    )
    variable: str = Field(default="thetao", description="The temperature variable.")
    flux_variable: str = Field(
        default="hfds", description="The surface heat flux, positive into the ocean."
    )

    @model_validator(mode="after")
    def check_shares(self) -> Self:
        if (self.spread == "level_shares") != (self.level_shares is not None):
            raise ValueError(
                "level_shares goes with, and only with, spread 'level_shares'"
            )
        return self

    def build(
        self,
        *,
        source: CanonicalSource,
        prognostic_var_names: Sequence[str],
        boundary_var_names: Sequence[str],
        input_steps: int,
        data_root: ResolvedLocation,
    ) -> HeatBudgetClosure:
        """Build the layer for one source's channels, statistics and grid."""
        names = list(prognostic_var_names)
        levels: dict[int, int] = {}
        for index, name in enumerate(names):
            var, sep, suffix = name.rpartition("_")
            if sep and suffix.isdigit() and var == self.variable:
                levels[int(suffix)] = index
        if not levels or sorted(levels) != list(range(len(levels))):
            raise ValueError(
                f"heat_budget_closure needs every level of {self.variable!r} from the "
                f"surface down among the prognostic channels, got {sorted(levels)}"
            )
        boundary = list(boundary_var_names)
        if self.flux_variable not in boundary:
            raise ValueError(
                f"heat_budget_closure needs {self.flux_variable!r} among the boundary "
                f"channels {boundary}"
            )
        channels = [levels[k] for k in range(len(levels))]
        theta_std = source.statistics([names[c] for c in channels]).std
        flux_stats = source.statistics([self.flux_variable])
        path = Path(self.geometry)
        if not path.is_absolute():
            if not isinstance(data_root, LocalLocation):
                raise ValueError(
                    "heat_budget_closure.geometry must be an absolute local path when "
                    f"the data root is not local, got {self.geometry!r}"
                )
            path = data_root.path / path
        geometry = load_geometry(path)
        lat = source.resolution[0].numpy()
        if geometry.lat.shape != lat.shape or not np.allclose(
            geometry.lat, lat, atol=1e-6
        ):
            raise ValueError(
                f"The geometry in {path} was built for other latitudes than the "
                "data source's"
            )
        wet = source.masks.prognostic[channels].numpy()
        if wet.shape != geometry.volume.shape:
            raise ValueError(
                f"The geometry in {path} has shape {geometry.volume.shape}; the data "
                f"source's {self.variable} levels have {wet.shape}"
            )
        mismatched = int(((geometry.volume > 0) != wet).sum())
        if mismatched:
            raise ValueError(
                f"The geometry in {path} and the data source disagree on which cells "
                f"are wet in {mismatched} cells: build it from this store"
            )
        step_seconds = self.step_days * 86400.0
        return HeatBudgetClosure(
            theta_channels=channels,
            theta_std=torch.tensor(np.asarray(theta_std, dtype=np.float64)),
            num_prognostic=len(names),
            flux_channel=boundary.index(self.flux_variable),
            flux_mean=float(flux_stats.mean[0]),
            flux_std=float(flux_stats.std[0]),
            num_boundary=len(boundary),
            input_steps=input_steps,
            volume=geometry.volume,
            surface_area=geometry.surface_area,
            step_seconds=step_seconds,
            offset_joules=joules_per_step(self.offset_zj_per_year, step_seconds),
            spread=self.spread,
            level_shares=self.level_shares,
        )


class BaseModelConfig(BaseConfig, abc.ABC):
    heat_budget_closure: HeatBudgetClosureConfig | None = Field(
        default=None,
        description=(
            "Close the global heat budget of every predicted step, inside the "
            "model (HeatBudgetClosureConfig). Omit it for no closure."
        ),
    )
    residual: ResidualSetting = Field(
        default=None,
        description=(
            "Predict each next state as an increment on the input. Omit it, or "
            "set it to false, to predict full states. ``residual: true`` adds "
            "the unscaled network output to the newest input; a mapping sets "
            "the ResidualConfig options."
        ),
    )

    @pydantic.model_validator(mode="before")
    @classmethod
    def reject_pred_residuals(cls, data: Any) -> Any:
        if not isinstance(data, dict) or "pred_residuals" not in data:
            return data
        # Saved run configs spell out the old default; it means no head.
        if data["pred_residuals"] is False:
            return {k: v for k, v in data.items() if k != "pred_residuals"}
        raise ValueError(
            "model.pred_residuals was replaced by model.residual: use "
            "`residual: true` for `pred_residuals: true`"
        )

    def _build_residual(
        self,
        prog_channels: int,
        out_channels: int,
        input_steps: int,
        statistics: ChannelStatistics | None,
    ) -> ResidualHead | None:
        if self.residual is None:
            return None
        return self.residual.build(
            prog_channels=prog_channels,
            out_channels=out_channels,
            input_steps=input_steps,
            statistics=statistics,
        )

    last_kernel_size: int = 3
    pad: str = "circular"

    checkpointing: Checkpointing | None = Field(
        default=None,
        description="""Strategy for storing activations for the model for use in
        the backward pass. If not set, the model will store all activations in memory
        (fast but lots of memory). If set to 'all', the model will recompute each
        top-level layer (CoreBlocks, scaling layers, etc.) in the backward pass.
        If set to 'simple', the model will recompute only cheap layers like scales
        and nonlinearities.""",
    )

    gradient_detach_interval: int = Field(
        default=0,
        description="""Interval for detaching gradients in autoregressive training. `0` means no detaching.""",
    )

    add_3d_coordinates: bool = Field(
        default=False,
        description="Add 3d coordinates representing position on the Earth (cartesian coordinates on a unit sphere) to the input channels.",
    )

    @abc.abstractmethod
    def build(
        self,
        prog_channels: int,
        boundary_channels: int,
        out_channels: int,
        input_steps: int,
        grid_sizes: list[GridSize],
        statistics: ChannelStatistics | None = None,
    ) -> BaseModel:
        pass


class SamudraConfig(BaseModelConfig):
    unet: UNetBackboneConfig = UNetBackboneConfig()
    pos_channels: int = Field(
        default=0,
        description="""Number of channels used for a learned positional embedding""",
    )
    use_bfloat16: bool = Field(
        default=False,
        description="Use bfloat16 for most layers rather than float32.",
    )

    def build(
        self,
        prog_channels: int,
        boundary_channels: int,
        out_channels: int,
        input_steps: int,
        grid_sizes: list[GridSize],
        statistics: ChannelStatistics | None = None,
    ) -> Samudra:
        if len(grid_sizes) != 1:
            raise ValueError(
                "Samudra only supports training at a single scale! Please configure exactly one data source."
            )
        in_channels = prog_channels + boundary_channels
        total_in_channels = (
            in_channels + self.pos_channels + (3 if self.add_3d_coordinates else 0)
        )
        add_3d_coordinates = Concat3dCoordinates() if self.add_3d_coordinates else None
        return Samudra(
            in_channels=total_in_channels,
            out_channels=out_channels,
            residual=self._build_residual(
                prog_channels, out_channels, input_steps, statistics
            ),
            last_kernel_size=self.last_kernel_size,
            pad=self.pad,
            unet=self.unet.build(
                in_channels=total_in_channels,
                pad=self.pad,
                checkpointing=self.checkpointing,
            ),
            pos_channels=self.pos_channels,
            add_3d_coordinates=add_3d_coordinates,
            input_steps=input_steps,
            grid_size=grid_sizes[0],
            gradient_detach_interval=self.gradient_detach_interval,
            use_bfloat16=self.use_bfloat16,
        )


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
    use_bfloat16: bool = Field(
        default=True,
        description="Use bfloat16 for most layers rather than float32. Required for flash attention.",
    )

    def build(
        self,
        prog_channels: int,
        boundary_channels: int,
        out_channels: int,
        input_steps: int,
        grid_sizes: list[GridSize],
        statistics: ChannelStatistics | None = None,
    ) -> SamudraMulti:
        assert len(self.patch_extent) == 2, "patch_extent must be a pair of floats."
        extent = self.patch_extent[0], self.patch_extent[1]

        max_lat_size, max_lon_size = (
            max(g[0] for g in grid_sizes),
            max(g[1] for g in grid_sizes),
        )

        impl = self.perceiver_implementation
        if impl == "flash" and not self.use_bfloat16:
            raise ValueError(
                "Perceiver implementation resolves to flash attention. "
                "Please set `use_bfloat16=True` or `perceiver_implementation='naive'`."
            )

        in_channels = prog_channels + boundary_channels
        total_in_channels = in_channels + (3 if self.add_3d_coordinates else 0)

        encoder = self.encoder.build(
            total_in_channels,
            self.embedding_dim,
            extent,
            max_lat_size,
            max_lon_size,
            impl,
        )
        processor = self.processor.build(
            self.embedding_dim,
            self.pad,
            self.checkpointing,
        )
        decoder = self.decoder.build(
            processor.out_channels,
            out_channels,
            extent,
            impl,
        )

        add_3d_coordinates = Concat3dCoordinates() if self.add_3d_coordinates else None
        return SamudraMulti(
            in_channels=total_in_channels,
            out_channels=out_channels,
            residual=self._build_residual(
                prog_channels, out_channels, input_steps, statistics
            ),
            last_kernel_size=self.last_kernel_size,
            pad=self.pad,
            encoder=encoder,
            processor=processor,
            decoder=decoder,
            add_3d_coordinates=add_3d_coordinates,
            input_steps=input_steps,
            checkpointing=self.checkpointing,
            gradient_detach_interval=self.gradient_detach_interval,
            use_bfloat16=self.use_bfloat16,
        )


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
    use_bfloat16: bool = Field(
        default=True,
        description="Use bfloat16 for most layers rather than float32. Required for flash attention.",
    )

    def build(
        self,
        prog_channels: int,
        boundary_channels: int,
        out_channels: int,
        input_steps: int,
        grid_sizes: list[GridSize],
        statistics: ChannelStatistics | None = None,
    ) -> SamudraMini:
        if self.add_3d_coordinates:
            raise ValueError(
                "SamudraMini always uses learned Cartesian coordinate embeddings. "
                "Please set `add_3d_coordinates=False`."
            )

        impl = self.perceiver_implementation
        if impl == "flash" and not self.use_bfloat16:
            raise ValueError(
                "Perceiver implementation resolves to flash attention. "
                "Please set `use_bfloat16=True` or `perceiver_implementation='naive'`."
            )

        in_channels = prog_channels + boundary_channels
        perceiver_io = self.perceiver.build_io(
            self.embedding_dim,
            self.queries_dim,
            out_channels,
            impl,
        )
        return SamudraMini(
            in_channels=in_channels,
            out_channels=out_channels,
            residual=self._build_residual(
                prog_channels, out_channels, input_steps, statistics
            ),
            last_kernel_size=self.last_kernel_size,
            pad=self.pad,
            input_embedding_dim=self.embedding_dim,
            coordinate_embedding_dim=self.coordinate_embedding_dim,
            queries_dim=self.queries_dim,
            query_chunk_size=self.query_chunk_size,
            perceiver_io=perceiver_io,
            input_steps=input_steps,
            checkpointing=self.checkpointing,
            gradient_detach_interval=self.gradient_detach_interval,
            use_bfloat16=self.use_bfloat16,
        )


AnyModelConfig = SamudraConfig | SamudraMultiConfig | SamudraMiniConfig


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

    def build(self, output_dir: Path, device: torch.device) -> Profiler:
        if self.cuda_snapshot_frequency is not None and device.type != "cuda":
            raise ValueError(
                "cuda_snapshot_frequency is only supported on CUDA devices, got "
                f"{device.type}"
            )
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
            "validation, e.g. [30, 90, 180, 360]. Takes precedence over "
            "model_steps."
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


# See backend.py for how these are turned into concrete devices
TrainBackendConfig = Literal["cpu", "cuda", "nccl", "auto"]


class DynamicLossConfig(pydantic.BaseModel):
    type: Literal["dynamic"] = "dynamic"
    metric: LossMetric = "mse"
    limit: float | None = Field(
        description="The ratio of the largest weight to the smallest weight across all channels which we'll allow. Default of None means no limit.",
        default=None,
        ge=1.0,
    )


class GradientLossConfig(pydantic.BaseModel):
    type: Literal["gradient"] = "gradient"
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


class MultiscaleScaleConfig(pydantic.BaseModel):
    block: Literal["global"] | Annotated[int, Field(ge=1)] = Field(
        description=(
            "Block width in grid cells along each axis, or 'global' for one block "
            "spanning the grid."
        )
    )
    weight: float = Field(default=1.0, gt=0.0)


class MultiscaleLossConfig(pydantic.BaseModel):
    """A cell loss plus, for every channel, block-mean error terms (MultiscaleLoss).

    Each scale adds the mean square of the area-weighted block-mean error,
    scaled so that cell-to-cell noise scores the same at every block size and
    errors shared across a block (a basin-wide bias, heat-content drift) score
    more. With ``dynamic``, DynamicLoss then balances the channels' totals.
    """

    type: Literal["multiscale"] = "multiscale"
    metric: Literal["mse", "legacy_mse"] = Field(
        default="mse",
        description=(
            "The cell term. Squared metrics only: each block term is scaled so that "
            "independent cell errors score the cell MSE at every block size, which "
            "holds only when the cell term is itself a mean square."
        ),
    )
    scales: list[MultiscaleScaleConfig] = Field(min_length=1)
    dynamic: bool = False
    limit: float | None = Field(
        description="With dynamic: as DynamicLossConfig.limit.",
        default=None,
        ge=1.0,
    )

    @model_validator(mode="after")
    def validate_scales(self) -> Self:
        blocks = [scale.block for scale in self.scales]
        if len(set(blocks)) != len(blocks):
            raise ValueError(f"multiscale loss blocks must be unique, got {blocks}")
        if self.limit is not None and not self.dynamic:
            raise ValueError("multiscale loss limit applies only with dynamic: true")
        return self


class BandBiasPenaltyConfig(pydantic.BaseModel):
    """A penalty on the rollout-mean, signed heat-content error per depth band.

    Adds ``weight * steps * sum_b (mean_error_b / scale)^2`` to the training
    loss, where ``mean_error_b`` is band b's heat-content error averaged over
    every step of the training rollout and every sample of the micro-batch,
    before squaring, in units of the whole ocean's mean temperature
    (BandBiasPenalty). Averaging first keeps the persistent bias and cancels
    step-to-step jitter, as NeuralGCM's bias loss does. Scaling by the rollout's
    ``steps`` keeps its proportion to the (step-summed) data loss across a
    curriculum. Composes with any ``loss``. Single-source training only: the
    penalty converts errors to physical units with the primary source's std.
    """

    variable: str = Field(
        default="thetao",
        description="The 3-D prognostic variable whose content is penalized.",
    )
    band_edges_m: list[float] = Field(
        default=[0.0, 700.0, 2000.0],
        description=(
            "Upper edges of the depth bands in meters, from 0, increasing; the "
            "last band extends to the bottom."
        ),
    )
    weight: float = Field(gt=0.0)
    scale: float = Field(
        default=1e-3,
        gt=0.0,
        description="Error scale, in the variable's units (whole-ocean mean).",
    )
    grad_norm_probe_batches: int = Field(
        default=0,
        ge=0,
        description=(
            "Log the gradient norms of the data loss and of the penalty, "
            "separately, on this many first training batches, to choose weight. "
            "Costs two extra backward passes per probed batch; single process only."
        ),
    )

    @model_validator(mode="after")
    def validate_edges(self) -> Self:
        edges = self.band_edges_m
        if not edges or edges[0] != 0 or any(b <= a for a, b in zip(edges, edges[1:])):
            raise ValueError(f"band_edges_m must start at 0 and increase, got {edges}")
        return self

    def build(self, data_layout: DataLayout, std: Sequence[float]) -> BandBiasPenalty:
        """Build the penalty for ``data_layout``'s channels.

        ``std`` is the normalization std of every prognostic channel, in the
        layout's order.
        """
        names = list(data_layout.prognostic_var_names)
        if len(std) != len(names):
            raise ValueError(f"Expected {len(names)} stds, got {len(std)}")
        levels: dict[int, int] = {}
        for index, name in enumerate(names):
            var, sep, suffix = name.rpartition("_")
            if sep and suffix.isdigit() and var == self.variable:
                levels[int(suffix)] = index
        if not levels:
            raise ValueError(
                f"band_bias_penalty.variable {self.variable!r} has no depth levels "
                f"among the prognostic channels {names}"
            )
        if sorted(levels) != list(range(len(levels))):
            raise ValueError(
                f"band_bias_penalty needs every level of {self.variable!r} from the "
                f"surface down, got levels {sorted(levels)}"
            )
        channels = [levels[k] for k in range(len(levels))]
        return BandBiasPenalty(
            channels=channels,
            std=torch.tensor([float(std[c]) for c in channels], dtype=torch.float64),
            dz=torch.tensor(
                data_layout.depth_thickness[: len(levels)], dtype=torch.float64
            ),
            band_edges_m=self.band_edges_m,
            num_prognostic=len(names),
            weight=self.weight,
            scale=self.scale,
        )


Loss = LossMetric | DynamicLossConfig | GradientLossConfig | MultiscaleLossConfig


def build_loss_fn(
    loss_cfg: Loss,
    device: torch.device,
    num_channels: int,
    pad_mode: str,
) -> LossFnWithContext:
    match loss_cfg:
        case str():
            return loss_fn_from_metric(loss_cfg)
        case DynamicLossConfig(metric=metric, limit=limit):
            loss_fn = loss_fn_from_metric(metric)
            return DynamicLoss(
                loss_fn=loss_fn,
                limit=limit,
                device=device,
                num_channels=num_channels,
            )
        case MultiscaleLossConfig():
            multiscale = MultiscaleLoss(
                loss_cfg.metric,
                scales={scale.block: scale.weight for scale in loss_cfg.scales},
            )
            if not loss_cfg.dynamic:
                return multiscale
            return DynamicLoss(
                loss_fn=multiscale,
                limit=loss_cfg.limit,
                device=device,
                num_channels=num_channels,
            )
        case GradientLossConfig(metric=metric, alpha=alpha):
            loss_fn = loss_fn_from_metric(metric)
            return GradientLoss(
                loss_fn=loss_fn,
                gradient_weight=alpha,
                pad_mode=pad_mode,
            )
        case _:
            assert_never(loss_cfg)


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
    validation_score: Literal["validation_loss", "one_step_rmse", "rollout_rmse"] = (
        Field(
            default="validation_loss",
            description=(
                "Score for checkpoint selection and search. one_step_rmse uses normalized, "
                "area-weighted RMSE averaged over channels and validation samples. "
                "rollout_rmse uses normalized, "
                "area-weighted RMSE averaged over channels and time at the longest "
                "configured rollout horizon. Only rollout epochs can update it."
            ),
        )
    )

    epochs: int = 120
    preemptible: bool = True
    batch_size: int = 2
    learning_rate: float = 2e-4
    gradient_accumulation_steps: int = 1
    scheduler: SchedulerConfig | None = None
    loss: Loss = "mse"
    band_bias_penalty: BandBiasPenaltyConfig | None = Field(
        default=None,
        description=(
            "Optional penalty on the rollout-mean signed heat-content error per "
            "depth band (BandBiasPenaltyConfig), added to loss."
        ),
    )
    finetune: bool = False
    resume_ckpt_path: str | None = None
    debug: bool = False
    test_using_ema: bool = True
    ema_decay: float = 0.999
    faster_decay_at_start: bool = True
    delayed_loss_estimate: bool = False
    backend: TrainBackendConfig = "auto"

    # Profiling parameters
    profiler: ProfilerConfig = ProfilerConfig()

    # Data parameters at root level
    data_stride: list[int] = [1]
    steps: list[int] = [4]
    step_transition: list[int] = []
    rollout_label: RolloutLabel = Field(
        default="data",
        description=(
            "What rollout steps after the first are graded against. 'data': the "
            "data's next state, which asks the model to erase its accumulated "
            "error in one step. 'error_persistence': the data's next state shifted "
            "by the model's current error, so the model is graded on the step it "
            "takes from its own state against the step the data took. Needs "
            "rollouts of more than one step. 'blend': the data's next state shifted "
            "by (1 - λ) times the model's current error, with λ ramping linearly "
            "across the rollout's later steps as set by rollout_lambda."
        ),
    )
    rollout_lambda: tuple[float, float] | None = Field(
        default=None,
        description=(
            "For rollout_label 'blend' only: λ at the second rollout step and at "
            "the last, each in [0, 1], ramped linearly between. λ = 1 grades a step "
            "like 'data' (snap back) and λ = 0 like 'error_persistence'. Every "
            "entry of steps must be at least 3."
        ),
    )
    post_train_eval: "PostTrainEvalConfig | None" = None

    # Config components
    experiment: ExperimentConfig
    data: DataConfig
    model: AnyModelConfig

    @pydantic.model_validator(mode="after")
    def _blend_needs_a_lambda_ramp(self) -> Self:
        if (self.rollout_label == "blend") != (self.rollout_lambda is not None):
            raise ValueError(
                "rollout_lambda is required for, and only for, rollout_label 'blend'; "
                f"got rollout_label {self.rollout_label!r} and rollout_lambda "
                f"{self.rollout_lambda}"
            )
        if self.rollout_lambda is not None:
            if not all(0.0 <= v <= 1.0 for v in self.rollout_lambda):
                raise ValueError(
                    f"rollout_lambda values must lie in [0, 1], got {self.rollout_lambda}"
                )
            if min(self.steps, default=0) < 3:
                raise ValueError(
                    "rollout_label 'blend' ramps λ over the steps after the first, "
                    f"so every entry of steps must be at least 3, but steps is {self.steps}"
                )
        return self

    @pydantic.model_validator(mode="after")
    def _error_persistence_needs_rollouts(self) -> Self:
        if self.rollout_label == "error_persistence" and max(self.steps, default=0) < 2:
            raise ValueError(
                "rollout_label 'error_persistence' changes only rollout steps after "
                f"the first, but steps is {self.steps}"
            )
        return self

    @pydantic.model_validator(mode="after")
    def validate_checkpoint_metric(self) -> Self:
        dynamic_loss = isinstance(self.loss, DynamicLossConfig) or (
            isinstance(self.loss, MultiscaleLossConfig) and self.loss.dynamic
        )
        if self.validation_score == "validation_loss" and dynamic_loss:
            raise ValueError(
                "validation_loss scoring cannot use a dynamically weighted loss"
            )
        if (residual := self.model.residual) is not None:
            residual.configure_data(self.data, self.data_stride)
        if self.model.heat_budget_closure is not None and any(
            stride != 1 for stride in self.data_stride
        ):
            raise ValueError(
                "heat_budget_closure needs data_stride == [1]: its budget is one "
                f"step of step_days, got data_stride={list(self.data_stride)}"
            )
        if self.validation_score == "rollout_rmse":
            if self.rollout_validation is None:
                raise ValueError(
                    "rollout_rmse checkpoint selection requires rollout_validation"
                )
            if len(self.data.sources) != 1:
                raise ValueError(
                    "rollout_rmse checkpoint selection requires a single data source"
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
    model: AnyModelConfig
    observations: ObsMetricsConfig | None = Field(
        default=None,
        description=(
            "Observation-based metrics computed after the rollout finishes. "
            "Present means enabled; omit to skip the phase."
        ),
    )

    @pydantic.model_validator(mode="after")
    def _residual_head_fits_the_data(self) -> Self:
        if self.model.residual is not None:
            self.model.residual.configure_data(self.data, data_stride=(1,))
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
