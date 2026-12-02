# SPDX-FileCopyrightText: 2026 Samudra Authors
#
# SPDX-License-Identifier: Apache-2.0

import dataclasses
import logging
from collections import defaultdict
from collections.abc import Mapping, Sequence
from functools import cached_property
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Literal, Protocol, Self, final, runtime_checkable

import numpy as np
import torch
import xarray as xr
from einops import rearrange
from jaxtyping import Bool, Int

if TYPE_CHECKING:
    from samudra.config import TimeConfig
    from samudra.utils.location import ResolvedLocation

from samudra.constants import (
    BatchTimeSeriesOutput,
    BoundaryVarNames,
    CanonicalPlanes,
    DataLayout,
    DictSingleChannelVar,
    Grid,
    GridMask,
    GridSize,
    Input,
    Lat,
    LoaderVersion,
    Lon,
    Prognostic,
    PrognosticMask,
    PrognosticVarNames,
    SingleTimeSeriesOutput,
    TimeIndices,
    construct_metadata,
)
from samudra.derived_variables import add_derived_variables

logger = logging.getLogger(__name__)

_CANONICAL_MASK_PREFIX = "mask_"
_STACKED_WET_MASK_VAR = "wetmask"


@dataclasses.dataclass(frozen=True)
class Masks:
    """Read-only mask metadata used to expose the ocean and mask land.

    Tensor contents are shared between canonical views for efficiency and must
    be treated as immutable by callers.
    """

    prognostic: PrognosticMask
    boundary: GridMask

    def __post_init__(self):
        object.__setattr__(self, "prognostic", self.prognostic.bool())
        object.__setattr__(self, "boundary", self.boundary.bool())

    def prognostic_for_steps(
        self, steps: int
    ) -> Bool[GridMask, " prognostic_vars*steps"]:
        if steps < 1:
            raise ValueError(f"steps must be positive, got {steps}")
        return torch.concat([self.prognostic] * steps, dim=0)


@dataclasses.dataclass(frozen=True)
class CanonicalReadRequest:
    """A storage-independent request for canonical ocean-data planes.

    ``time_indices`` are positions in the reader's current time slice. Their shape
    defines the leading dimensions of the returned planes. Keeping this core
    request to NumPy makes it usable by Python and native readers without importing
    xarray concepts into the boundary. Channel names must be unique; time indices
    may repeat.
    """

    time_indices: TimeIndices
    channels: tuple[str, ...]

    def __post_init__(self) -> None:
        channels = tuple(self.channels)
        if len(channels) != len(set(channels)):
            raise ValueError("Canonical channel names must be unique")
        indices = np.asarray(self.time_indices)
        if not np.issubdtype(indices.dtype, np.integer):
            raise TypeError("Canonical time indices must be integers")
        immutable_indices = indices.astype(np.int64, copy=True)
        immutable_indices.setflags(write=False)
        object.__setattr__(self, "time_indices", immutable_indices)
        object.__setattr__(self, "channels", channels)


@dataclasses.dataclass(frozen=True)
class ChannelStatistics:
    """Normalization statistics aligned one-for-one with canonical channels.

    ``increment_rms`` is each channel's RMS one-step change over wet cells, in
    physical units. Only sources that read an increment RMS store have it,
    and only when the store covers every requested channel; otherwise
    ``increment_rms_missing`` names the channels the store lacks.
    """

    mean: np.ndarray
    std: np.ndarray
    increment_rms: np.ndarray | None = None
    increment_rms_missing: tuple[str, ...] = ()

    def normalized_increment_rms(self) -> np.ndarray:
        """Typical one-step change per channel in normalized units, ``tau / sigma``.

        ``tau`` is the increment RMS and ``sigma`` the normalization std. The
        scaled residual head takes its scale from here.
        """
        if self.increment_rms is None:
            missing = (
                f"; its store lacks {', '.join(self.increment_rms_missing)}"
                if self.increment_rms_missing
                else ""
            )
            raise ValueError(
                "No increment RMS for these channels: the source needs a "
                f"data_increment_rms_location whose store covers every channel{missing}"
            )
        scale = self.increment_rms.astype(np.float64) / self.std.astype(np.float64)
        if not np.isfinite(scale).all() or (scale <= 0).any():
            raise ValueError(
                "Increment RMS must be positive and finite in normalized units; "
                f"got {scale.tolist()}"
            )
        return scale


REQUIRED_STATISTICS = ("means", "stds")


def _open_statistic(
    name: str, location: "ResolvedLocation", chunks: dict[str, int] | None
) -> xr.Dataset:
    try:
        return location.open(chunks)
    except FileNotFoundError as error:
        raise FileNotFoundError(
            f"The {name} store {location} doesn't exist. Write it with `python -m "
            "ocean_preprocessing.make_norm_datasets <data store> --statistics "
            f"{name}` over the training interval (--start, --end), or set the "
            f"source's data_{name}_location"
        ) from error


@dataclasses.dataclass(frozen=True)
class SourceTree:
    """A source's data and its statistics, opened together as one DataTree.

    The root node holds the data. Each child node holds one statistic of that
    data (``means`` and ``stds``, which every source has, and any optional
    ones), with one variable per field like the data's. The stores stay
    separate on disk; the tree only groups them, and xarray checks that every
    node agrees with the data on shared dimensions and coordinates.

    A source config opens and canonicalizes its tree; the canonical reader is
    then built from the tree's data and statistics as before.
    """

    tree: xr.DataTree

    def __post_init__(self) -> None:
        missing = set(REQUIRED_STATISTICS).difference(self.tree.children)
        if missing:
            raise ValueError(f"Source tree is missing statistics: {sorted(missing)}")

    @classmethod
    def from_datasets(cls, data: xr.Dataset, **statistics: xr.Dataset) -> Self:
        """Group in-memory datasets; each keyword names one statistic."""
        return cls(
            xr.DataTree.from_dict(
                {"/": data, **{f"/{name}": ds for name, ds in statistics.items()}}
            )
        )

    @classmethod
    def open(
        cls,
        data: "ResolvedLocation",
        statistics: Mapping[str, "ResolvedLocation"],
        chunks: dict[str, int] | None,
    ) -> Self:
        """Open the data store and one store per statistic."""
        return cls.from_datasets(
            data.open(chunks),
            **{
                name: _open_statistic(name, location, chunks)
                for name, location in statistics.items()
            },
        )

    @property
    def data(self) -> xr.Dataset:
        return self.tree.to_dataset(inherit=False)

    @property
    def statistic_names(self) -> tuple[str, ...]:
        return tuple(self.tree.children)

    def statistic(self, name: str) -> xr.Dataset:
        if name not in self.tree.children:
            raise KeyError(
                f"No {name!r} statistics; this source has {list(self.tree.children)}"
            )
        # A child shares the root's index coordinates (e.g. ``lev``) rather
        # than storing its own copy, so inherit them, but keep only those on
        # this statistic's own dimensions: means carry no time or lat/lon.
        dataset = self.tree.children[name].to_dataset(inherit=True)
        own_dims = {dim for var in dataset.data_vars.values() for dim in var.dims}
        foreign = [
            coord
            for coord, value in dataset.coords.items()
            if not set(value.dims) <= own_dims
        ]
        return dataset.drop_vars(foreign)

    @property
    def means(self) -> xr.Dataset:
        return self.statistic("means")

    @property
    def stds(self) -> xr.Dataset:
        return self.statistic("stds")

    def statistics(self) -> dict[str, xr.Dataset]:
        return {name: self.statistic(name) for name in self.statistic_names}


class CanonicalReader(Protocol):
    """Canonical channel, coordinate, statistics and read semantics.

    Read and statistics requests require unique channel names in the desired order.
    """

    @property
    def channels(self) -> tuple[str, ...]: ...

    @property
    def time(self) -> xr.DataArray: ...

    @property
    def resolution(self) -> tuple[Lat, Lon]: ...

    def statistics(self, channels: tuple[str, ...]) -> ChannelStatistics: ...

    @property
    def attrs(self) -> Mapping[str, Any]: ...

    def slice_time(self, time: "TimeConfig") -> Self: ...

    def read(self, request: CanonicalReadRequest) -> CanonicalPlanes: ...

    def coordinates(self) -> Mapping[str, xr.DataArray]: ...

    def metadata(self, data_layout: DataLayout) -> dict: ...


@runtime_checkable
class BulkCanonicalReader(CanonicalReader, Protocol):
    """Optional bulk I/O capability used by the native batch pipeline.

    Reads use positions in this reader's time axis and canonical channel names,
    filling caller-owned (time, channel, lat, lon) float32 arrays. Storage identity
    remains stable across slices. No writes may outlive a call, including failure.
    """

    @property
    def storage_id(self) -> int: ...

    @property
    def spatial_shape(self) -> tuple[int, int]: ...

    def read_into(
        self,
        time_indices: Int[np.ndarray, " time"],
        channels: tuple[str, ...],
        output: CanonicalPlanes,
    ) -> None: ...


@dataclasses.dataclass(frozen=True)
class XarrayCanonicalReader:
    """Canonical reads over flat channels or compact depth arrays."""

    data: xr.Dataset
    means: xr.Dataset
    stds: xr.Dataset
    channels: tuple[str, ...]
    increment_rms: xr.Dataset | None = None

    @classmethod
    def from_datasets(
        cls,
        data: xr.Dataset,
        means: xr.Dataset,
        stds: xr.Dataset,
        channels: tuple[str, ...],
        increment_rms: xr.Dataset | None = None,
    ) -> Self:
        """Validate prepared arrays and align statistics to canonical channels."""
        for dataset in (data, means, stds):
            level_channels = [
                name
                for name in channels
                if name in dataset and "lev" in dataset[name].dims
            ]
            if level_channels:
                raise ValueError(
                    "Canonical channels cannot expose a 'lev' dimension: "
                    f"{level_channels}"
                )
        missing_data = set(channels).difference(_channel_variables(data))
        missing_means = set(channels).difference(means.data_vars)
        missing_stds = set(channels).difference(stds.data_vars)
        if missing_data or missing_means or missing_stds:
            raise ValueError(
                "Canonical channels are missing: "
                f"data={sorted(missing_data)}, means={sorted(missing_means)}, "
                f"stds={sorted(missing_stds)}"
            )
        if increment_rms is not None:
            # A store may cover only some channels (e.g. not derived forcings
            # such as hfds_anomalies); statistics() serves it where it is whole.
            increment_rms = increment_rms[
                [name for name in channels if name in increment_rms.data_vars]
            ]
        return cls(
            data, means[list(channels)], stds[list(channels)], channels, increment_rms
        )

    @classmethod
    def from_source_tree(cls, source: SourceTree, channels: tuple[str, ...]) -> Self:
        """Read a canonical source tree's data and statistics."""
        increment_rms = (
            source.statistic("increment_rms")
            if "increment_rms" in source.statistic_names
            else None
        )
        return cls.from_datasets(
            source.data, source.means, source.stds, channels, increment_rms
        )

    @cached_property
    def channel_variables(self) -> dict[str, tuple[str, int | None]]:
        variables = _channel_variables(self.data)
        return {channel: variables[channel] for channel in self.channels}

    @property
    def time(self) -> xr.DataArray:
        return self.data.time.copy(deep=True)

    @property
    def resolution(self) -> tuple[Lat, Lon]:
        return (
            torch.from_numpy(self.data.lat.values).clone(),
            torch.from_numpy(self.data.lon.values).clone(),
        )

    def statistics(self, channels: tuple[str, ...]) -> ChannelStatistics:
        if len(channels) != len(set(channels)):
            raise ValueError("Canonical channel names must be unique")
        self._validate_channels(channels)
        increment_rms = None
        missing: tuple[str, ...] = ()
        if self.increment_rms is not None:
            missing = tuple(
                c for c in channels if c not in self.increment_rms.data_vars
            )
            if not missing:
                increment_rms = _flatten(self.increment_rms[list(channels)])
        return ChannelStatistics(
            _flatten(self.means[list(channels)]),
            _flatten(self.stds[list(channels)]),
            increment_rms,
            missing,
        )

    @property
    def attrs(self) -> Mapping[str, Any]:
        return MappingProxyType(dict(self.data.attrs))

    def _validate_channels(self, channels: tuple[str, ...]) -> None:
        missing = set(channels).difference(self.channels)
        if missing:
            raise KeyError(f"Canonical channels not found: {sorted(missing)}")

    def slice_time(self, time: "TimeConfig") -> Self:
        return dataclasses.replace(self, data=self.data.sel(time=time.time_slice))

    def read(self, request: CanonicalReadRequest) -> CanonicalPlanes:
        self._validate_channels(request.channels)
        index_dims = [f"index_{i}" for i in range(request.time_indices.ndim)]
        index = xr.DataArray(request.time_indices, dims=index_dims)
        groups: dict[str, list[tuple[int, int]]] = defaultdict(list)
        flat_channels = []
        flat_positions = []
        for position, channel in enumerate(request.channels):
            name, level = self.channel_variables[channel]
            if level is None:
                flat_channels.append(name)
                flat_positions.append(position)
            else:
                groups[name].append((position, level))

        def read_flat() -> np.ndarray:
            return (
                self.data[flat_channels]
                .isel(time=index)
                .to_array(dim="channel")
                .transpose(*index_dims, "channel", "lat", "lon")
                .to_numpy()
                .astype(np.float32, copy=False)
            )

        # Preserve combined graph execution for callers that explicitly opened
        # Dask-backed flat fields, including derived forcing variables.
        if not groups and flat_channels:
            return read_flat()

        output = np.empty(
            (
                *request.time_indices.shape,
                len(request.channels),
                self.data.sizes["lat"],
                self.data.sizes["lon"],
            ),
            dtype=np.float32,
        )
        if flat_channels:
            output[..., flat_positions, :, :] = read_flat()
        for name, selections in groups.items():
            levels = [level for _, level in selections]
            # One orthogonal selection per compact array lets the backend read
            # each touched physical chunk once, including multi-time chunks.
            # Do not introduce Dask or materialize unrequested times/levels.
            values = (
                self.data[name]
                .isel(time=index, lev=levels)
                .transpose(*index_dims, "lev", "lat", "lon")
                .to_numpy()
            )
            for level_index, (position, _) in enumerate(selections):
                output[..., position, :, :] = values[..., level_index, :, :]
        return output

    def coordinates(self) -> Mapping[str, xr.DataArray]:
        return MappingProxyType(
            {
                str(name): coordinate.copy(deep=True)
                for name, coordinate in self.data.coords.items()
                if "lev" not in coordinate.dims
            }
        )

    def metadata(self, data_layout: DataLayout) -> dict:
        return construct_metadata(expand_compact_levels(self.data), data_layout)


@final
@dataclasses.dataclass(frozen=True)
class CanonicalSource:
    """A structurally immutable, read-capable view of canonical ocean data.

    Physical xarray layout is private to the reader. In particular, callers see
    the same ordered channels for flat and compact OM4 stores. Channel selection
    and time slicing return new views and never mutate the source. Tensor-valued
    masks are shared, read-only metadata; mutating their contents is unsupported.
    """

    name: str
    _reader: CanonicalReader
    masks: Masks
    data_layout: DataLayout

    @property
    def reader(self) -> CanonicalReader:
        """Return the configured canonical reader."""
        return self._reader

    @property
    def bulk_reader(self) -> BulkCanonicalReader:
        """Return the explicit bulk I/O capability required by native batching."""
        if not isinstance(self._reader, BulkCanonicalReader):
            raise TypeError(f"Source {self.name!r} does not support bulk plane reads")
        return self._reader

    @classmethod
    def from_canonical_datasets(
        cls,
        name: str,
        data: xr.Dataset,
        means: xr.Dataset,
        stds: xr.Dataset,
        masks: Masks,
        data_layout: DataLayout,
    ) -> Self:
        """Construct from datasets that are already in canonical channel form.

        Raw OM4 callers should use :meth:`from_datasets`. This factory remains
        useful for focused in-memory tests and named preprocessing stages.
        """
        channels = tuple(str(name) for name in means.data_vars)
        if any("lev" in dataset.dims for dataset in (data, means, stds)):
            raise ValueError("Canonical datasets cannot expose a 'lev' dimension")
        if set(channels) - set(map(str, data.data_vars)) or set(channels) - set(
            map(str, stds.data_vars)
        ):
            raise ValueError("Canonical data, means, and stds have different channels")
        return cls(
            name=name,
            _reader=XarrayCanonicalReader(
                data,
                means[list(channels)],
                stds[list(channels)],
                channels,
            ),
            masks=masks,
            data_layout=data_layout,
        )

    @property
    def channels(self) -> tuple[str, ...]:
        return self._reader.channels

    @property
    def time(self) -> xr.DataArray:
        return self._reader.time

    def statistics(self, channels: Sequence[str]) -> ChannelStatistics:
        return self._reader.statistics(tuple(channels))

    @property
    def attrs(self) -> MappingProxyType[str, Any]:
        return MappingProxyType(dict(self._reader.attrs))

    @property
    def resolution(self) -> tuple[Lat, Lon]:
        # Readers return defensive coordinate tensors. Do not cache and expose a
        # mutable tensor that could silently alter future callers' grid context.
        return self._reader.resolution

    @cached_property
    def grid_size(self) -> GridSize:
        res = self.resolution
        return res[0].shape[0], res[1].shape[0]

    @cached_property
    def spherical_area_weights(self) -> Grid:
        lat, lon = self.resolution
        weights = torch.cos(torch.deg2rad(lat)).repeat(lon.shape[0], 1).t()
        return weights / weights.sum()

    @cached_property
    def metadata(self) -> dict:
        return self._reader.metadata(self.data_layout)

    def slice_time(self, time: "TimeConfig") -> Self:
        """Slice the data source to only include the specified time slice."""
        data_time_min = self.time.values.min()
        data_time_max = self.time.values.max()
        time_start = time.time_slice.start
        time_end = time.time_slice.stop
        if time_start > data_time_max or time_end < data_time_min:
            raise ValueError(
                f"Time slice {time} is entirely outside the range of the data "
                f"{str(data_time_min)[:10]} to {str(data_time_max)[:10]}"
            )

        if time_start < data_time_min or time_end > data_time_max:
            logger.warning(
                f"Time slice {time} is partially outside the range of the data "
                f"{str(data_time_min)[:10]} to {str(data_time_max)[:10]}"
            )

        return dataclasses.replace(
            self,
            name=f"{time=}[{self.name}]",
            _reader=self._reader.slice_time(time),
        )

    def read(
        self, time_indices: TimeIndices, channels: Sequence[str]
    ) -> CanonicalPlanes:
        """Read canonical channels at integer time indices."""
        return self._reader.read(CanonicalReadRequest(time_indices, tuple(channels)))

    def coordinates(self) -> dict[str, xr.DataArray]:
        return dict(self._reader.coordinates())

    def to_xarray_dataset(self) -> xr.Dataset:
        """Expose canonical per-level views for xarray consumers without loading data."""
        if not isinstance(self._reader, XarrayCanonicalReader):
            raise TypeError("This canonical dataset is not backed by xarray")
        return expand_compact_levels(self._reader.data)

    def _xarray_datasets_for_testing(
        self,
    ) -> tuple[xr.Dataset, xr.Dataset, xr.Dataset]:
        """Expose xarray fixtures without making them part of the public contract."""
        if not isinstance(self._reader, XarrayCanonicalReader):
            raise TypeError("This canonical dataset is not backed by xarray")
        return self.to_xarray_dataset(), self._reader.means, self._reader.stds

    @classmethod
    def from_datasets(
        cls,
        data: xr.Dataset,
        means: xr.Dataset,
        stds: xr.Dataset,
        *,
        data_layout: DataLayout,
        prognostic_var_names: PrognosticVarNames,
        boundary_var_names: BoundaryVarNames,
        name: str = "CanonicalSource",
    ) -> Self:
        """Construct a Python source from prepared flat or compact arrays."""
        channels = tuple(dict.fromkeys((*prognostic_var_names, *boundary_var_names)))
        reader = XarrayCanonicalReader.from_datasets(data, means, stds, channels)
        masks = extract_wet_mask(data, prognostic_var_names, boundary_var_names)
        return cls(name=name, _reader=reader, masks=masks, data_layout=data_layout)


@dataclasses.dataclass
class SourceSplits:
    train: CanonicalSource
    val: CanonicalSource
    inference: CanonicalSource | None


@dataclasses.dataclass
class DataBundle:
    train_sources: list[CanonicalSource]
    val_sources: list[CanonicalSource]
    inference_source: CanonicalSource | None
    loader_version: LoaderVersion
    data_layout: DataLayout


def _flatten(ds: xr.Dataset) -> np.ndarray:
    """Flatten scalar statistics already aligned to canonical channel order."""
    if "lev" in ds.dims:
        raise ValueError("Canonical statistics cannot expose a 'lev' dimension")
    return ds.to_array().to_numpy().reshape(-1)


def _level_index_from_var_name(var_name: str) -> int:
    suffix = var_name.rsplit("_", maxsplit=1)[-1]
    return int(suffix) if suffix.isdigit() else 0


def _mask_var_for_data_var(var_name: str) -> str:
    return f"{_CANONICAL_MASK_PREFIX}{_level_index_from_var_name(var_name)}"


def _mask_array_for_data_var(
    data: xr.Dataset,
    var_name: str,
) -> np.ndarray:
    mask = data[_mask_var_for_data_var(var_name)]
    if "time" in mask.dims:
        mask = mask.isel(time=0)
    return mask.to_numpy()


def extract_wet_mask(
    data: xr.Dataset,
    prognostic_var_names: PrognosticVarNames,
    boundary_var_names: BoundaryVarNames,
) -> Masks:
    """A mask for where the oceans are. Water is wet."""
    data_ = flatten_masks(data)
    wet_inp_np = np.stack(
        [_mask_array_for_data_var(data_, var_name) for var_name in prognostic_var_names]
    )
    boundary_mask_vars = [
        _mask_var_for_data_var(var_name) for var_name in boundary_var_names
    ]
    boundary_masks = [
        _mask_array_for_data_var(data_, var_name) for var_name in boundary_var_names
    ]
    wet_surface_mask_np = (
        np.stack(boundary_masks)
        if len(set(boundary_mask_vars)) > 1
        else boundary_masks[0]
    )

    wet_inp = torch.from_numpy(wet_inp_np)
    wet_surface = torch.from_numpy(wet_surface_mask_np)
    return Masks(wet_inp.bool(), wet_surface.bool())


def flatten_masks(
    data: xr.Dataset,
) -> xr.Dataset:
    """Adds level-wise mask variables from the stacked wet mask."""
    data_ = data.copy()
    if f"{_CANONICAL_MASK_PREFIX}0" not in data_.variables:
        assert _STACKED_WET_MASK_VAR in data_.variables, (
            "Wet mask cannot be constructed without "
            "either the wetmask variable or the level-wise masks"
        )

        wet_mask = data_[_STACKED_WET_MASK_VAR]
        for i in range(wet_mask.sizes["lev"]):
            data_[f"{_CANONICAL_MASK_PREFIX}{i}"] = wet_mask.isel(lev=i)

        data_ = data_.drop_vars(_STACKED_WET_MASK_VAR)

    return data_


def unflatten_masks(
    data: xr.Dataset,
    num_levels: int,
) -> xr.Dataset:
    """Adds a stacked wet mask `xarray.DataArray` from level-wise mask variables."""
    data_ = data.copy()
    mask_vars = [f"{_CANONICAL_MASK_PREFIX}{i}" for i in range(num_levels)]
    if _STACKED_WET_MASK_VAR not in data_.variables:
        assert mask_vars[0] in data_.variables, "Wet mask must have masks as data vars!"

        wetmask = data_[mask_vars].to_array(dim="lev", name=_STACKED_WET_MASK_VAR)

        lev = data_.coords.get("lev", np.arange(len(mask_vars)))
        data_[_STACKED_WET_MASK_VAR] = wetmask.assign_coords(lev=lev)
        data_ = data_.drop_vars(mask_vars)

    return data_


def spherical_area_weights(data: xr.Dataset) -> Grid:
    num_lon = data.lon.size
    lats = torch.from_numpy(data.lat.to_numpy())
    weights = torch.cos(torch.deg2rad(lats)).repeat(num_lon, 1).t()
    weights /= weights.sum()
    return weights


def spherical_area(data: xr.Dataset) -> Grid:
    """
    Compute real grid cell areas on a spherical Earth.

    Uses the spherical geometry formula:
    A = R² × Δλ × (sin(φ₂) - sin(φ₁))

    where:
    - R is Earth's radius (6371 km)
    - Δλ is the longitude spacing in radians
    - φ₁, φ₂ are the latitude bounds of the cell in radians

    Args:
        data: Dataset containing lat/lon coordinates

    Returns:
        Grid cell areas in m²
    """
    R = 6371000  # Earth radius in meters

    lats = data.lat.to_numpy()
    lons = data.lon.to_numpy()

    # Compute grid spacing (assuming uniform spacing)
    dlat = np.abs(np.diff(lats).mean())
    dlon = np.abs(np.diff(lons).mean())

    # Convert to radians
    dlat_rad = np.deg2rad(dlat)
    dlon_rad = np.deg2rad(dlon)
    lats_rad = np.deg2rad(lats)

    # Compute cell areas: A = R² × dlon × (sin(lat + dlat/2) - sin(lat - dlat/2))
    areas = np.zeros((len(lats), len(lons)))
    for i, lat_rad in enumerate(lats_rad):
        lat_north = lat_rad + dlat_rad / 2
        lat_south = lat_rad - dlat_rad / 2
        area = R**2 * dlon_rad * (np.sin(lat_north) - np.sin(lat_south))
        areas[i, :] = area

    return torch.from_numpy(areas)


def get_inference_steps(
    data_source: CanonicalSource,
    input_steps: int,
    output_steps: int,
):
    """
    Get the number of inference/rollout steps for the given time configuration.

    Args:
        data_source: The data source sliced to the inference time range
        input_steps: Raw timesteps consumed by each model call.
        output_steps: Future raw timesteps emitted by each model call.

    Returns:
        num_steps: Total number of rolled-out inferences which fit into the time range
    """
    available_targets = max(data_source.time.size - input_steps, 0)
    available_targets -= available_targets % output_steps
    # Aggregators record the initial input history followed by forecast targets.
    return input_steps + available_targets


def convert_tensor_out_to_dict(
    tensor_out: torch.Tensor,
    *,
    data_layout: DataLayout,
) -> DictSingleChannelVar:
    assert tensor_out.ndim == 5
    assert tensor_out.shape[2] == len(data_layout.prognostic_var_names)
    out_dict = {}
    for i, var in enumerate(data_layout.prognostic_var_names):
        out_dict[var] = tensor_out[:, :, i]
    out_dict.update(add_derived_variables(tensor_out, data_layout=data_layout))
    return out_dict


def get_aggregator_dicts(
    data: Prognostic | Input,
    preprocessor: "BatchPreprocessor",
    data_layout: DataLayout,
    wet: torch.Tensor,
    long_rollout: bool,
    input_type: Literal["prognostic", "input"] = "prognostic",
    num_prognostic_channels: int = 0,
    steps: int = 2,
) -> tuple[DictSingleChannelVar, DictSingleChannelVar]:
    # Remove boundary data if input
    if input_type == "input":
        data = data[:, :num_prognostic_channels]

    # Separate history from channels
    data_reshaped: SingleTimeSeriesOutput | BatchTimeSeriesOutput
    if long_rollout:
        # All batches are part of the same rollout during inference
        data_reshaped = rearrange(
            data, "n (hi c) h w -> (n hi) c h w", hi=steps
        ).unsqueeze(0)  # add artificial batch dim
    elif data.ndim != 5:
        # Batches are independent rollouts during validation
        data_reshaped = rearrange(data, "n (hi c) h w -> n hi c h w", hi=steps)
    else:
        # This case comes up in tests; typically, data is not in the desired shape automatically.
        data_reshaped = data

    # Get normalized dict
    data_normalized = data_reshaped.clone()
    data_normalized = torch.where(wet == 0, float("nan"), data_normalized)
    data_dict = convert_tensor_out_to_dict(data_normalized, data_layout=data_layout)
    # Unnormalize
    data_unnorm = preprocessor.unnormalize_tensor_prognostic(
        data_reshaped, fill_value=float("nan")
    )
    # Get unnormalized dict
    data_unnorm_dict = convert_tensor_out_to_dict(data_unnorm, data_layout=data_layout)
    return data_dict, data_unnorm_dict


def get_anomalies_vars(var_names: BoundaryVarNames) -> tuple[str, ...]:
    """Get the variables that need to be computed for anomalies."""
    return tuple([var for var in var_names if var.endswith("_anomalies")])


def compute_anomalies(
    data: xr.Dataset,
    means: xr.Dataset,
    stds: xr.Dataset,
    anomalies_vars: tuple[str, ...],
) -> tuple[xr.Dataset, xr.Dataset, xr.Dataset]:
    """Compute anomalies for the given variables."""
    for var in anomalies_vars:
        base_var = var.replace("_anomalies", "")
        if var not in data.variables and base_var in data.variables:
            logger.info(f"Computing anomalies for {base_var}")
            climatology = (
                data[base_var].groupby("time.dayofyear").mean("time").compute()
            )
            # Remove the seasonal cycle (climatology) from the detrended data
            day_of_year = data[base_var]["time"].dt.dayofyear
            data[var] = (
                data[base_var] - climatology.sel(dayofyear=day_of_year)
            ).compute()
            data = data.drop_vars(["dayofyear"])
            means[var] = data[var].mean().compute()
            stds[var] = data[var].std().compute()
    return data, means, stds


def with_level_index_vars(
    data: xr.Dataset,
    depth_levels: Sequence[float],
) -> xr.Dataset:
    """
    Ensure variable names use a depth level index, not depth level value.
    """
    data_copy = data.copy()

    for var in data.variables:
        # OM4 data format has variables in the form: var_lev_{depthlevel}
        # ex. so_lev_1040_0. We need to convert into var_{depthlevelidx}
        var_str = str(var)
        if "_lev_" in var_str:
            var_split = var_str.split("_lev_")
            var = var_split[0]
            lev_in_depth = float(var_split[1].replace("_", "."))
            lev_in_depth_idx = depth_levels.index(lev_in_depth)
            data_copy = data_copy.rename({var_str: f"{var}_{lev_in_depth_idx!s}"})

    return data_copy


def with_depth_value_vars(
    data: xr.Dataset,
    data_layout: DataLayout,
) -> xr.Dataset:
    """Inverse of `with_level_index_vars`: name 3D variables by depth value.

    Renames the depth-resolved prognostic variables (``<var>_<level_index>``)
    back to the OM4 ``<var>_lev_<depth>`` form (e.g. ``thetao_0`` ->
    ``thetao_lev_2_5``). Which variables to rename is read directly off
    ``data_layout.prognostic_var_names`` rather than inferred from the data, so
    per-level masks (``mask_<i>``) and level-free prognostics (e.g. ``zos``) are
    never mistaken for depth-resolved variables by name alone.
    """
    renames = {}
    for var_name in data_layout.prognostic_var_names:
        base, _, idx = var_name.rpartition("_")
        if not (base and idx.isdigit()):
            continue  # level-free prognostic variable, e.g. zos
        depth = data_layout.depth_levels[int(idx)]
        depth_str = str(depth).replace(".", "_")
        if var_name in data.variables:
            renames[var_name] = f"{base}_lev_{depth_str}"

    return data.rename(renames)


def _channel_variables(dataset: xr.Dataset) -> dict[str, tuple[str, int | None]]:
    """Map canonical names to array names and optional positional depth indices."""
    result: dict[str, tuple[str, int | None]] = {}
    for name, variable in dataset.data_vars.items():
        selections: list[tuple[str, int | None]] = (
            [(f"{name}_{level}", level) for level in range(variable.sizes["lev"])]
            if "lev" in variable.dims
            else [(str(name), None)]
        )
        for channel, level in selections:
            if channel in result:
                raise ValueError(f"Ambiguous canonical channel {channel!r}")
            result[channel] = (str(name), level)
    return result


def expand_compact_levels(dataset: xr.Dataset) -> xr.Dataset:
    """Expose compact depth arrays as canonical channel views without rewriting storage."""
    canonical = xr.Dataset(attrs=dataset.attrs)
    for name, coordinate in dataset.coords.items():
        if "lev" not in coordinate.dims:
            canonical = canonical.assign_coords({name: coordinate})
    for name, variable in dataset.data_vars.items():
        if "lev" not in variable.dims:
            canonical[str(name)] = variable
            continue
        for level in range(variable.sizes["lev"]):
            canonical[f"{name}_{level}"] = variable.isel(lev=level, drop=True)
    return canonical


def with_lat_lon_coords(data: xr.Dataset) -> xr.Dataset:
    """Standardize dataset coordinates; prefer "lat"/"lon" over "y"/"x"."""
    data_copy = data.copy()
    if "lat" not in data_copy.dims:
        # Preserve the 2-D geographic coords under a non-colliding name, then
        # rename the x/y dims to the 1-D lat/lon we standardize on.
        preserve = {n: f"{n}_2d" for n in ("lat", "lon") if n in data_copy.coords}
        data_copy = data_copy.rename(preserve).rename({"x": "lon", "y": "lat"})

    return data_copy


class BatchPreprocessor:
    def __init__(
        self,
        source: CanonicalSource,
        prognostic_var_names: Sequence[str],
        boundary_var_names: Sequence[str],
        *,
        normalize_before_mask: bool = True,
        masked_fill_value: float = 0.0,
    ) -> None:
        """Prepare canonical host tensors for models and restore physical values."""
        self.prognostic_mask = source.masks.prognostic
        self.boundary_mask = source.masks.boundary
        self.normalize_before_mask = normalize_before_mask
        self.masked_fill_value = masked_fill_value

        # Pre-compute arrays for faster tensor normalization. Canonicalization has
        # already aligned every scalar statistic to one ordered logical channel.
        prognostic_statistics = source.statistics(prognostic_var_names)
        boundary_statistics = source.statistics(boundary_var_names)
        self._prognostic_mean_np = prognostic_statistics.mean
        self._prognostic_std_np = prognostic_statistics.std
        self._boundary_mean_np = boundary_statistics.mean
        self._boundary_std_np = boundary_statistics.std

        self._device_static: dict[
            tuple[torch.device, torch.dtype, bool],
            tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        ] = {}

    def prepare_planes(
        self, data: torch.Tensor, device: torch.device, *, boundary: bool = False
    ) -> torch.Tensor:
        """Normalize and mask (..., channel, lat, lon) without changing shape.

        Sample loading, native bulk loading and inference share this operation;
        each can choose whether to flatten histories before passing to a model.
        """
        data = data.to(device=device, non_blocking=True)
        key = (device, data.dtype, boundary)
        static = self._device_static.get(key)
        if static is None:
            mean = self._boundary_mean_np if boundary else self._prognostic_mean_np
            std = self._boundary_std_np if boundary else self._prognostic_std_np
            mask = self.boundary_mask if boundary else self.prognostic_mask
            static = (
                torch.from_numpy(mean).to(device=device, dtype=data.dtype),
                torch.from_numpy(std).to(device=device, dtype=data.dtype),
                mask.to(device=device, non_blocking=True),
            )
            self._device_static[key] = static
        mean_tensor, std_tensor, mask_tensor = static
        if data.shape[-3] != mean_tensor.numel():
            raise ValueError(
                f"Expected {mean_tensor.numel()} variable channels, got {data.shape[-3]}"
            )
        mean_tensor = self._reshape_statistics(mean_tensor, data.ndim)
        std_tensor = self._reshape_statistics(std_tensor, data.ndim)

        def normalize(tensor: torch.Tensor) -> torch.Tensor:
            return ((tensor - mean_tensor) / std_tensor).nan_to_num(nan=0.0)

        if self.normalize_before_mask:
            data = normalize(data)
        data = torch.where(mask_tensor, data, self.masked_fill_value)
        if not self.normalize_before_mask:
            data = normalize(data)
        return data

    @staticmethod
    def _reshape_statistics(statistics: torch.Tensor, ndim: int) -> torch.Tensor:
        shape = [1] * ndim
        shape[-3] = -1
        return statistics.reshape(shape)

    @classmethod
    def _normalize_tensor(
        cls,
        data: torch.Tensor,
        mean: np.ndarray,
        std: np.ndarray,
        *,
        fill_nan: bool = True,
        fill_value: float = 0.0,
    ) -> torch.Tensor:
        if data.shape[-3] != mean.shape[0]:
            raise ValueError(
                f"Expected {mean.shape[0]} variable channels, got {data.shape[-3]}"
            )
        tensor_mean = cls._reshape_statistics(
            torch.from_numpy(mean).to(data.device, data.dtype), data.ndim
        )
        tensor_std = cls._reshape_statistics(
            torch.from_numpy(std).to(data.device, data.dtype), data.ndim
        )
        normalized = (data - tensor_mean) / tensor_std
        if fill_nan:
            normalized = normalized.nan_to_num(nan=fill_value)
        return normalized.to(data.dtype)

    def _prepare(
        self, data: torch.Tensor, device: torch.device, *, boundary: bool = False
    ) -> Input:
        if data.ndim == 4:
            data = data.unsqueeze(0)
        elif data.ndim != 5:
            raise ValueError(f"Expected 4D or 5D canonical planes, got {data.ndim}D")
        tensor = self.prepare_planes(data, device, boundary=boundary)
        return rearrange(
            tensor, "batch time variable lat lon -> batch (time variable) lat lon"
        )

    def prepare_prognostic(
        self, data: torch.Tensor, device: torch.device
    ) -> Prognostic:
        return self._prepare(data, device)

    def prepare_boundary(self, data: torch.Tensor, device: torch.device) -> Input:
        return self._prepare(data, device, boundary=True)

    def normalize_tensor_prognostic(
        self, data: torch.Tensor, fill_nan=True, fill_value=0.0
    ) -> torch.Tensor:
        """Normalize a prognostic tensor without masking or flattening."""
        return self._normalize_tensor(
            data,
            self._prognostic_mean_np,
            self._prognostic_std_np,
            fill_nan=fill_nan,
            fill_value=fill_value,
        )

    def unnormalize_tensor_prognostic(
        self, data: torch.Tensor, fill_value=float("nan")
    ) -> torch.Tensor:
        """Unnormalize prognostic tensor and apply fill value to land cells."""
        tensor_mean = torch.from_numpy(self._prognostic_mean_np).to(
            data.device, data.dtype
        )
        tensor_std = torch.from_numpy(self._prognostic_std_np).to(
            data.device, data.dtype
        )

        expand_var_dim = [1] * data.ndim
        expand_var_dim[-3] = -1
        assert data.shape[-3] == self._prognostic_mean_np.shape[0]
        tensor_mean = tensor_mean.reshape(expand_var_dim)
        tensor_std = tensor_std.reshape(expand_var_dim)

        unnorm = data * tensor_std + tensor_mean
        unnorm = torch.where(
            self.prognostic_mask.to(data.device) == 0, fill_value, unnorm
        )
        unnorm = unnorm.to(data.dtype)
        return unnorm

    def unnormalize_tensor_boundary(
        self, data: torch.Tensor, fill_value=float("nan")
    ) -> torch.Tensor:
        """Unnormalize boundary tensor."""
        tensor_mean = torch.from_numpy(self._boundary_mean_np).to(
            data.device, data.dtype
        )
        tensor_std = torch.from_numpy(self._boundary_std_np).to(data.device, data.dtype)

        expand_var_dim = [1] * data.ndim
        expand_var_dim[-3] = -1
        assert data.shape[-3] == self._boundary_mean_np.shape[0]
        tensor_mean = tensor_mean.reshape(expand_var_dim)
        tensor_std = tensor_std.reshape(expand_var_dim)

        unnorm = data * tensor_std + tensor_mean
        unnorm = torch.where(
            self.boundary_mask.to(data.device) == 0, fill_value, unnorm
        )
        unnorm = unnorm.to(data.dtype)
        return unnorm


@dataclasses.dataclass
class LoadStats:
    """Captures stats about loading a single ModelBatch object."""

    load_time_seconds: float

    @classmethod
    def accumulated(cls, stats: list["LoadStats"]) -> "LoadStats":
        """Accumulate the stats across multiple LoadStats objects in a batch."""
        return cls(sum(s.load_time_seconds for s in stats))


def compact_dataset(ds: xr.Dataset) -> xr.Dataset:
    data = ds.copy()

    var_groups = defaultdict(list)
    for key in data.keys():
        if "_lev_" in (k := str(key)):
            base_name = k.split("_lev_")[0]
            var_groups[base_name].append(k)

    def _parse_level(x) -> float:
        return float(x.split("_lev_")[1].replace("_", "."))

    for base_var, vars_ in var_groups.items():
        sorted_vars = sorted(vars_, key=_parse_level)
        levels = [_parse_level(var) for var in sorted_vars]
        if hasattr(data, "lev"):
            levels = data.lev.values
        da = xr.concat([data[var] for var in sorted_vars], dim="lev").assign_coords(
            lev=("lev", levels)
        )
        data[base_var] = da
        data = data.drop_vars(vars_)

    return data


def stack_levels(
    data: xr.Dataset,
    data_layout: DataLayout,
) -> xr.Dataset:
    """Reassemble a flattened OM4 dataset into analysis-ready, depth-stacked form.

    Inverts the preprocessing flattening so downstream analysis does not have to:
    per-level prognostic channels (``thetao_0`` ...) become ``thetao(lev, ...)``
    and the per-level ``mask_i`` become a single stacked ``wetmask``. Grid
    coordinates are preserved. This is the dataset-level counterpart to the eval
    writer's reassembly, for putting ground-truth inputs on the same footing as
    predictions.

    Implemented as the inverse of `with_level_index_vars` followed by the existing
    `compact_dataset` (stacks the ``_lev_`` form) and `unflatten_masks`.
    """
    data = with_depth_value_vars(data, data_layout)
    data = compact_dataset(data)
    if "mask_0" in data.variables:
        data = unflatten_masks(data, num_levels=len(data_layout.depth_levels))
    return data
