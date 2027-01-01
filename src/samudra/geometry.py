# SPDX-FileCopyrightText: 2026 Samudra Authors
#
# SPDX-License-Identifier: Apache-2.0

"""Where a grid's cells are, how big they are, and how to sum over them."""

import dataclasses
from collections.abc import Sequence
from typing import Any, Literal, Self

import numpy as np
import torch

from samudra.constants import GridType, is_rectilinear
from samudra.invariants.geometry import rectilinear_cell_area
from samudra.metrics.kernels import EARTH_RADIUS_M


@dataclasses.dataclass(frozen=True, kw_only=True)
class Geometry:
    """The cells of one grid, and reductions over them.

    Every tensor has a leading axis of 1, when every window of a batch covers
    the same whole grid (as for OM4), or of the batch's windows, when each
    window is its own tile. Code that reads it works the same either way.
    The horizontal axes are ``y`` and ``x``: on a curved grid they are
    indices, not latitude and longitude.

    - ``wet``: each depth level's wet mask, ``(1|B, levels, y, x)``; a
      variable without depth is on level 0. A channel's mask is its level's.
    - ``lat``, ``lon``: each cell's center, in degrees, ``(1|B, y, x)``.
    - ``area``: each cell's area in m², ``(1|B, y, x)``.

    A grid always knows its wet masks, which is all a training step needs. It
    knows its coordinates and areas when they can be computed (a rectilinear
    grid with at least two cells along each axis) or were read from the
    store; otherwise reading them, or a reduction that needs them, raises
    and says why. So data on a grid Samudra can't measure yet still trains.

    Reductions (``mean``, ``integral``, ``volume``) take each channel's depth
    level (``levels=``, from ``ctx.variables``), so a channel is reduced over
    the cells that are wet at its depth. A mean's denominator comes from the
    masks, not from the batch, so means over chunks of a batch combine into
    the whole batch's mean. They accumulate in float32. Volume uses each
    level's nominal thickness, which overstates the volume of partial bottom
    cells (#973); per-cell thicknesses will replace it.
    """

    wet: torch.Tensor
    # Each level's nominal thickness in m, ``(levels,)``; see the class docs.
    _thickness: torch.Tensor
    # None where unknown; ``_unknown`` says why, for the error reading it raises.
    _lat: torch.Tensor | None = None
    _lon: torch.Tensor | None = None
    _area: torch.Tensor | None = None
    _unknown: str = ""

    @property
    def lat(self) -> torch.Tensor:
        return self._known("lat")

    @property
    def lon(self) -> torch.Tensor:
        return self._known("lon")

    @property
    def area(self) -> torch.Tensor:
        return self._known("area")

    def _known(self, name: str) -> torch.Tensor:
        value = getattr(self, f"_{name}")
        if value is None:
            raise ValueError(f"this grid's {name} isn't known: {self._unknown}")
        return value

    def __post_init__(self) -> None:
        grid = self.wet.shape[-2:]
        for name in ("lat", "lon", "area"):
            tensor = getattr(self, f"_{name}")
            if tensor is None:
                if not self._unknown:
                    raise ValueError(f"say why {name} is unknown (_unknown)")
                continue
            if tensor.ndim != 3 or tensor.shape[-2:] != grid:
                raise ValueError(
                    f"{name} must be (1 or windows, y, x) on the wet mask's grid "
                    f"{tuple(grid)}, got {tuple(tensor.shape)}"
                )
        if self.wet.ndim != 4 or self.wet.dtype != torch.bool:
            raise ValueError(
                "wet must be a bool (1 or windows, levels, y, x) tensor, got "
                f"{self.wet.dtype} {tuple(self.wet.shape)}"
            )
        if self._thickness.shape != (self.wet.shape[1],):
            raise ValueError(
                f"one thickness per level ({self.wet.shape[1]}), got "
                f"{tuple(self._thickness.shape)}"
            )

    @property
    def windows(self) -> int:
        """1 if every window shares this geometry, otherwise the number of
        windows it has a row for (its tensors' leading axis).
        """
        return max(
            len(tensor)
            for name, tensor in self._tensor_fields().items()
            if name != "_thickness"
        )

    @classmethod
    def from_grid(
        cls,
        *,
        lat: torch.Tensor,
        lon: torch.Tensor,
        wet: torch.Tensor,
        thickness: Sequence[float] | torch.Tensor,
        grid_type: GridType,
        area: torch.Tensor | None = None,
    ) -> Self:
        """The geometry of a whole grid, shared by every window (leading 1):
        build one with this, not the constructor.

        On a rectilinear grid (``is_rectilinear(grid_type)``), ``lat`` and
        ``lon`` are its 1-D axes, and its cell areas are exact spherical areas
        between the midpoints of neighbouring centers. On a curved grid they
        are its 2-D coordinates, and its areas must come from the store
        (``area``); 1-D axes there are only cell indices, so its coordinates
        are unknown. ``wet`` is ``(levels, y, x)`` and ``thickness`` each
        level's thickness in m. What can't be known is left unknown (see the
        class docs), not refused.
        """
        # Coordinates may come in different dtypes (float64 lat, float32 lon).
        lat, lon = lat.double(), lon.double()
        coords: tuple[torch.Tensor, torch.Tensor] | None
        unknown = ""
        if lat.ndim == 1 and lon.ndim == 1:
            if is_rectilinear(grid_type):
                if area is None and (len(lat) < 2 or len(lon) < 2):
                    unknown = (
                        f"a {len(lat)} x {len(lon)} grid has an axis of one cell, "
                        "with no spacing to find its cells' edges from"
                    )
                elif area is None:
                    area = torch.from_numpy(_rectilinear_area(lat, lon))
                lat_2d, lon_2d = torch.meshgrid(lat, lon, indexing="ij")
                coords = (lat_2d, lon_2d)
            else:
                unknown = (
                    f"a {grid_type} grid's 1-D axes are cell indices; its 2-D "
                    "coordinates and areas (areacello) aren't read from its store yet"
                )
                coords = None
        elif lat.ndim == 2 and lon.ndim == 2:
            coords = (lat, lon)
            if area is None:
                unknown = (
                    f"a {grid_type} grid's cell areas must come from its store "
                    "(areacello): they can't be computed from cell centers"
                )
        else:
            raise ValueError(
                "lat and lon must both be 1-D axes or both 2-D, got "
                f"{tuple(lat.shape)} and {tuple(lon.shape)}"
            )

        def leading(x: torch.Tensor | None) -> torch.Tensor | None:
            return None if x is None else x.float().unsqueeze(0)

        return cls(
            wet=wet.bool().unsqueeze(0),
            _thickness=torch.as_tensor(thickness, dtype=torch.float32),
            _lat=leading(None if coords is None else coords[0]),
            _lon=leading(None if coords is None else coords[1]),
            _area=leading(area),
            _unknown=unknown,
        )

    def _tensor_fields(self) -> dict[str, torch.Tensor]:
        return {
            field.name: value
            for field in dataclasses.fields(self)
            if isinstance(value := getattr(self, field.name), torch.Tensor)
        }

    def to(self, device: torch.device) -> Self:
        """The same geometry with its tensors on ``device``."""
        moved: dict[str, Any] = {
            name: tensor.to(device, non_blocking=True)
            for name, tensor in self._tensor_fields().items()
        }
        return dataclasses.replace(self, **moved)

    def tensors(self) -> tuple[torch.Tensor, ...]:
        """Every tensor it holds, for a CUDA stream to keep alive."""
        return tuple(self._tensor_fields().values())

    def wet_at(self, levels: Sequence[int]) -> torch.Tensor:
        """The wet masks of ``levels``, one per channel: ``(1|B, C, y, x)``."""
        return self.wet[:, list(levels)]

    def _weighted(
        self, x: torch.Tensor, levels: Sequence[int]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """``x`` times each wet cell's area, zero elsewhere (land's values,
        NaN included, never reach a sum), and the weights: both float32,
        ``(B|1, C, y, x)``.
        """
        wet = self.wet_at(levels)
        weights = self._wet_area(wet)
        if x.ndim != 4 or x.shape[1] != len(levels) or x.shape[-2:] != wet.shape[-2:]:
            raise ValueError(
                f"expected (batch, {len(levels)} channels, {tuple(wet.shape[-2:])}), "
                f"one channel per level, got {tuple(x.shape)}"
            )
        return torch.where(wet, x.float(), 0.0) * weights, weights

    def _wet_area(self, wet: torch.Tensor) -> torch.Tensor:
        # where, not a product: a store's area is often NaN on land.
        return torch.where(wet, self.area.unsqueeze(1), 0.0)

    def integral(
        self,
        x: torch.Tensor,
        *,
        over: Literal["area", "volume"],
        levels: Sequence[int],
    ) -> torch.Tensor:
        """``x`` summed over each channel's wet cells, by area (units of x
        times m²) or by volume (times m³): ``(B, C)``.

        ``x`` is ``(B, C, y, x)`` with ``C == len(levels)``. A volume integral
        multiplies by the level's thickness, so it means nothing for a
        variable without depth (``zos``, on level 0).
        """
        if over not in ("area", "volume"):
            raise ValueError(f"over must be 'area' or 'volume', got {over!r}")
        weighted, _ = self._weighted(x, levels)
        total = weighted.sum(dim=(-2, -1))
        if over == "volume":
            total = total * self._thickness[list(levels)]
        return total

    def mean(self, x: torch.Tensor, *, levels: Sequence[int]) -> torch.Tensor:
        """``x``'s area-weighted mean over each channel's wet cells: ``(B, C)``.

        A channel with no wet cell (a level below a tile's sea floor) has a
        mean of 0.
        """
        weighted, weights = self._weighted(x, levels)
        total = weighted.sum(dim=(-2, -1))
        area = weights.sum(dim=(-2, -1))
        return total / area.clamp_min(torch.finfo(total.dtype).tiny)

    def volume(self, levels: Sequence[int]) -> torch.Tensor:
        """The ocean volume of each of ``levels``, m³: ``(1|B, C)``."""
        wet_area = self._wet_area(self.wet_at(levels)).sum(dim=(-2, -1))
        return wet_area * self._thickness[list(levels)]


def _rectilinear_area(lat: torch.Tensor, lon: torch.Tensor) -> np.ndarray:
    """Exact spherical cell areas of a rectilinear grid, from its centers.

    Cell edges lie midway between neighbouring centers. The outermost edges
    lie half a spacing beyond the outermost centers, or at the pole when that
    is less than a spacing away (a global grid's polar caps). Longitude is
    unwrapped first, so a regional grid may cross 0°/360°, and wraps around
    the globe when the axis spans it, as a regional grid's doesn't.
    """
    lat_edges = _edges(lat.double().numpy())
    if abs(lat_edges[0]) > 90 - abs(lat_edges[1] - lat_edges[0]):
        lat_edges[0] = np.sign(lat_edges[0]) * 90.0
    if abs(lat_edges[-1]) > 90 - abs(lat_edges[-1] - lat_edges[-2]):
        lat_edges[-1] = np.sign(lat_edges[-1]) * 90.0
    lon_c = np.rad2deg(np.unwrap(np.deg2rad(lon.double().numpy())))
    if np.isclose(len(lon_c) * abs(lon_c[1] - lon_c[0]), 360.0, rtol=1e-3):
        wrapped = np.concatenate([lon_c, [lon_c[0] + 360.0]])
        mid = (wrapped[:-1] + wrapped[1:]) / 2
        lon_edges = np.concatenate([[mid[-1] - 360.0], mid])
    else:
        lon_edges = _edges(lon_c)
    lat_b, lon_b = np.meshgrid(lat_edges, lon_edges, indexing="ij")
    return rectilinear_cell_area(lat_b, lon_b, radius=EARTH_RADIUS_M)


def _edges(centers: np.ndarray) -> np.ndarray:
    """Edges midway between centers, and half a spacing beyond each end."""
    mid = (centers[:-1] + centers[1:]) / 2
    first = centers[0] - (mid[0] - centers[0])
    last = centers[-1] + (centers[-1] - mid[-1])
    return np.concatenate([[first], mid, [last]])
