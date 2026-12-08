# SPDX-FileCopyrightText: 2026 Samudra Authors
#
# SPDX-License-Identifier: Apache-2.0

"""Ocean states, forcing, and grids in physical units, as a teacher solver sees them.

A teacher works in physical units on depth-stacked arrays, not in the emulator's
normalized, depth-flattened channels. These containers hold one time step:

* `OceanState`: the prognostic fields (`thetao`, `so`, `uo`, `vo` on
  `(lev, y, x)` and `zos` on `(y, x)`), NaN where the emulator grid is dry.
* `SurfaceForcing`: the boundary fields over one window, plus its day of
  year.
* `EmulatorGrid`: the emulator grid's geometry and wet mask.
* `ValidMask`: where a teacher's prediction is meaningful (for example, where
  both the emulator grid and the solver's grid are wet).

The arrays are float64 NumPy arrays. A solver's own grid never appears here:
each solver adapter maps to and from the emulator grid.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from samudra.constants import GridType, is_rectilinear

VOLUME_FIELDS = ("thetao", "so", "uo", "vo")
SURFACE_FIELDS = ("zos",)
STATE_FIELDS = VOLUME_FIELDS + SURFACE_FIELDS


@dataclass(frozen=True)
class ValidMask:
    """Boolean masks of the cells a comparison or target may use."""

    volume: np.ndarray  # (lev, y, x)
    surface: np.ndarray  # (y, x)

    def __post_init__(self) -> None:
        if self.volume.dtype != bool or self.surface.dtype != bool:
            raise TypeError("ValidMask arrays must be boolean")
        if self.volume.ndim != 3 or self.volume.shape[1:] != self.surface.shape:
            raise ValueError(
                f"ValidMask shapes disagree: volume {self.volume.shape}, "
                f"surface {self.surface.shape}"
            )

    def for_field(self, name: str) -> np.ndarray:
        return self.surface if name in SURFACE_FIELDS else self.volume

    def __and__(self, other: ValidMask) -> ValidMask:
        return ValidMask(self.volume & other.volume, self.surface & other.surface)


@dataclass(frozen=True)
class OceanState:
    """One time step of the prognostic ocean state in physical units."""

    thetao: np.ndarray  # (lev, y, x), degC
    so: np.ndarray  # (lev, y, x), psu
    uo: np.ndarray  # (lev, y, x), m s-1, eastward
    vo: np.ndarray  # (lev, y, x), m s-1, northward
    zos: np.ndarray  # (y, x), m

    def __post_init__(self) -> None:
        shape = self.thetao.shape
        if len(shape) != 3:
            raise ValueError(f"thetao must be (lev, y, x), got {shape}")
        for name in VOLUME_FIELDS:
            if getattr(self, name).shape != shape:
                raise ValueError(
                    f"{name} has shape {getattr(self, name).shape}, thetao {shape}"
                )
        if self.zos.shape != shape[1:]:
            raise ValueError(f"zos has shape {self.zos.shape}, expected {shape[1:]}")

    @property
    def shape(self) -> tuple[int, int, int]:
        return self.thetao.shape  # type: ignore[return-value]

    def fields(self) -> dict[str, np.ndarray]:
        return {name: getattr(self, name) for name in STATE_FIELDS}

    def map(self, fn: Callable[[str, np.ndarray], np.ndarray]) -> OceanState:
        """A new state with `fn(name, array)` applied to every field."""
        return OceanState(**{n: fn(n, a) for n, a in self.fields().items()})

    def combine(
        self,
        other: OceanState,
        fn: Callable[[np.ndarray, np.ndarray], np.ndarray],
    ) -> OceanState:
        """A new state with `fn(self_field, other_field)` for every field."""
        if other.shape != self.shape:
            raise ValueError(f"State shapes differ: {self.shape} and {other.shape}")
        return OceanState(
            **{n: fn(a, getattr(other, n)) for n, a in self.fields().items()}
        )

    def __add__(self, other: OceanState) -> OceanState:
        return self.combine(other, np.add)

    def __sub__(self, other: OceanState) -> OceanState:
        return self.combine(other, np.subtract)

    def scale(self, factor: float) -> OceanState:
        return self.map(lambda _, a: a * factor)

    def where(self, valid: ValidMask, other: OceanState) -> OceanState:
        """This state where `valid`, `other` elsewhere."""
        return OceanState(
            **{
                n: np.where(valid.for_field(n), a, getattr(other, n))
                for n, a in self.fields().items()
            }
        )


@dataclass(frozen=True)
class SurfaceForcing:
    """The boundary fields over one emulator window, in physical units, on `(y, x)`.

    Signs follow OM4: stresses are downward onto the ocean, and `hfds` and `wfo`
    are positive into the ocean. `wfo` is optional because some emulator
    configurations do not use it. `day_of_year` (1-based, fractional) places the
    window in the seasonal cycle for solvers that need it.

    `hfds` was computed by the simulation's bulk formulas from its own sea
    surface temperature, `reference_sst` (optional, NaN on land). A state with
    a different SST would have seen a different flux;
    `with_heat_flux_feedback` approximates that.
    """

    tauuo: np.ndarray  # N m-2
    tauvo: np.ndarray  # N m-2
    hfds: np.ndarray  # W m-2
    day_of_year: float
    wfo: np.ndarray | None = None  # kg m-2 s-1
    reference_sst: np.ndarray | None = None  # degC

    def __post_init__(self) -> None:
        shape = self.tauuo.shape
        for name in ("tauvo", "hfds", "wfo", "reference_sst"):
            a = getattr(self, name)
            if a is not None and a.shape != shape:
                raise ValueError(f"{name} has shape {a.shape}, tauuo {shape}")
        if not 1.0 <= self.day_of_year < 367.0:
            raise ValueError(f"day_of_year must be in [1, 367), got {self.day_of_year}")

    def sst_anomaly(self, state: OceanState) -> np.ndarray:
        """`state`'s top-level temperature minus `reference_sst`, 0 where either is NaN."""
        if self.reference_sst is None:
            raise ValueError("This forcing has no reference_sst")
        anomaly = state.thetao[0] - self.reference_sst
        return np.where(np.isfinite(anomaly), anomaly, 0.0)

    def with_heat_flux_feedback(
        self, sst_anomaly: np.ndarray, feedback: float
    ) -> SurfaceForcing:
        """This forcing with `hfds` lowered by `feedback` (W m-2 K-1) times `sst_anomaly`.

        A linearized bulk formula: an ocean warmer than `reference_sst` loses
        more heat. Observed net feedbacks are roughly 10-50 W m-2 K-1.
        """
        if feedback < 0:
            raise ValueError(f"feedback must be non-negative, got {feedback}")
        if sst_anomaly.shape != self.hfds.shape:
            raise ValueError(
                f"sst_anomaly has shape {sst_anomaly.shape}, hfds {self.hfds.shape}"
            )
        return dataclasses.replace(self, hfds=self.hfds - feedback * sst_anomaly)


@dataclass(frozen=True)
class EmulatorGrid:
    """The emulator grid's geometry.

    `lat` and `lon` are 2-D, as stored with the data. `area` weights cells
    (only ratios matter, so the OM4 `areacello` label mix-up is harmless here),
    `dz` is the layer thickness, and `wet` the per-level wet mask.
    """

    lat: np.ndarray  # (y, x), degrees north
    lon: np.ndarray  # (y, x), degrees east
    lev: np.ndarray  # (lev,), m, layer-centre depth
    dz: np.ndarray  # (lev,), m, layer thickness
    area: np.ndarray  # (y, x)
    wet: np.ndarray  # (lev, y, x), bool
    grid_type: GridType

    def __post_init__(self) -> None:
        if self.wet.dtype != bool:
            raise TypeError("EmulatorGrid.wet must be boolean")
        horizontal = self.lat.shape
        for name in ("lon", "area"):
            if getattr(self, name).shape != horizontal:
                raise ValueError(
                    f"{name} has shape {getattr(self, name).shape}, lat {horizontal}"
                )
        if self.wet.shape != (self.lev.size, *horizontal):
            raise ValueError(
                f"wet has shape {self.wet.shape}, expected {(self.lev.size, *horizontal)}"
            )
        if self.dz.shape != self.lev.shape:
            raise ValueError(f"dz has shape {self.dz.shape}, lev {self.lev.shape}")
        if np.any(self.wet[1:] & ~self.wet[:-1]):
            raise ValueError("Wet masks must nest with depth")

    @property
    def shape(self) -> tuple[int, int, int]:
        return self.wet.shape  # type: ignore[return-value]

    def rectilinear_axes(self) -> tuple[np.ndarray, np.ndarray]:
        """The 1-D latitude and longitude axes of a rectilinear grid.

        Raises for a curvilinear grid, or for a grid labelled rectilinear whose
        2-D coordinates are not an outer product of 1-D axes.
        """
        if not is_rectilinear(self.grid_type):
            raise ValueError(
                f"A {self.grid_type!r} grid has no 1-D latitude and longitude axes"
            )
        lat1, lon1 = self.lat[:, 0], self.lon[0, :]
        if not (
            np.allclose(self.lat, lat1[:, None]) and np.allclose(self.lon, lon1[None])
        ):
            raise ValueError(
                f"Grid is labelled {self.grid_type!r} but its coordinates are not "
                "rectilinear"
            )
        return lat1, lon1

    def valid_everywhere_wet(self) -> ValidMask:
        return ValidMask(self.wet.copy(), self.wet[0].copy())

    def replace(self, **changes) -> EmulatorGrid:
        return dataclasses.replace(self, **changes)
