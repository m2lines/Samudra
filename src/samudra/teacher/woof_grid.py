# SPDX-FileCopyrightText: 2026 Samudra Authors
#
# SPDX-License-Identifier: Apache-2.0

"""Mapping between an emulator grid and woof-ocean's latitude-longitude C grid.

woof-ocean (https://github.com/recastsystems/woof-ocean) puts tracers and sea
level at cell centres, eastward velocity on east faces, and northward velocity
on north faces. Its levels are terrain-following: level k of a column of depth
H spans the fraction `dz_frac[k]` of H, the same fractions everywhere. Its
barotropic state is the depth-integrated transport (m2 s-1) on each face.

The emulator's OM4 grids put every field at cell centres on fixed depth levels.
This module converts between the two following the conventions of
woof-ocean's own analysis start (`gpuwm_ocean.data.case`), with plain NumPy so
it runs and tests without a GPU:

* Horizontal: the grids must share longitudes. Rows are interpolated linearly
  in latitude from wet cells only, and wet solver cells the emulator has no
  water for at a depth take the nearest emulator water at that depth.
* Vertical: linear in depth, the nearest level beyond the data.
* Velocity: face values are the mean of the two neighbouring centres, and
  centre values the mean of the open faces around them.
* Sea level: woof-ocean's mean sea level is zero, so the emulator's area mean
  is removed on the way in and restored on the way out.

Mapping a state there and back smooths it: at 1°, linear interpolation to
woof-ocean's levels and back costs about 0.3 °C in the thermocline, more than a
5-day change. So a teacher maps the solver's *increment* back
(`increment_from_woof`), not its state, and an idle solver returns its input
unchanged.

The mapping's `valid` mask marks the emulator cells whose values come entirely
from wet solver cells at that depth, started from emulator water on their own
rows (not copied from a neighbour). Outside it (the Arctic north of woof-ocean's
polar cap, coastlines the two grids draw differently, and depths below the
solver's sea floor) the mapping returns NaN.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np

from samudra.teacher.regrid import (
    fill_nearest,
    interpolate_columns,
    latitude_interpolation_matrix,
    masked_row_interpolation,
)
from samudra.teacher.state import EmulatorGrid, OceanState, SurfaceForcing, ValidMask

# The coverage a cell needs to count as fully from wet solver cells.
_FULL_COVERAGE = 1.0 - 1e-9


@dataclass(frozen=True)
class WoofOceanFields:
    """The woof-ocean ocean state, on woof-ocean's grid.

    `T` and `S` are `(nz, ny, nx)` at centres; `u` and `v` on east and north
    faces; `eta` (m) at centres; `ubt` and `vbt` (m2 s-1) on faces.
    """

    T: np.ndarray
    S: np.ndarray
    u: np.ndarray
    v: np.ndarray
    eta: np.ndarray
    ubt: np.ndarray
    vbt: np.ndarray

    def __sub__(self, other: WoofOceanFields) -> WoofOceanFields:
        return WoofOceanFields(
            **{
                k: getattr(self, k) - getattr(other, k)
                for k in self.__dataclass_fields__
            }
        )


@dataclass(frozen=True)
class WoofOceanForcing:
    """Open-water surface fluxes on woof-ocean's grid, positive into the ocean."""

    tau_x: np.ndarray  # N m-2
    tau_y: np.ndarray  # N m-2
    q_ns_net: np.ndarray  # W m-2, all of OM4's hfds
    fw_net: np.ndarray  # kg m-2 s-1


class WoofGridMapping:
    """Converts states and forcing between an emulator grid and a woof-ocean grid.

    `woof_grid` is the dict woof-ocean builds its model from (`model.grid`):
    `lat_t`, `lon_t`, `H`, `dz_frac`, `area_t`, `mask_t`, `mask_u`, `mask_v`.
    """

    def __init__(self, woof_grid: Mapping[str, np.ndarray], emulator: EmulatorGrid):
        lat_e, lon_e = emulator.rectilinear_axes()
        lat_w = np.asarray(woof_grid["lat_t"], dtype=np.float64)
        lon_w = np.asarray(woof_grid["lon_t"], dtype=np.float64)
        if lon_w.shape != lon_e.shape or not np.allclose(
            np.mod(lon_w, 360.0), np.mod(lon_e, 360.0), atol=1e-6
        ):
            raise ValueError(
                "woof-ocean and the emulator grid must share longitudes; got "
                f"{lon_w.size} woof-ocean columns from {lon_w[0]:.3f} and "
                f"{lon_e.size} emulator columns from {lon_e[0]:.3f}"
            )
        self.emulator = emulator
        self.H = np.asarray(woof_grid["H"], dtype=np.float64)
        self.dz_frac = np.asarray(woof_grid["dz_frac"], dtype=np.float64)
        self.area = np.asarray(woof_grid["area_t"], dtype=np.float64)
        self.wet = np.asarray(woof_grid["mask_t"]) > 0.5
        self.mask_u = np.asarray(woof_grid["mask_u"]) > 0.5
        self.mask_v = np.asarray(woof_grid["mask_v"]) > 0.5
        if not np.isclose(self.dz_frac.sum(), 1.0):
            raise ValueError(f"dz_frac sums to {self.dz_frac.sum()}, not 1")
        if np.any(self.H[self.wet] <= 0):
            raise ValueError("woof-ocean has wet cells with no depth")

        edges = np.concatenate([[0.0], np.cumsum(self.dz_frac)])
        centres = 0.5 * (edges[:-1] + edges[1:])
        # Level-centre depths (nz, ny, nx), as gpuwm_ocean.data.case computes them.
        self.depth = centres[:, None, None] * self.H[None]
        self._to_woof_rows = latitude_interpolation_matrix(lat_e, lat_w)
        self._to_emulator_rows = latitude_interpolation_matrix(lat_w, lat_e)
        self._emulator_top_edges = np.concatenate([[0.0], np.cumsum(emulator.dz)[:-1]])
        # Solver cells whose value at an emulator level comes from emulator
        # water on their own rows, rather than copied by `fill_nearest`.
        self._native = (
            np.einsum(
                "ds,ksx->kdx", self._to_woof_rows, emulator.wet.astype(np.float64)
            )
            > 0
        )
        self.valid = self._valid_mask()

    @property
    def shape(self) -> tuple[int, int, int]:
        return self.depth.shape  # type: ignore[return-value]

    def _valid_mask(self) -> ValidMask:
        # A solver column holds water at an emulator level's centre depth if
        # its sea floor is at least that deep. Its start value there must also
        # be native: a copied value may come from another basin.
        usable = (
            self.wet[None]
            & (self.H[None] >= self.emulator.lev[:, None, None])
            & self._native
        )
        coverage = np.einsum(
            "ds,ksx->kdx", self._to_emulator_rows, usable.astype(np.float64)
        )
        volume = self.emulator.wet & (coverage >= _FULL_COVERAGE)
        return ValidMask(volume, volume[0].copy())

    # -- emulator grid to woof-ocean --------------------------------------------

    def to_woof(self, state: OceanState) -> tuple[WoofOceanFields, float]:
        """The state on woof-ocean's grid, and the sea-level offset removed from it.

        Pass the offset to `from_woof` to restore the emulator's mean sea level.
        """
        if state.shape != self.emulator.shape:
            raise ValueError(
                f"State shape {state.shape} differs from grid {self.emulator.shape}"
            )
        wet_e = self.emulator.wet
        for name in ("thetao", "so", "uo", "vo"):
            if not np.isfinite(getattr(state, name)[wet_e]).all():
                raise ValueError(f"{name} is not finite on every wet emulator cell")
        if not np.isfinite(state.zos[wet_e[0]]).all():
            raise ValueError("zos is not finite on every wet emulator cell")

        T, S, uc, vc = (
            self._volume_to_woof(getattr(state, name))
            for name in ("thetao", "so", "uo", "vo")
        )
        u = 0.5 * (uc + np.roll(uc, -1, axis=2)) * self.mask_u[None]
        v = 0.5 * (vc + vc[:, self._north_row, :]) * self.mask_v[None]
        ubt = self._face_depth(self.mask_u, axis=1) * np.tensordot(self.dz_frac, u, 1)
        vbt = self._face_depth(self.mask_v, axis=0) * np.tensordot(self.dz_frac, v, 1)

        eta = self._surface_to_woof(state.zos, wet_e[0])
        offset = float((eta * self.area)[self.wet].sum() / self.area[self.wet].sum())
        eta = np.where(self.wet, eta - offset, 0.0)
        return WoofOceanFields(T, S, u, v, eta, ubt, vbt), offset

    def forcing_to_woof(self, forcing: SurfaceForcing) -> WoofOceanForcing:
        """Open-water fluxes on woof-ocean's grid.

        All of `hfds` goes in as non-solar heat. OM4's `hfds` is the net flux
        through the surface, so it does not say how much is shortwave that would
        penetrate below the top level. Without `wfo` the freshwater flux is zero.
        """
        wet0 = self.emulator.wet[0]

        def surface(a: np.ndarray) -> np.ndarray:
            if not np.isfinite(a[wet0]).all():
                raise ValueError("Forcing is not finite on every wet emulator cell")
            return self._surface_to_woof(a, wet0)

        zeros = np.zeros_like(self.H)
        return WoofOceanForcing(
            tau_x=surface(forcing.tauuo),
            tau_y=surface(forcing.tauvo),
            q_ns_net=surface(forcing.hfds),
            fw_net=zeros if forcing.wfo is None else surface(forcing.wfo),
        )

    def _volume_to_woof(self, field: np.ndarray) -> np.ndarray:
        on_rows, coverage = masked_row_interpolation(
            self._to_woof_rows, field, self.emulator.wet
        )
        covered = coverage > 0
        # Solver columns read an emulator level if they reach below its top.
        need = self.wet[None] & (self.H[None] > self._emulator_top_edges[:, None, None])
        filled = np.stack(
            [fill_nearest(on_rows[k], covered[k], need[k]) for k in range(len(on_rows))]
        )
        out = interpolate_columns(
            filled, self.emulator.lev, np.isfinite(filled), self.depth
        )
        if not np.isfinite(out[:, self.wet]).all():
            raise ValueError("Some wet woof-ocean columns received no emulator data")
        return np.where(self.wet[None], out, 0.0)

    def _surface_to_woof(self, field: np.ndarray, valid: np.ndarray) -> np.ndarray:
        on_rows, coverage = masked_row_interpolation(self._to_woof_rows, field, valid)
        filled = fill_nearest(on_rows, coverage > 0, self.wet)
        return np.where(self.wet, filled, 0.0)

    @property
    def _north_row(self) -> np.ndarray:
        ny = self.H.shape[0]
        return np.minimum(np.arange(ny) + 1, ny - 1)

    def _face_depth(self, mask: np.ndarray, axis: int) -> np.ndarray:
        if axis == 1:
            neighbour = np.roll(self.H, -1, axis=1)
        else:
            neighbour = self.H[self._north_row, :]
        return 0.5 * (self.H + neighbour) * mask

    # -- woof-ocean to emulator grid --------------------------------------------

    def from_woof(self, fields: WoofOceanFields, zos_offset: float) -> OceanState:
        """The state on the emulator grid; NaN outside `valid`."""
        uc = _face_mean(fields.u, self.mask_u, axis=2)
        vc = _face_mean(fields.v, self.mask_v, axis=1)
        volume = {
            name: self._volume_to_emulator(a)
            for name, a in (
                ("thetao", fields.T),
                ("so", fields.S),
                ("uo", uc),
                ("vo", vc),
            )
        }
        zos, _ = masked_row_interpolation(self._to_emulator_rows, fields.eta, self.wet)
        state = OceanState(**volume, zos=zos + zos_offset)
        nan = state.map(lambda _, a: np.full_like(a, np.nan))
        return state.where(self.valid, nan)

    def increment_from_woof(
        self, start: WoofOceanFields, end: WoofOceanFields
    ) -> OceanState:
        """The change from `start` to `end` on the emulator grid; NaN outside `valid`."""
        return self.from_woof(end - start, zos_offset=0.0)

    def _volume_to_emulator(self, field: np.ndarray) -> np.ndarray:
        columns_valid = np.ascontiguousarray(
            np.broadcast_to(self.wet[None], field.shape)
        )
        on_levels = interpolate_columns(
            field, self.depth, columns_valid, self.emulator.lev
        )
        # Mask by geometry, not by finiteness, so a non-finite solver value
        # reaches the emulator cells it feeds instead of being skipped.
        wet = np.broadcast_to(self.wet[None], on_levels.shape)
        out, _ = masked_row_interpolation(self._to_emulator_rows, on_levels, wet)
        return out


def _face_mean(face: np.ndarray, mask: np.ndarray, axis: int) -> np.ndarray:
    """Centre values from the open faces on either side along `axis`.

    `axis` 2 averages a cell's east face with its west neighbour's, periodic in
    longitude; `axis` 1 its north face with its south neighbour's.
    """
    open_ = np.broadcast_to(mask[None], face.shape).astype(np.float64)
    if axis == 2:
        other, other_open = np.roll(face, 1, axis=2), np.roll(open_, 1, axis=2)
    elif axis == 1:
        other = np.concatenate([np.zeros_like(face[:, :1]), face[:, :-1]], axis=1)
        other_open = np.concatenate(
            [np.zeros_like(open_[:, :1]), open_[:, :-1]], axis=1
        )
    else:
        raise ValueError(f"axis must be 1 or 2, got {axis}")
    count = open_ + other_open
    total = face * open_ + other * other_open
    return np.where(count > 0, total / np.maximum(count, 1.0), 0.0)
