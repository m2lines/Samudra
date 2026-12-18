# SPDX-FileCopyrightText: 2026 Samudra Authors
#
# SPDX-License-Identifier: Apache-2.0

"""Conservation built into the model: a layer that closes the global heat budget.

A cell-wise loss barely sees a small error that the whole ocean shares, yet such
an error adds up to a large error in heat content. Rollouts of our 1° models take
up heat 1.5x as fast as OM4, as a nearly constant excess on every step. Rather than
penalize that excess, :class:`HeatBudgetClosure` makes it impossible: after each
step, the change in global heat content equals the surface heat flux times the
step length, plus a fixed offset for what the stored data don't close themselves.

The idea follows MC-LSTM (Hoedt et al. 2021), which conserves mass by letting the
network decide only where mass goes, never how much there is. Here the network
predicts temperatures as before; the layer then measures the step's heat change,
compares it with the budget, and spreads the shortfall over the ocean. The spread
can be fixed or learned, and gradients flow through the layer, so the network is
trained with the budget closed rather than corrected afterwards.

Everything is in physical units: heat in joules from true cell volumes, and the
flux from the stored surface heat flux, de-normalized. Global sums accumulate in
float64, since one step's heat change is about 1e-5 of the ocean's heat content.
"""

import dataclasses
import hashlib
from collections.abc import Sequence
from pathlib import Path
from typing import Literal

import numpy as np
import torch
import xarray as xr
from jaxtyping import Float

from samudra.constants import is_rectilinear

RHO0_CP = 1035.0 * 3992.0  # MOM6's rho0 * c_p, J m^-3 K^-1, matching hfds
SECONDS_PER_YEAR = 365.25 * 86400.0

Spread = Literal["uniform", "level_shares", "learned_level_shares"]


class HeatBudgetClosure(torch.nn.Module):
    """Close the global heat budget of each predicted step, exactly.

    For a prediction ``theta`` of the next state from the newest input ``theta0``,
    the layer computes the heat change ``dH = rho0 c_p sum V (theta - theta0)`` over
    every wet cell, and the budget ``B = F dt + offset``, with ``F`` the surface
    heat flux of the newest input step integrated over the ocean surface. It then
    adds a temperature change that carries ``B - dH`` joules, spread by ``spread``:

    * ``uniform``: the same temperature change in every wet cell.
    * ``level_shares``: each level takes a fixed share of the heat, uniform within
      the level.
    * ``learned_level_shares``: the same, with the shares a softmax of learned
      logits, initialized to each level's share of the ocean's volume (which is
      ``uniform``).

    The prediction's other channels, and land, are left as they are.

    Args:
        theta_channels: the temperature channel of each level, top to bottom, in
            the order of one step's prognostic channels.
        theta_std: the normalization std of each of those channels (K per unit).
        num_prognostic: the number of prognostic channels in one step.
        flux_channel: the surface heat flux's channel in one step's boundary
            channels.
        flux_mean, flux_std: its normalization mean and std (W m^-2).
        num_boundary: the number of boundary channels in one step.
        input_steps: the number of input steps; the newest is used.
        volume: each cell's ocean volume per level (m^3), zero on land, shaped
            (level, lat, lon) like the grid.
        surface_area: each cell's ocean area at the surface (m^2), zero on land.
        step_seconds: the step's length.
        offset_joules: added to the budget every step.
        spread: how the correction is spread, as above.
        level_shares: each level's share of the heat for ``level_shares``.
    """

    theta_channels: torch.Tensor
    theta_std: torch.Tensor
    volume: torch.Tensor
    surface_area: torch.Tensor
    level_volume: torch.Tensor
    shares: torch.Tensor
    level_logits: torch.nn.Parameter

    def __init__(
        self,
        *,
        theta_channels: Sequence[int],
        theta_std: Float[torch.Tensor, " level"],
        num_prognostic: int,
        flux_channel: int,
        flux_mean: float,
        flux_std: float,
        num_boundary: int,
        input_steps: int,
        volume: Float[np.ndarray, "level lat lon"],
        surface_area: Float[np.ndarray, "lat lon"],
        step_seconds: float,
        offset_joules: float,
        spread: Spread = "uniform",
        level_shares: Sequence[float] | None = None,
    ) -> None:
        super().__init__()
        n_level = len(theta_channels)
        if len(set(theta_channels)) != n_level or not all(
            0 <= c < num_prognostic for c in theta_channels
        ):
            raise ValueError(
                f"Temperature channels must be distinct, in [0, {num_prognostic}): "
                f"{list(theta_channels)}"
            )
        if n_level == 0 or theta_std.shape != (n_level,):
            raise ValueError(
                f"Need one std per temperature level; got {n_level} channels and "
                f"std of shape {tuple(theta_std.shape)}"
            )
        if not bool((theta_std > 0).all()):
            raise ValueError("Temperature stds must be positive")
        if volume.ndim != 3 or volume.shape[0] != n_level:
            raise ValueError(
                f"volume must be (level, lat, lon) with {n_level} levels, got "
                f"{volume.shape}"
            )
        if surface_area.shape != volume.shape[1:]:
            raise ValueError(
                f"surface_area {surface_area.shape} doesn't match the volume's grid "
                f"{volume.shape[1:]}"
            )
        if not (np.isfinite(volume).all() and (volume >= 0).all()):
            raise ValueError("Cell volumes must be finite and non-negative")
        if not (np.isfinite(surface_area).all() and (surface_area >= 0).all()):
            raise ValueError("Surface areas must be finite and non-negative")
        level_volume = volume.reshape(n_level, -1).sum(axis=1)
        if not (level_volume > 0).all():
            raise ValueError("Every level needs some ocean volume")
        if not 0 <= flux_channel < num_boundary or flux_std <= 0:
            raise ValueError(
                f"Bad flux channel {flux_channel} of {num_boundary}, or std {flux_std}"
            )
        if input_steps < 1 or step_seconds <= 0:
            raise ValueError(f"Bad input_steps {input_steps} or step {step_seconds}")
        if (spread == "level_shares") != (level_shares is not None):
            raise ValueError(
                "level_shares is needed with, and only with, 'level_shares'"
            )
        self.n_level = n_level
        self.num_prognostic = num_prognostic
        self.flux_index = (input_steps - 1) * num_boundary + flux_channel
        self.flux_mean = float(flux_mean)
        self.flux_std = float(flux_std)
        self.step_seconds = float(step_seconds)
        self.offset_joules = float(offset_joules)
        self.spread = spread
        self.register_buffer(
            "theta_channels", torch.as_tensor(list(theta_channels)), persistent=False
        )
        self.register_buffer("theta_std", theta_std.to(torch.float64), persistent=False)
        self.register_buffer(
            "volume", torch.from_numpy(volume.astype(np.float64)), persistent=False
        )
        # Binds a checkpoint to the exact cell volumes and areas it trained with.
        self.geometry_sha256 = hashlib.sha256(
            np.ascontiguousarray(volume, dtype=np.float64).tobytes()
            + np.ascontiguousarray(surface_area, dtype=np.float64).tobytes()
        ).hexdigest()
        self.register_buffer(
            "surface_area",
            torch.from_numpy(surface_area.astype(np.float64)),
            persistent=False,
        )
        self.register_buffer(
            "level_volume",
            torch.from_numpy(level_volume.astype(np.float64)),
            persistent=False,
        )
        if level_shares is not None:
            shares = torch.as_tensor(list(level_shares), dtype=torch.float64)
            if shares.shape != (n_level,) or bool((shares < 0).any()):
                raise ValueError(f"Need {n_level} non-negative level shares")
            # Exactly, to rounding: the shortfall left over is (sum - 1) times it.
            if abs(float(shares.sum()) - 1.0) > 1e-12:
                raise ValueError(
                    f"Level shares must sum to 1, got {float(shares.sum())}"
                )
            self.register_buffer("shares", shares, persistent=False)
        if spread == "learned_level_shares":
            init = torch.log(self.level_volume / self.level_volume.sum()).float()
            self.level_logits = torch.nn.Parameter(init)

    def get_extra_state(self) -> dict:
        # What the budget depends on, so a checkpoint can't load into a
        # differently configured closure, or into a model without one.
        return {
            "spread": self.spread,
            "offset_joules": self.offset_joules,
            "step_seconds": self.step_seconds,
            "flux_mean": self.flux_mean,
            "flux_std": self.flux_std,
            "volume_m3": float(self.volume.sum()),
            "surface_area_m2": float(self.surface_area.sum()),
            "wet_cells": int((self.volume > 0).sum()),
            "geometry_sha256": self.geometry_sha256,
            "level_shares": (
                self.shares.tolist() if self.spread == "level_shares" else None
            ),
        }

    def set_extra_state(self, state: dict) -> None:
        mine = self.get_extra_state()
        differ = {
            key: (state.get(key), value)
            for key, value in mine.items()
            if not (
                np.isclose(state.get(key, np.nan), value, rtol=1e-9, atol=0.0)
                if isinstance(value, float)
                else state.get(key) == value
            )
        }
        if differ:
            raise ValueError(
                "This checkpoint's heat budget closure differs from this model's "
                f"(checkpoint, model): {differ}"
            )

    def level_shares(self) -> Float[torch.Tensor, " level"]:
        """Each level's share of the correction's heat."""
        if self.spread == "uniform":
            return self.level_volume / self.level_volume.sum()
        if self.spread == "level_shares":
            return self.shares
        return torch.softmax(self.level_logits.to(torch.float64), dim=0)

    def heat_change(
        self,
        prognostic: Float[torch.Tensor, "batch hist*var lat lon"],
        prediction: Float[torch.Tensor, "batch var lat lon"],
    ) -> Float[torch.Tensor, " batch"]:
        """The predicted step's change in global heat content (J)."""
        newest = prognostic[:, -self.num_prognostic :]
        idx = self.theta_channels
        delta = prediction[:, idx].to(torch.float64) - newest[:, idx].to(torch.float64)
        # Land may hold anything, NaN included; it carries no volume.
        delta = torch.where(self.volume > 0, delta, 0.0)
        per_level = (delta * self.volume).sum(dim=(-2, -1))  # (batch, level)
        return RHO0_CP * (per_level * self.theta_std).sum(dim=-1)

    def budget(
        self, boundary: Float[torch.Tensor, "batch steps*bvar lat lon"]
    ) -> Float[torch.Tensor, " batch"]:
        """The step's heat budget (J): surface flux times the step, plus the offset."""
        flux = self.flux_mean + self.flux_std * boundary[:, self.flux_index].to(
            torch.float64
        )
        flux = torch.where(self.surface_area > 0, flux, 0.0)
        watts = (flux * self.surface_area).sum(dim=(-2, -1))
        return watts * self.step_seconds + self.offset_joules

    def forward(
        self,
        prognostic: Float[torch.Tensor, "batch hist*var lat lon"],
        boundary: Float[torch.Tensor, "batch steps*bvar lat lon"],
        prediction: Float[torch.Tensor, "batch var lat lon"],
    ) -> Float[torch.Tensor, "batch var lat lon"]:
        """The prediction with its global heat change set to the budget.

        ``prediction`` is one normalized next state; the newest input step of
        ``prognostic`` is the state it starts from.
        """
        if prediction.shape[1] != self.num_prognostic:
            raise ValueError(
                "HeatBudgetClosure closes one output step at a time; got "
                f"{prediction.shape[1]} channels for {self.num_prognostic} variables"
            )
        shortfall = self.budget(boundary) - self.heat_change(prognostic, prediction)
        # Temperature change per level (K) that carries each level's share.
        kelvin = (
            shortfall[:, None] * self.level_shares() / (RHO0_CP * self.level_volume)
        )
        wet = (self.volume > 0).to(torch.float64)
        normalized = (kelvin / self.theta_std)[:, :, None, None] * wet
        idx = self.theta_channels
        corrected = prediction.clone()
        corrected[:, idx] = (prediction[:, idx].to(torch.float64) + normalized).to(
            prediction.dtype
        )
        return corrected


def joules_per_step(offset_zj_per_year: float, step_seconds: float) -> float:
    """A yearly heat rate in ZJ/yr as joules per step."""
    return offset_zj_per_year * 1e21 * step_seconds / SECONDS_PER_YEAR


@dataclasses.dataclass(frozen=True)
class Geometry:
    """What the layer needs to count heat: cell volumes, surface areas, latitudes."""

    volume: Float[np.ndarray, "level lat lon"]
    surface_area: Float[np.ndarray, "lat lon"]
    lat: np.ndarray


def load_geometry(path: str | Path) -> Geometry:
    """Read a geometry .npz written by :func:`build_geometry`."""
    with np.load(path) as f:
        missing = {"volume", "surface_area", "lat"} - set(f.files)
        if missing:
            raise ValueError(
                f"{path} is not a closure geometry: missing {sorted(missing)}"
            )
        return Geometry(
            volume=f["volume"].astype(np.float64),
            surface_area=f["surface_area"].astype(np.float64),
            lat=f["lat"].astype(np.float64),
        )


def build_geometry(
    store: xr.Dataset, native_static: xr.Dataset | None
) -> tuple[Geometry, dict]:
    """Cell volumes and surface areas for a Samudra store.

    Without ``native_static``, volumes are the store's own: area x ocean_fraction
    x dz, which counts every wet bottom cell at its level's full thickness and
    puts about 10% too much water in the deep ocean (#973). With OM4's native
    ``ocean_static``, every native wet cell is assigned to the store cell that
    contains its centre and contributes area x clip(deptho - top, 0, dz) to each
    level, so the global volume is the native one. A store cell that is wet but
    receives no native centre keeps the store's volume.

    Returns the geometry and a summary of the volumes.
    """
    if "grid_type" not in store.attrs:
        raise ValueError("The store has no grid_type attribute")
    grid_type = store.attrs["grid_type"]
    if not is_rectilinear(grid_type):
        raise ValueError(
            f"build_geometry bins native cells by 1-D cell edges; a {grid_type!r} grid "
            "needs a different assignment"
        )
    if store.dz.ndim != 1:
        raise ValueError(
            f"build_geometry needs one thickness per level; this store's dz has dims "
            f"{store.dz.dims}"
        )
    dz = store.dz.values.astype(np.float64)
    top = np.concatenate([[0.0], np.cumsum(dz)[:-1]])
    n_level = dz.size
    area = store.areacello.values.astype(np.float64)
    frac = np.nan_to_num(store.ocean_fraction.values.astype(np.float64))
    mask = np.stack([store[f"mask_{k}"].values.astype(bool) for k in range(n_level)])
    v_store = np.where(mask, area[None] * frac * dz[:, None, None], 0.0)
    surface_area = np.where(mask[0], area * frac[0], 0.0)
    lat = store.lat.values
    lat = lat[:, 0] if lat.ndim == 2 else lat
    summary = {"store_volume_m3": float(v_store.sum())}
    volume = v_store
    if native_static is not None:
        lat_e = store.lat_b.values[:, 0].astype(np.float64)
        lon_e = store.lon_b.values[0, :].astype(np.float64)
        if not (np.all(np.diff(lat_e) > 0) and np.all(np.diff(lon_e) > 0)):
            raise ValueError("Expected increasing cell edges in lat_b and lon_b")
        ny, nx = area.shape
        a_n = native_static.areacello.values.astype(np.float64)
        wet_n = native_static.wet.values.astype(np.float64)
        dep_n = np.nan_to_num(native_static.deptho.values.astype(np.float64))
        glat = native_static.geolat.values.astype(np.float64)
        glon = (
            np.mod(native_static.geolon.values.astype(np.float64) - lon_e[0], 360.0)
            + lon_e[0]
        )
        ok = (wet_n > 0) & (dep_n > 0) & np.isfinite(a_n)
        if not (np.isfinite(glat[ok]).all() and np.isfinite(glon[ok]).all()):
            raise ValueError("Some native wet cells have no finite position")
        if glat[ok].min() < lat_e[0] or glat[ok].max() > lat_e[-1]:
            raise ValueError("Some native wet cells lie outside the store's latitudes")
        iy = np.clip(np.searchsorted(lat_e, glat[ok], side="right") - 1, 0, ny - 1)
        ix = np.clip(np.searchsorted(lon_e, glon[ok], side="right") - 1, 0, nx - 1)
        a, d = (a_n * wet_n)[ok], dep_n[ok]
        binned = np.zeros((n_level, ny, nx))
        for k in range(n_level):
            np.add.at(binned[k], (iy, ix), a * np.clip(d - top[k], 0.0, dz[k]))
        outside = float(binned[~mask].sum())
        if outside > 1e-6 * binned.sum():
            raise ValueError(
                f"{outside:.3e} m^3 of native water falls in cells the store marks dry"
            )
        gap = mask & (binned == 0)
        volume = np.where(gap, v_store, np.where(mask, binned, 0.0))
        summary |= {
            "native_volume_m3": float(a.dot(np.clip(d, 0.0, dz.sum()))),
            "true_volume_m3": float(volume.sum()),
            "cells_kept_at_store_volume": int(gap.sum()),
        }
    return Geometry(volume=volume, surface_area=surface_area, lat=lat), summary


def main(argv: Sequence[str] | None = None) -> None:
    import argparse
    import json

    parser = argparse.ArgumentParser(prog="python -m samudra.conservation")
    sub = parser.add_subparsers(dest="command", required=True)
    geo = sub.add_parser("geometry", help="write a HeatBudgetClosure geometry .npz")
    geo.add_argument(
        "store", help="a Samudra store, e.g. .../v2026-09/om4_onedeg/OM4.zarr"
    )
    geo.add_argument("out", help="the .npz to write")
    geo.add_argument(
        "--native-static",
        help=(
            "OM4's native ocean_static store, for volumes clipped at the bathymetry, "
            "e.g. https://nyu1.osn.mghpcc.org/m2lines-pubs/Samudra/raw/"
            "ocean_static_no_mask_table.zarr. Without it, the store's own volumes."
        ),
    )
    args = parser.parse_args(argv)
    store = xr.open_zarr(args.store)
    static = xr.open_zarr(args.native_static) if args.native_static else None
    geometry, summary = build_geometry(store, static)
    np.savez_compressed(args.out, **dataclasses.asdict(geometry))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
