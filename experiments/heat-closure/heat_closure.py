# SPDX-FileCopyrightText: 2026 Samudra Authors
#
# SPDX-License-Identifier: Apache-2.0

"""Heat budget closure as a Samudra plugin: global heat changes only by the surface flux.

A cell-wise loss barely sees an error that the whole ocean shares, yet such an
error adds up to a large error in heat content: our 1° rollouts take up heat
about 1.5x as fast as OM4, through a nearly constant excess on every step. This
plugin makes that excess impossible. After each predicted step it sets the
change in global ocean heat content to the surface heat flux times the step,
plus a fixed offset (geothermal heating), and spreads the difference over the
ocean's temperatures. Gradients flow through it, so the network trains with the
budget closed. The idea is MC-LSTM's (Hoedt et al. 2021): the network decides
where heat goes, never how much there is.

For a predicted temperature θ̂ starting from the newest input θ₀:

    ΔH = ρ₀ c_p Σ V (θ̂ − θ₀)          over wet cells, V the cell volumes
    B  = Δt Σ hfds A + offset          hfds at the newest input, A the ocean area
    θ  = θ̂ + s_k (B − ΔH) / (ρ₀ c_p V_k)   in every wet cell of level k

with s_k each level's share of the correction and V_k the level's volume, so the
corrected step's heat change is exactly B. ρ₀ c_p is MOM6's 1035 × 3992, the
value OM4 computed hfds with (`samudra.constants`).

Use it from a config: list this module under ``plugins:``, with its directory on
``PYTHONPATH``, and pick ``model.type: heat_closed``. Or run

    python heat_closure.py geometry OM4.zarr geometry.npz --native-static STATIC.zarr

to build true cell volumes from OM4's native bathymetry, which corrects the
store's full-thickness bottom cells (#973).

This is an experiment record. Every place the library made the plugin work
around it is marked ``# Library gap:``.
"""

import argparse
import dataclasses
import hashlib
import json
import math
from collections.abc import Sequence
from typing import Any, ClassVar, Literal, Self

import numpy as np
import torch
import xarray as xr
from pydantic import Field, model_validator

import samudra as sam
from samudra.config import SamudraConfig
from samudra.constants import CP_SW, RHO_0, is_rectilinear
from samudra.datasets import encode_times
from samudra.targets import Target
from samudra.utils.data import CanonicalSource, XarrayCanonicalReader
from samudra.variables import VariableView

RHO0_CP = RHO_0 * CP_SW  # J m^-3 K^-1, MOM6's, so heat matches hfds
SECONDS_PER_YEAR = 365.25 * 86400.0

Spread = Literal["uniform", "level_shares", "learned_level_shares"]


class HeatBudgetClosure(torch.nn.Module):
    """Set each predicted step's global heat change to the surface flux budget.

    All tensors are normalized, stacked by time into channels, as the emulator
    sees them. ``theta_channels`` are the temperature channels, top level
    first; ``flux_index`` is the surface heat flux's channel at the newest
    input step. ``volume`` is zero on land and fixes which cells are wet.

    ``spread`` says how each step's shortfall is shared: ``uniform`` (the same
    temperature change in every wet cell), ``level_shares`` (fixed shares of
    the heat per level, uniform within a level) or ``learned_level_shares``
    (a softmax of learned logits, starting at uniform).

    A checkpoint records the closure's settings and geometry, and loads only
    into the same closure. One without a closure loads only when
    ``from_unclosed_checkpoint`` is set, for a fine-tune that adds one.
    """

    theta_channels: torch.Tensor
    theta_std: torch.Tensor
    volume: torch.Tensor
    surface_area: torch.Tensor
    level_volume: torch.Tensor
    shares: torch.Tensor
    step_end: torch.Tensor
    step_seconds: torch.Tensor

    def __init__(
        self,
        *,
        theta_channels: Sequence[int],
        theta_std: np.ndarray,
        num_prognostic: int,
        flux_index: int,
        flux_mean: float,
        flux_std: float,
        volume: np.ndarray,
        surface_area: np.ndarray,
        times: np.ndarray,
        offset_zj_per_year: float,
        spread: Spread = "uniform",
        level_shares: Sequence[float] | None = None,
        from_unclosed_checkpoint: bool = False,
    ) -> None:
        super().__init__()
        n_level = len(theta_channels)
        if n_level == 0 or len(set(theta_channels)) != n_level:
            raise ValueError(f"Need distinct temperature channels: {theta_channels}")
        if np.shape(theta_std) != (n_level,) or not (np.asarray(theta_std) > 0).all():
            raise ValueError("Need one positive std per temperature level")
        if volume.shape[0] != n_level or surface_area.shape != volume.shape[1:]:
            raise ValueError(
                f"volume {volume.shape} and surface_area {surface_area.shape} don't "
                f"match {n_level} levels on one grid"
            )
        for name, field in (("volume", volume), ("surface_area", surface_area)):
            if not (np.isfinite(field).all() and (field >= 0).all()):
                raise ValueError(f"{name} must be finite and non-negative")
        level_volume = volume.reshape(n_level, -1).sum(axis=1)
        if not (level_volume > 0).all():
            raise ValueError("Every level needs some ocean volume")
        if flux_std <= 0:
            raise ValueError(f"The flux std must be positive, got {flux_std}")
        if (spread == "level_shares") != (level_shares is not None):
            raise ValueError("level_shares goes with, and only with, 'level_shares'")

        self.num_prognostic = num_prognostic
        self.flux_index = flux_index
        self.flux_mean = float(flux_mean)
        self.flux_std = float(flux_std)
        self.offset_zj_per_year = float(offset_zj_per_year)
        self.spread = spread
        self.from_unclosed_checkpoint = from_unclosed_checkpoint
        self.geometry_sha256 = hashlib.sha256(
            np.ascontiguousarray(volume, dtype=np.float64).tobytes()
            + np.ascontiguousarray(surface_area, dtype=np.float64).tobytes()
        ).hexdigest()

        def buffer(name: str, value: Any, dtype=torch.float64) -> None:
            self.register_buffer(
                name, torch.as_tensor(np.asarray(value), dtype=dtype), persistent=False
            )

        buffer("theta_channels", list(theta_channels), torch.long)
        buffer("theta_std", theta_std)
        buffer("volume", volume)
        buffer("surface_area", surface_area)
        buffer("level_volume", level_volume)
        # Each step's length, looked up by the time it ends at: the data's steps
        # are five days, except six across each leap-year boundary.
        # Library gap: a step gets the time it predicts but not its length, so
        # the plugin rebuilds step lengths from the sources' time axes.
        ends, lengths = _step_lengths(times)
        buffer("step_end", ends, torch.long)
        buffer("step_seconds", lengths)
        if level_shares is not None:
            shares = np.asarray(level_shares, dtype=np.float64)
            if shares.shape != (n_level,) or (shares < 0).any():
                raise ValueError(f"Need {n_level} non-negative level shares")
            # The shortfall left unclosed is (sum - 1) times it.
            if abs(shares.sum() - 1.0) > 1e-12:
                raise ValueError(f"Level shares must sum to 1, got {shares.sum()}")
            buffer("shares", shares)
        if spread == "learned_level_shares":
            init = torch.log(self.level_volume / self.level_volume.sum()).float()
            self.level_logits = torch.nn.Parameter(init)

    def level_shares(self) -> torch.Tensor:
        """Each level's share of the correction's heat."""
        if self.spread == "uniform":
            return self.level_volume / self.level_volume.sum()
        if self.spread == "level_shares":
            return self.shares
        return torch.softmax(self.level_logits.to(torch.float64), dim=0)

    def heat_change(self, history: torch.Tensor, states: torch.Tensor) -> torch.Tensor:
        """The step's change in global heat content (J), per batch member."""
        newest = history[:, -self.num_prognostic :]
        idx = self.theta_channels
        delta = states[:, idx].to(torch.float64) - newest[:, idx].to(torch.float64)
        # Land may hold anything, NaN included; it has no volume.
        delta = torch.where(self.volume > 0, delta, 0.0)
        per_level = (delta * self.volume).sum(dim=(-2, -1))
        return RHO0_CP * (per_level * self.theta_std).sum(dim=-1)

    def budget(self, forcing: torch.Tensor, time: torch.Tensor) -> torch.Tensor:
        """The step's heat budget (J): surface flux times the step, plus the offset."""
        flux = self.flux_mean + self.flux_std * forcing[:, self.flux_index].to(
            torch.float64
        )
        flux = torch.where(self.surface_area > 0, flux, 0.0)
        watts = (flux * self.surface_area).sum(dim=(-2, -1))
        seconds = self.seconds(time)
        offset = self.offset_zj_per_year * 1e21 / SECONDS_PER_YEAR
        return (watts + offset) * seconds

    def seconds(self, time: torch.Tensor) -> torch.Tensor:
        """The length of the step that ends at each ``time`` (int64 seconds)."""
        if time.ndim != 2 or time.shape[1] != 1:
            raise ValueError(
                f"Expected one predicted time per sample, got {time.shape}"
            )
        end = time[:, 0].to(self.step_end.device)
        at = torch.searchsorted(self.step_end, end).clamp(max=self.step_end.numel() - 1)
        if not bool((self.step_end[at] == end).all()):
            raise ValueError("A step ends at a time no data source holds")
        return self.step_seconds[at]

    def forward(
        self,
        history: torch.Tensor,
        forcing: torch.Tensor,
        states: torch.Tensor,
        time: torch.Tensor,
    ) -> torch.Tensor:
        """``states`` (one next state) with its global heat change set to the budget."""
        if states.shape[1] != self.num_prognostic:
            raise ValueError("The closure closes one output step at a time")
        if states.dtype not in (torch.float32, torch.float64):
            # Rounding a closed step to 16 bits would reopen the budget.
            raise ValueError(
                f"The closure needs float32 or float64, got {states.dtype}"
            )
        shortfall = self.budget(forcing, time) - self.heat_change(history, states)
        kelvin = (
            shortfall[:, None] * self.level_shares() / (RHO0_CP * self.level_volume)
        )
        wet = (self.volume > 0).to(torch.float64)
        normalized = (kelvin / self.theta_std)[:, :, None, None] * wet
        idx = self.theta_channels
        closed = states.clone()
        closed[:, idx] = (states[:, idx].to(torch.float64) + normalized).to(
            states.dtype
        )
        return closed

    def get_extra_state(self) -> dict[str, Any]:
        # What the budget depends on, so a checkpoint loads only into the same
        # closure. The step table is left out: eval's period differs.
        return {
            "spread": self.spread,
            "offset_zj_per_year": self.offset_zj_per_year,
            "flux_mean": self.flux_mean,
            "flux_std": self.flux_std,
            "geometry_sha256": self.geometry_sha256,
            "level_shares": (
                self.shares.tolist() if self.spread == "level_shares" else None
            ),
        }

    def set_extra_state(self, state: dict[str, Any]) -> None:
        mine = self.get_extra_state()
        differ = {
            key: (state.get(key), value)
            for key, value in mine.items()
            if not (
                math.isclose(state.get(key, math.nan), value, rel_tol=1e-9)
                if isinstance(value, float)
                else state.get(key) == value
            )
        }
        if differ:
            raise ValueError(
                "This checkpoint's heat budget closure differs from this model's "
                f"(checkpoint, model): {differ}"
            )

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs) -> None:
        # Library gap: a module can't tell a fine-tune from a resume or an eval
        # when a checkpoint loads (the trainer loads strictly either way), so
        # adding the closure to a base model needs its own flag.
        if f"{prefix}_extra_state" not in state_dict:
            if not self.from_unclosed_checkpoint:
                raise ValueError(
                    "This checkpoint was trained without a heat budget closure. To "
                    "fine-tune one from it, set model.from_unclosed_checkpoint: true"
                )
            # load_state_dict passes a copy, so the caller's dict is unchanged.
            state_dict.update(self.state_dict(prefix=prefix))
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)


def _step_lengths(times: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Each step's end time and length, both in seconds, from the splits' times.

    The splits are slices of one time axis, so a time that some split predicts
    (any but its first) has its true predecessor next to it in the union.
    """
    times = np.unique(np.asarray(times, dtype=np.int64))
    if times.size < 2:
        raise ValueError("Need at least two times to know a step's length")
    return times[1:], np.diff(times).astype(np.float64)


class HeatClosedEmulator(sam.Emulator):
    """Another emulator's network and target, with every step's heat budget closed.

    The closure acts on states, but ``predict`` returns output in the target's
    coordinates (increments, for Δ-norm). So it decodes, closes and encodes
    again; ``step`` then decodes once more.
    """

    # Library gap: there is no hook between the target's decode and the next
    # state that also sees the forcing. A Target sees no forcing, so a
    # constraint on states overrides predict and round-trips through the
    # target in float32.
    inputs: ClassVar[tuple[str, ...]] = ("time",)

    def __init__(
        self, network: torch.nn.Module, *, closure: HeatBudgetClosure, **kwargs: Any
    ) -> None:
        super().__init__(network, **kwargs)
        self.closure = closure

    def predict(self, state, forcing, ctx, **inputs):
        time = inputs.pop("time")
        output, memory = super().predict(state, forcing, ctx, **inputs)
        states = self.target.decode(state.history, output)
        closed = self.closure(state.history, forcing, states, time)
        return self.target.encode(state.history, closed), memory


@dataclasses.dataclass(frozen=True)
class Geometry:
    """What counting heat needs: each cell's ocean volume and surface ocean area."""

    volume: np.ndarray  # (level, lat, lon), m^3, zero on land
    surface_area: np.ndarray  # (lat, lon), m^2, zero on land


def store_geometry(source: CanonicalSource, levels: int) -> Geometry:
    """Volumes and areas by the store's convention: areacello × ocean_fraction × dz.

    This counts every wet bottom cell at its level's full thickness, about 10%
    too much deep water at 1° (#973); a geometry file fixes that. The fields
    come with the data, so they hold on any grid.
    """
    # Library gap: a source exposes no cell measures. They are read from the
    # xarray reader's dataset (a layout the source calls private), since
    # to_xarray_dataset drops every field with a depth axis (ocean_fraction,
    # dz), and only the Python loaders have that reader. DataLayout.dz is a
    # fixed table, not the store's dz.
    if not isinstance(source.reader, XarrayCanonicalReader):
        raise ValueError(
            "volumes: store reads areacello, ocean_fraction and dz from the store, "
            "which needs a Python loader (loading.type: cpu or gpu); with the Rust "
            "loader give a geometry file"
        )
    ds = source.reader.data
    missing = {"areacello", "ocean_fraction", "dz"} - {str(v) for v in ds.variables}
    if missing:
        raise ValueError(f"The store has no {sorted(missing)} to count heat with")
    horizontal = ds["areacello"].dims
    area = ds["areacello"].to_numpy().astype(np.float64)
    fraction = ds["ocean_fraction"].transpose("lev", *horizontal).to_numpy()
    fraction = np.nan_to_num(fraction.astype(np.float64))
    dz = ds["dz"].to_numpy().astype(np.float64)
    if dz.ndim != 1 or fraction.shape[0] < levels or dz.size < levels:
        raise ValueError(
            f"Expected one dz per level and {levels} levels of ocean_fraction"
        )
    volume = area * fraction[:levels] * dz[:levels, None, None]
    return Geometry(volume=volume, surface_area=area * fraction[0])


def load_geometry(path: str) -> Geometry:
    """A geometry written by ``python heat_closure.py geometry``."""
    with np.load(path) as f:
        return Geometry(
            volume=f["volume"].astype(np.float64),
            surface_area=f["surface_area"].astype(np.float64),
        )


@sam.register_model("heat_closed")
class HeatClosedConfig(SamudraConfig):
    """Samudra, with every predicted step's global heat budget closed."""

    offset_zj_per_year: float = Field(
        description=(
            "Added to the budget, in ZJ/yr: what the surface flux doesn't explain "
            "in the data's own heat change, geothermal heating included. Required, "
            "so that zero is a choice. It depends on the volumes."
        ),
    )
    spread: Spread = Field(
        default="uniform",
        description="How the correction is shared: uniform, level_shares, learned.",
    )
    level_shares: list[float] | None = Field(
        default=None, description="Each level's share, top down, for level_shares."
    )
    volumes: str = Field(
        default="store",
        description=(
            "'store' for areacello x ocean_fraction x dz from the data store (Python "
            "loader only), or a .npz from `python heat_closure.py geometry`, as an "
            "absolute path or relative to the working directory."
        ),
    )
    temperature_variable: str = "thetao"
    flux_variable: str = "hfds"
    from_unclosed_checkpoint: bool = Field(
        default=False,
        description="Let a checkpoint without a closure load: for a fine-tune.",
    )

    @model_validator(mode="after")
    def _check_shares(self) -> Self:
        if (self.spread == "level_shares") != (self.level_shares is not None):
            raise ValueError("level_shares goes with, and only with, 'level_shares'")
        return self

    def build_emulator(
        self, network: torch.nn.Module, *, data: sam.OceanData, target: Target
    ) -> HeatClosedEmulator:
        # Library gap: Emulator.for_data can't pass a subclass's own settings
        # (the closure) until #1185, so this repeats what it reads from data.
        target.check_land(data)
        return HeatClosedEmulator(
            network,
            closure=self.build_closure(data),
            out_channels=data.out_channels,
            input_steps=data.input_steps,
            output_steps=data.output_steps,
            target=target,
            precision=self.precision,
        )

    def build_closure(self, data: sam.OceanData) -> HeatBudgetClosure:
        """The closure for ``data``'s channels, statistics and grid."""
        if list(data.strides) != [1] or data.output_steps != 1:
            raise ValueError(
                "The closure budgets one data step per call: it needs strides [1] "
                f"and one output step, got {list(data.strides)} and "
                f"{data.output_steps}"
            )
        if len(data.train_sources) != 1:
            raise ValueError("The closure counts heat on one training source's grid")
        source = data.primary_source
        names = list(data.layout.prognostic_var_names)
        view = VariableView.of(names, steps=1)
        levels = view.levels_of(self.temperature_variable)
        if sorted(levels) != list(range(len(levels))):
            raise ValueError(
                f"Need every level of {self.temperature_variable!r} from the surface "
                f"down among the prognostic channels, got levels {sorted(levels)}"
            )
        channels = [
            view.index(self.temperature_variable, depth_level=k)
            for k in range(len(levels))
        ]
        boundary = list(data.layout.boundary_var_names)
        if self.flux_variable not in boundary:
            raise ValueError(f"{self.flux_variable!r} isn't a boundary channel")
        flux = source.statistics([self.flux_variable])

        geometry = (
            store_geometry(source, len(channels))
            if self.volumes == "store"
            # Library gap: build gets no experiment paths, so a geometry file
            # can't resolve against experiment.data_root.
            else load_geometry(self.volumes)
        )
        wet = source.masks.prognostic[channels].numpy().astype(bool)
        if geometry.volume.shape != wet.shape:
            raise ValueError(
                f"The geometry's volumes are {geometry.volume.shape}; the source's "
                f"temperature levels are {wet.shape}"
            )
        volume = np.where(wet, geometry.volume, 0.0)
        surface_area = np.where(wet[0], geometry.surface_area, 0.0)
        if (dry := int((wet & ~(volume > 0)).sum())) or not (
            surface_area[wet[0]] > 0
        ).all():
            raise ValueError(
                f"{dry} cells the source marks wet hold no water in the geometry: "
                "build the geometry from this store"
            )
        sources = [*data.bundle.train_sources, *data.bundle.val_sources]
        if data.bundle.inference_source is not None:
            sources.append(data.bundle.inference_source)
        times = np.concatenate([encode_times(s.time.values).numpy() for s in sources])
        return HeatBudgetClosure(
            theta_channels=channels,
            theta_std=np.asarray(source.statistics([names[c] for c in channels]).std),
            num_prognostic=len(names),
            flux_index=(data.input_steps - 1) * len(boundary)
            + boundary.index(self.flux_variable),
            flux_mean=float(flux.mean[0]),
            flux_std=float(flux.std[0]),
            volume=volume,
            surface_area=surface_area,
            times=times,
            offset_zj_per_year=self.offset_zj_per_year,
            spread=self.spread,
            level_shares=self.level_shares,
            from_unclosed_checkpoint=self.from_unclosed_checkpoint,
        )


def build_geometry(store: xr.Dataset, native_static: xr.Dataset) -> Geometry:
    """True volumes for a store, from OM4's native bathymetry.

    Each native wet cell is binned into the store cell holding its centre and
    adds area × clip(deptho − top, 0, dz) to each level. A store-wet cell that
    receives no native centre keeps the store's volume. Areas are the store's
    areacello × ocean_fraction at the surface.
    """
    if store.attrs.get("grid_type") is None or not is_rectilinear(
        store.attrs["grid_type"]
    ):
        raise ValueError("Binning by 1-D cell edges needs a rectilinear store")
    dz = store.dz.to_numpy().astype(np.float64)
    top = np.concatenate([[0.0], np.cumsum(dz)[:-1]])
    area = store.areacello.to_numpy().astype(np.float64)
    fraction = np.nan_to_num(store.ocean_fraction.to_numpy().astype(np.float64))
    mask = np.stack(
        [store[f"mask_{k}"].to_numpy().astype(bool) for k in range(dz.size)]
    )
    stored = np.where(mask, area * fraction * dz[:, None, None], 0.0)
    lat_e = store.lat_b.to_numpy()[:, 0].astype(np.float64)
    lon_e = store.lon_b.to_numpy()[0, :].astype(np.float64)
    a_n = native_static.areacello.to_numpy().astype(np.float64)
    wet_n = native_static.wet.to_numpy().astype(np.float64)
    depth = np.nan_to_num(native_static.deptho.to_numpy().astype(np.float64))
    lat_n = native_static.geolat.to_numpy().astype(np.float64)
    lon_n = np.mod(native_static.geolon.to_numpy() - lon_e[0], 360.0) + lon_e[0]
    ok = (wet_n > 0) & (depth > 0) & np.isfinite(a_n)
    if lat_n[ok].min() < lat_e[0] or lat_n[ok].max() > lat_e[-1]:
        raise ValueError("Some native wet cells lie outside the store's latitudes")
    ny, nx = area.shape
    iy = np.clip(np.searchsorted(lat_e, lat_n[ok], side="right") - 1, 0, ny - 1)
    ix = np.clip(np.searchsorted(lon_e, lon_n[ok], side="right") - 1, 0, nx - 1)
    binned = np.zeros((dz.size, ny, nx))
    for k in range(dz.size):
        np.add.at(
            binned[k],
            (iy, ix),
            (a_n * wet_n)[ok] * np.clip(depth[ok] - top[k], 0, dz[k]),
        )
    if (outside := binned[~mask].sum()) > 1e-6 * binned.sum():
        raise ValueError(
            f"{outside:.3e} m^3 of native water is in cells the store marks dry"
        )
    volume = np.where(mask & (binned == 0), stored, np.where(mask, binned, 0.0))
    return Geometry(
        volume=volume, surface_area=np.where(mask[0], area * fraction[0], 0.0)
    )


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    geo = sub.add_parser("geometry", help="write true cell volumes to a .npz")
    geo.add_argument("store", help="a Samudra store, e.g. .../om4_onedeg/OM4.zarr")
    geo.add_argument("out", help="the .npz to write")
    geo.add_argument("--native-static", required=True, help="OM4's ocean_static store")
    args = parser.parse_args(argv)
    store = xr.open_zarr(args.store)
    geometry = build_geometry(store, xr.open_zarr(args.native_static))
    np.savez_compressed(args.out, **dataclasses.asdict(geometry))
    stored = (store.areacello * store.ocean_fraction * store.dz).where(
        store.ocean_fraction > 0
    )
    print(
        json.dumps(
            {
                "true_volume_m3": float(geometry.volume.sum()),
                "store_volume_m3": float(stored.sum()),
            }
        )
    )


if __name__ == "__main__":
    main()
