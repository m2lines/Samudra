# SPDX-FileCopyrightText: 2026 Samudra Authors
#
# SPDX-License-Identifier: Apache-2.0

"""OM4 trajectories in physical units, read from a processed release.

`OM4Trajectory` reads one time step at a time from a processed OM4 store
(`docs/data.md`), such as
`https://nyu1.osn.mghpcc.org/m2lines-pubs/Samudra/v2026-09/om4_onedeg/OM4.zarr`,
and returns the teacher package's containers. It reads the depth-flattened
channels (`thetao_0` ... `thetao_18`) and stacks them by level.
"""

from __future__ import annotations

from typing import Protocol

import numpy as np
import pandas as pd
import xarray as xr

from samudra.teacher.state import (
    SURFACE_FIELDS,
    VOLUME_FIELDS,
    EmulatorGrid,
    OceanState,
    SurfaceForcing,
)


class Trajectory(Protocol):
    """A sequence of emulator states with the forcing over each one's window."""

    @property
    def grid(self) -> EmulatorGrid: ...

    def __len__(self) -> int: ...

    def state(self, index: int) -> OceanState: ...

    def forcing(self, index: int) -> SurfaceForcing: ...


class OM4Trajectory:
    """A processed OM4 store as a `Trajectory`.

    `forcing(k)` is the forcing over window k: OM4's 5-day means of the
    boundary fields at time k, with the top level of `thetao` at k as the SST
    the heat flux was computed for. A teacher stepping from state k to state k + 1
    takes `forcing(k)` and `forcing(k + 1)`. The emulator itself sees only
    `forcing(k)` for that step.
    """

    def __init__(self, dataset: xr.Dataset, *, use_wfo: bool = True):
        grid_type = dataset.attrs.get("grid_type")
        if grid_type is None:
            raise ValueError("The dataset has no grid_type attribute")
        n_lev = dataset.sizes["lev"]
        wet = np.stack([dataset[f"mask_{k}"].values.astype(bool) for k in range(n_lev)])
        self._grid = EmulatorGrid(
            lat=np.asarray(dataset["lat"].values, dtype=np.float64),
            lon=np.asarray(dataset["lon"].values, dtype=np.float64),
            lev=np.asarray(dataset["lev"].values, dtype=np.float64),
            dz=np.asarray(dataset["dz"].values, dtype=np.float64),
            area=np.asarray(dataset["areacello"].values, dtype=np.float64),
            wet=wet,
            grid_type=grid_type,
        )
        if use_wfo and "wfo" not in dataset:
            raise ValueError("use_wfo is set but the dataset has no wfo")
        self._dataset = dataset
        self._use_wfo = use_wfo
        self._n_lev = n_lev

    @classmethod
    def open(cls, path: str, *, use_wfo: bool = True) -> OM4Trajectory:
        return cls(xr.open_zarr(path), use_wfo=use_wfo)

    @property
    def grid(self) -> EmulatorGrid:
        return self._grid

    def __len__(self) -> int:
        return self._dataset.sizes["time"]

    def state(self, index: int) -> OceanState:
        self._check_index(index)
        names = [f"{v}_{k}" for v in VOLUME_FIELDS for k in range(self._n_lev)]
        step = self._dataset[[*names, *SURFACE_FIELDS]].isel(time=index).load()
        wet = self._grid.wet
        fields = {}
        for v in VOLUME_FIELDS:
            stacked = np.stack(
                [step[f"{v}_{k}"].values for k in range(self._n_lev)]
            ).astype(np.float64)
            fields[v] = self._on_wet(stacked, wet, f"{v} at index {index}")
        fields["zos"] = self._on_wet(
            step["zos"].values.astype(np.float64), wet[0], f"zos at index {index}"
        )
        return OceanState(**fields)

    def forcing(self, index: int) -> SurfaceForcing:
        self._check_index(index)
        names = ["tauuo", "tauvo", "hfds", *(["wfo"] if self._use_wfo else [])]
        step = self._dataset[[*names, "thetao_0"]].isel(time=index).load()
        wet0 = self._grid.wet[0]
        arrays = {
            n: self._on_wet(step[n].values.astype(np.float64), wet0, f"{n} at {index}")
            for n in [*names, "thetao_0"]
        }
        return SurfaceForcing(
            tauuo=arrays["tauuo"],
            tauvo=arrays["tauvo"],
            hfds=arrays["hfds"],
            wfo=arrays.get("wfo"),
            day_of_year=self.day_of_year(index),
            reference_sst=arrays["thetao_0"],
        )

    def increment_rms(self, path: str) -> dict[str, np.ndarray]:
        """Each field's typical one-step change by level, from an increment RMS store.

        `path` is the store beside the data (`OM4_increment_rms.zarr`), the
        scale of the Delta-norm loss. Volume fields get shape `(lev,)`, `zos` `(1,)`.
        """
        stats = xr.open_zarr(path)
        out = {
            v: np.array([float(stats[f"{v}_{k}"]) for k in range(self._n_lev)])
            for v in VOLUME_FIELDS
        }
        out.update({v: np.array([float(stats[v])]) for v in SURFACE_FIELDS})
        for name, q in out.items():
            if not (np.isfinite(q).all() and (q > 0).all()):
                raise ValueError(f"{path}: {name}'s increment RMS is not positive")
        return out

    def day_of_year(self, index: int) -> float:
        """The 1-based, fractional day of year of the time label at `index`."""
        t = self._dataset["time"].values[index]
        if hasattr(t, "dayofyr"):  # cftime
            return t.dayofyr + (t.hour + t.minute / 60.0) / 24.0
        ts = pd.Timestamp(t)
        return ts.dayofyear + (ts.hour + ts.minute / 60.0) / 24.0

    def _check_index(self, index: int) -> None:
        if not 0 <= index < len(self):
            raise IndexError(
                f"Index {index} is outside the trajectory's {len(self)} steps"
            )

    @staticmethod
    def _on_wet(values: np.ndarray, wet: np.ndarray, what: str) -> np.ndarray:
        if not np.isfinite(values[wet]).all():
            raise ValueError(f"{what} is not finite on every wet cell")
        return np.where(wet, values, np.nan)
