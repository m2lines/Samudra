# SPDX-FileCopyrightText: 2026 Samudra Authors
#
# SPDX-License-Identifier: Apache-2.0

"""woof-ocean as a teacher solver.

woof-ocean (https://github.com/recastsystems/woof-ocean) is an experimental
hydrostatic, Boussinesq ocean and sea-ice model in CUDA, float64, called from
Python through CuPy. Its physics differ from OM4's: it has no momentum
advection, terrain-following levels, simplified K-profile mixing, and land
north of 82 N. It is meant here as a *residual* teacher (see
`samudra.teacher.residual`), where only its response to a perturbation is used.

The adapter runs one woof-ocean model built from an ocean-only real-Earth case
(`gpuwm-ocean init --ocean-only`) on one GPU. Each `advance`:

1. maps the emulator state to woof-ocean's grid (`WoofGridMapping`) and
   writes it over the case's start, keeping the case's sea ice;
2. steps the ocean through the coupling interface, with OM4's wind stress,
   heat flux, and freshwater flux as the open-water fluxes and woof-ocean's
   stand-in air for the sea ice. The input, a mean over window k, stands for
   the middle of that window, so the solver first runs half a step with window
   k's forcing to the start of window k + 1, then a full step with window
   k + 1's forcing, averaging the state over that step;
3. maps the change from the start to that time mean back to the emulator
   grid, and adds it to the input state. Mapping the change rather
   than the state keeps the mapping's smoothing out of everything but the
   solver's own tendency (`samudra.teacher.woof_grid`).

Assumptions to revisit:

* The emulator's input is a time mean but starts the solver as a snapshot.
  The solver adjusts to it, and the adjustment is part of its output.
* Sea ice comes from the case's start date, whatever the date of the state.
  Under it, woof-ocean adds its own ice-ocean heat and freshwater fluxes to
  OM4's, which already include them.
* River runoff is off: OM4's `wfo` already includes it.
* woof-ocean's `T` is treated as potential temperature, like OM4's `thetao`.

woof-ocean runs on Linux x86-64 and Windows x86-64 with an NVIDIA GPU. Install
it with `pip install "recast-woof-ocean[gpu-cu13]==0.1.2"`.
"""

from __future__ import annotations

import importlib.metadata
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from samudra.teacher.protocol import TeacherDiverged
from samudra.teacher.state import EmulatorGrid, OceanState, SurfaceForcing, ValidMask
from samudra.teacher.woof_grid import WoofGridMapping, WoofOceanFields

# The adapter calls two of woof-ocean's private helpers (`CoupledOceanIce._remap`
# and `.a2o`) to put the stand-in air on the ocean grid, so it accepts only the
# release it was written against.
WOOF_OCEAN_VERSION = "0.1.2"
SECONDS_PER_DAY = 86400.0
_OCEAN_FIELDS = ("T", "S", "u", "v", "eta", "ubt", "vbt")


def _import_woof_ocean() -> Any:
    try:
        import gpuwm_ocean
    except ImportError as exc:
        raise ImportError(
            "The woof-ocean teacher needs woof-ocean "
            f'(pip install "recast-woof-ocean[gpu-cu13]=={WOOF_OCEAN_VERSION}"), '
            "which runs on Linux x86-64 or Windows x86-64 with an NVIDIA GPU"
        ) from exc
    installed = importlib.metadata.version("recast-woof-ocean")
    if installed != WOOF_OCEAN_VERSION:
        raise ImportError(
            f"The woof-ocean teacher was written against woof-ocean "
            f"{WOOF_OCEAN_VERSION}; {installed} is installed"
        )
    return gpuwm_ocean


@dataclass(frozen=True)
class AdvanceTiming:
    """Wall-clock seconds of the last `advance`, split by phase."""

    to_solver: float
    solver: float
    from_solver: float


class WoofOceanTeacher:
    """A `TeacherSolver` backed by one woof-ocean model on the current GPU.

    woof-ocean takes `hfds` as a prescribed flux, so on its own it does not
    damp an SST anomaly the way a bulk formula would. With
    `heat_flux_feedback` (W m-2 K-1) above 0, both windows' `hfds` is lowered
    by the feedback times the start state's SST anomaly against the first
    window's `reference_sst`, held fixed over the advance (a mixed layer's
    damping time, months, is far longer than an advance).
    """

    def __init__(
        self,
        case_dir: str | Path,
        grid: EmulatorGrid,
        *,
        step_days: float = 5.0,
        heat_flux_feedback: float = 0.0,
    ):
        if heat_flux_feedback < 0:
            raise ValueError(
                f"heat_flux_feedback must be non-negative, got {heat_flux_feedback}"
            )
        _import_woof_ocean()
        from gpuwm_ocean.coupling import OceanCoupler, air_cells
        from gpuwm_ocean.model import CoupledOceanIce

        case_dir = Path(case_dir)
        if not (case_dir / "grid.bin").exists():
            raise FileNotFoundError(
                f"{case_dir} is not a woof-ocean case (no grid.bin); build one with "
                "`gpuwm-ocean init --ocean-only --res 1 --date YYYY-MM-DD --out DIR`"
            )
        self._grid = grid
        self._feedback = heat_flux_feedback
        # runoff=None: a case built with rivers would add them to `wfo`'s.
        self._model = CoupledOceanIce.real(case_dir, air="standin", runoff=None)
        self._cp = self._model.cp
        steps = step_days * SECONDS_PER_DAY / self._model.dt
        if not np.isclose(steps, round(steps)) or round(steps) % 2:
            raise ValueError(
                f"A {step_days}-day step is not an even number of woof-ocean "
                f"steps of {self._model.dt} s"
            )
        self._steps = int(round(steps))
        self.mapping = WoofGridMapping(self._model.grid, grid)
        woof = self._model.grid
        lat2, lon2 = np.meshgrid(woof["lat_t"], woof["lon_t"], indexing="ij")
        # The coupler's "atmosphere" is woof-ocean's own ocean cells, so its
        # remap is close to the identity and all regridding stays in `mapping`.
        self._coupler = OceanCoupler(
            self._model,
            air_cells(lat2, lon2, woof["area_t"], name="samudra-teacher"),
            cache_dir=case_dir / "remap",
        )
        self._template = self._model.initial_state()
        self.last_timing: AdvanceTiming | None = None

    @property
    def grid(self) -> EmulatorGrid:
        return self._grid

    @property
    def valid(self) -> ValidMask:
        return self.mapping.valid

    @property
    def steps_per_advance(self) -> int:
        """Solver steps per `advance`: half an emulator step, then a full one."""
        return self._steps + self._steps // 2

    def config(self) -> dict:
        """woof-ocean's own description of the model, for provenance."""
        return {
            "woof_ocean_version": WOOF_OCEAN_VERSION,
            "heat_flux_feedback_w_m2_k": self._feedback,
            **self._model.config(),
        }

    def round_trip(self, field: OceanState) -> OceanState:
        """`field` mapped to woof-ocean's grid and back, without stepping.

        Applied to a data increment, its difference from the increment is the
        part of a change the mapping cannot carry.
        """
        fields, offset = self.mapping.to_woof(field)
        return self.mapping.from_woof(fields, offset)

    def advance(
        self,
        state: OceanState,
        forcing: SurfaceForcing,
        next_forcing: SurfaceForcing,
    ) -> OceanState:
        cp = self._cp
        t0 = time.perf_counter()
        if self._feedback:
            anomaly = forcing.sst_anomaly(state)
            forcing = forcing.with_heat_flux_feedback(anomaly, self._feedback)
            next_forcing = next_forcing.with_heat_flux_feedback(anomaly, self._feedback)
        fields, _ = self.mapping.to_woof(state)
        start = self._start_state(fields)
        current = self._coupler_forcing(forcing)
        following = self._coupler_forcing(next_forcing)
        t1 = time.perf_counter()

        half = self._steps // 2
        middle, _ = self._coupler.run(start, lambda _i, _s: current, half)
        sums = {k: cp.zeros_like(start["ocean"][k]) for k in _OCEAN_FIELDS}

        def accumulate(_step: int, now: dict, _exports: dict) -> None:
            for k in _OCEAN_FIELDS:
                sums[k] += now["ocean"][k]

        self._coupler.run(
            middle, lambda _i, _s: following, self._steps, every=accumulate
        )
        # `.get()` copies to the host, so it waits for the GPU to finish.
        means = {k: (v / self._steps).get() for k, v in sums.items()}
        t2 = time.perf_counter()

        wet = self.mapping.wet
        for k, mean in means.items():
            if not np.isfinite(mean[..., wet]).all():
                raise TeacherDiverged(
                    f"woof-ocean's mean {k} is not finite on wet cells"
                )

        increment = self.mapping.increment_from_woof(fields, WoofOceanFields(**means))
        out = state + increment  # NaN outside `valid`, where the increment is
        for name, array in out.fields().items():
            if not np.isfinite(array[self.valid.for_field(name)]).all():
                raise TeacherDiverged(
                    f"woof-ocean produced non-finite {name} on valid cells"
                )
        self.last_timing = AdvanceTiming(t1 - t0, t2 - t1, time.perf_counter() - t2)
        return out

    def _start_state(self, fields: WoofOceanFields) -> dict:
        cp = self._cp
        start = self._model.copy_state(self._template)
        for k in _OCEAN_FIELDS:
            start["ocean"][k] = cp.asarray(
                np.ascontiguousarray(getattr(fields, k), dtype=np.float64)
            )
        # `hbl` is diagnosed every step; woof-ocean starts it at 20 m.
        start["ocean"]["hbl"] = cp.asarray(20.0 * self.mapping.wet.astype(np.float64))
        return start

    def _coupler_forcing(self, emulator_forcing: SurfaceForcing) -> tuple[dict, dict]:
        """Coupler imports and open-water fluxes for one emulator window."""
        forcing = self.mapping.forcing_to_woof(emulator_forcing)
        day_of_year = emulator_forcing.day_of_year
        cp, model = self._cp, self._model
        ny, nx = model.ny, model.nx

        def cells(a: np.ndarray) -> Any:
            return cp.asarray(np.ascontiguousarray(a, dtype=np.float64).reshape(-1))

        # The stand-in air drives only the sea ice: the open-water fluxes below
        # replace the bulk formula's over open water.
        air = model.standin_air(day_of_year)
        imports = {
            k: model._remap(cp.asarray(v), model.a2o, ny * nx, (ny, nx)).reshape(-1)
            for k, v in air.items()
        }
        zeros = np.zeros((ny, nx))
        open_water = {
            "tau_x": cells(forcing.tau_x),
            "tau_y": cells(forcing.tau_y),
            "q_sw_net": cells(zeros),
            "q_ns_net": cells(forcing.q_ns_net),
            "fw_net": cells(forcing.fw_net),
            # Used only in the coupler's exports, which the teacher ignores.
            "sh_up": cells(zeros),
            "lh_up": cells(zeros),
        }
        return imports, open_water
