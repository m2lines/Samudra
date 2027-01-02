# SPDX-FileCopyrightText: 2026 Samudra Authors
#
# SPDX-License-Identifier: Apache-2.0

"""Phase 0 probe: is a teacher solver useful before any training?

The probe runs a `TeacherSolver` from states of a data `Trajectory` and scores
it against the trajectory itself. No emulator is involved. For each start
index k it records:

* `mapping_loss`: for teachers with a `round_trip` method, the RMS of the
  part of the data's own change u_{k+1} - u_k lost in mapping it to the
  solver's grid and back, over the RMS of the change. A teacher maps its
  increment one way only, so this overstates what it loses; it shows how much
  of a real change the mapping smooths away.
* `one_step`: the solver's step S(u_k) against the data's u_{k+1}, next to
  persistence (u_k).
* `change_ratio`: the RMS of the solver's change over the step over the RMS
  of the data's. A perfect solver gives 1. Values far above 1 mean the solver
  is adjusting to the start rather than evolving it.
* `pair`: the test of the residual target with a known answer. For j = k + lag
  the data's u_j stands in for a perturbed state û_k. The residual target
  u_{k+1} + S(u_j) - S(u_k) predicts u_{j+1}, and is compared with error
  persistence u_{k+1} + (u_j - u_k), the unperturbed reference u_{k+1}, and the
  solver alone S(u_j). If the residual target does not beat error persistence,
  the solver's sensitivity adds nothing.

  Because S(u_j) is driven by the forcing of windows j and j + 1 and S(u_k) by
  that of k and k + 1, the residual's correction mixes the solver's response to
  the state with its response to the forcing:
  S_j(u_j) - S_k(u_k) = [S_j(u_j) - S_j(u_k)] + [S_j(u_k) - S_k(u_k)]. A trained
  emulator already sees the forcing, so the control also scores the forcing
  term alone (`forcing_only`, u_{k+1} plus that term) and error persistence
  plus it (`forcing_corrected_persistence`). The residual target beats the
  latter only if the solver's response to the state beats persisting the
  state difference.
* `nonlinearity`: with δ = u_{k+lag} - u_k and the forcing of windows k and
  k + 1, the departure of S(u_k + εδ) - S(u_k) from ε [S(u_k + δ) - S(u_k)], relative
  to the latter. Near 0 means the solver's response is linear at that scale.
* `timing`: wall-clock seconds per solver step.

Scores are RMS differences over the teacher's valid cells within
`max_abs_lat` of the equator, weighted by cell area (and layer thickness for
`column`), at two depths: the top level (`surface`) and the full column.
Given each channel's increment RMS q (the Delta-norm loss's scale), they are
also reported in units of q: per level (`level_<l>`), and as
`increment_units`, the RMS over a field's levels with each level weighted
equally, as the Delta-norm loss weights channels. Variable `all` pools every
channel the same way.

The solver steps from u_k with the forcing of windows k and k + 1. The pair
test is not the training case exactly: in training, û_k and u_k share that
forcing, but here S(u_j) is driven by windows j and j + 1, because that is what
produced the known answer u_{j+1}.

Run it with `python -m samudra.teacher.probe --case CASE_DIR --out OUT_DIR`.
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from collections.abc import Iterable
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from samudra.teacher.om4 import OM4Trajectory, Trajectory
from samudra.teacher.protocol import TeacherSolver
from samudra.teacher.residual import residual_teacher_target
from samudra.teacher.state import (
    STATE_FIELDS,
    SURFACE_FIELDS,
    EmulatorGrid,
    OceanState,
    ValidMask,
)

logger = logging.getLogger(__name__)

DEFAULT_DATA = (
    "https://nyu1.osn.mghpcc.org/m2lines-pubs/Samudra/v2026-09/om4_onedeg/OM4.zarr"
)
# Index of the first 2014 step in the v2026-09 OM4 record (73 steps a year
# from 1958), and twelve starts through that year.
_FIRST_2014 = (2014 - 1958) * 73
DEFAULT_START_INDICES = tuple(_FIRST_2014 + 6 * i for i in range(12))


@dataclass(frozen=True)
class ProbeConfig:
    start_indices: tuple[int, ...] = DEFAULT_START_INDICES
    pair_lags: tuple[int, ...] = (1, 73)
    linearity_lag: int = 1
    linearity_scales: tuple[float, ...] = (0.25, 0.5)
    max_abs_lat: float = 60.0

    def __post_init__(self) -> None:
        if not self.start_indices:
            raise ValueError("start_indices is empty")
        if any(lag < 1 for lag in (*self.pair_lags, self.linearity_lag)):
            raise ValueError("Lags must be at least 1")
        if any(not 0.0 < s < 1.0 for s in self.linearity_scales):
            raise ValueError("linearity_scales must lie in (0, 1)")
        if not 0.0 < self.max_abs_lat <= 90.0:
            raise ValueError("max_abs_lat must lie in (0, 90]")

    def furthest_index(self) -> int:
        """The largest trajectory index the probe reads."""
        lag = max((*self.pair_lags, self.linearity_lag))
        return max(self.start_indices) + lag + 1


def weighted_rms(
    diff: OceanState,
    grid: EmulatorGrid,
    mask: ValidMask,
    increment_rms: dict[str, np.ndarray] | None = None,
) -> Iterable[tuple[str, str, float]]:
    """(variable, depth, RMS) for each field, at the surface and over the column.

    With `increment_rms` (each field's q by level), also each level's RMS in
    units of q, and their equal-weight RMS per field and over all channels.
    """
    channel_ms = []
    for name in STATE_FIELDS:
        a = getattr(diff, name)
        if name in SURFACE_FIELDS:
            yield name, "surface", _rms(a, grid.area, mask.surface)
            levels = [(a, mask.surface)]
        else:
            yield name, "surface", _rms(a[0], grid.area, mask.volume[0])
            weights = grid.area[None] * grid.dz[:, None, None]
            yield name, "column", _rms(a, weights, mask.volume)
            levels = list(zip(a, mask.volume, strict=True))
        if increment_rms is None:
            continue
        q = increment_rms[name]
        if len(q) != len(levels):
            raise ValueError(
                f"{name} has {len(levels)} levels, its increment RMS {len(q)}"
            )
        field_ms = []
        for level, ((values, level_mask), q_level) in enumerate(zip(levels, q)):
            if not level_mask.any():
                continue
            rms = _rms(values / q_level, grid.area, level_mask)
            if name not in SURFACE_FIELDS:
                yield name, f"level_{level}", rms
            field_ms.append(rms**2)
        yield name, "increment_units", float(np.sqrt(np.mean(field_ms)))
        channel_ms.extend(field_ms)
    if increment_rms is not None:
        yield "all", "increment_units", float(np.sqrt(np.mean(channel_ms)))


def _rms(values: np.ndarray, weights: np.ndarray, mask: np.ndarray) -> float:
    if not np.isfinite(values[mask]).all():
        raise ValueError("A scored field is not finite on every scored cell")
    total = weights[mask].sum()
    if total == 0:
        return float("nan")
    return float(np.sqrt((weights[mask] * values[mask] ** 2).sum() / total))


@dataclass
class Probe:
    teacher: TeacherSolver
    trajectory: Trajectory
    config: ProbeConfig
    increment_rms: dict[str, np.ndarray] | None = None
    records: list[dict] = field(default_factory=list, init=False)
    mask: ValidMask = field(init=False)
    _steps: dict[int, OceanState] = field(default_factory=dict, init=False, repr=False)

    def __post_init__(self) -> None:
        if self.teacher.grid.shape != self.trajectory.grid.shape:
            raise ValueError(
                f"Teacher grid {self.teacher.grid.shape} differs from trajectory "
                f"grid {self.trajectory.grid.shape}"
            )
        if self.config.furthest_index() >= len(self.trajectory):
            raise ValueError(
                f"The probe reads index {self.config.furthest_index()}, beyond the "
                f"trajectory's {len(self.trajectory)} steps"
            )
        lat = self.trajectory.grid.lat
        band = np.abs(lat) <= self.config.max_abs_lat
        self.mask = self.teacher.valid & ValidMask(
            np.broadcast_to(band[None], self.trajectory.grid.shape).copy(), band
        )

    def run(self) -> pd.DataFrame:
        for k in self.config.start_indices:
            logger.info("Probe start index %d", k)
            self._probe_start(k)
        return pd.DataFrame.from_records(self.records)

    # -- experiments ------------------------------------------------------------

    def _probe_start(self, k: int) -> None:
        u = self.trajectory.state
        u_k, u_next = u(k), u(k + 1)
        change = u_next - u_k
        if hasattr(self.teacher, "round_trip"):
            lost = self.teacher.round_trip(change) - change
            self._ratio("mapping_loss", k, "mapping", lost, change)

        s_k = self._teacher_step(k)
        self._score("one_step", k, "teacher", s_k - u_next)
        self._score("one_step", k, "persistence", u_k - u_next)
        self._ratio("change_ratio", k, "teacher", s_k - u_k, change)

        for lag in self.config.pair_lags:
            j = k + lag
            u_j, truth = u(j), u(j + 1)
            s_j = self._teacher_step(j)
            # u_k driven by window j's forcing: separates the forcing response.
            s_k_forced_j = self._advance(u_k, j)
            valid = self.teacher.valid
            forcing_only = residual_teacher_target(u_next, s_k_forced_j, s_k, valid)
            persistence = u_next + (u_j - u_k)
            predictions = {
                "residual_teacher": residual_teacher_target(u_next, s_j, s_k, valid),
                "error_persistence": persistence,
                "forcing_only": forcing_only,
                "forcing_corrected_persistence": forcing_only + (u_j - u_k),
                "reference": u_next,
                "teacher": s_j,
            }
            for method, prediction in predictions.items():
                self._score("pair", k, method, prediction - truth, lag=lag)

        lag = self.config.linearity_lag
        delta = u(k + lag) - u_k
        full = self._advance(u_k + delta, k) - s_k
        for scale in self.config.linearity_scales:
            response = self._advance(u_k + delta.scale(scale), k) - s_k
            self._ratio(
                "nonlinearity",
                k,
                "teacher",
                response - full.scale(scale),
                full.scale(scale),
                lag=lag,
                scale=scale,
            )

    def _teacher_step(self, k: int) -> OceanState:
        """S(u_k): the solver's mean over window k + 1."""
        if k not in self._steps:
            self._steps[k] = self._advance(self.trajectory.state(k), k)
        return self._steps[k]

    def _advance(self, state: OceanState, k: int) -> OceanState:
        """The solver from `state`, driven by the forcing of windows k and k + 1."""
        forcing, following = self.trajectory.forcing(k), self.trajectory.forcing(k + 1)
        t0 = time.perf_counter()
        out = self.teacher.advance(state, forcing, following)
        self.records.append(
            _record("timing", None, "advance", "seconds", "", time.perf_counter() - t0)
        )
        return out

    # -- scoring ----------------------------------------------------------------

    def _score(self, experiment, k, method, error: OceanState, **extra) -> None:
        grid = self.trajectory.grid
        scored = weighted_rms(error, grid, self.mask, self.increment_rms)
        for variable, depth, value in scored:
            self.records.append(
                _record(experiment, k, method, variable, depth, value, **extra)
            )

    def _ratio(self, experiment, k, method, numerator, denominator, **extra) -> None:
        grid = self.trajectory.grid
        num = weighted_rms(numerator, grid, self.mask, self.increment_rms)
        den = weighted_rms(denominator, grid, self.mask, self.increment_rms)
        for (variable, depth, a), (_, _, b) in zip(num, den, strict=True):
            value = a / b if b > 0 else float("nan")
            self.records.append(
                _record(experiment, k, method, variable, depth, value, **extra)
            )


def _record(
    experiment, k, method, variable, depth, value, lag=None, scale=None
) -> dict:
    return {
        "experiment": experiment,
        "start_index": k,
        "lag": lag,
        "scale": scale,
        "method": method,
        "variable": variable,
        "depth": depth,
        "value": value,
    }


def summarize(records: pd.DataFrame) -> pd.DataFrame:
    """Mean and spread of each score over start indices."""
    keys = ["experiment", "lag", "scale", "method", "variable", "depth"]
    return (
        records.groupby(keys, dropna=False)["value"]
        .agg(["mean", "std", "count"])
        .reset_index()
    )


def pair_verdict(records: pd.DataFrame) -> pd.DataFrame:
    """For each lag, variable and depth: residual-target RMSE over each baseline's.

    Below 1 means the residual target is closer to the known answer.
    """
    pair = records[records["experiment"] == "pair"]
    table = pair.pivot_table(
        index=["lag", "variable", "depth"], columns="method", values="value"
    )
    return pd.DataFrame(
        {
            "residual_over_error_persistence": table["residual_teacher"]
            / table["error_persistence"],
            "residual_over_reference": table["residual_teacher"] / table["reference"],
            "residual_over_forcing_corrected_persistence": table["residual_teacher"]
            / table["forcing_corrected_persistence"],
        }
    ).reset_index()


# -- command line -------------------------------------------------------------


def _ints(text: str) -> tuple[int, ...]:
    return tuple(int(x) for x in text.split(","))


def _beside(data: str, name: str) -> str:
    stem = data.rstrip("/")
    if not stem.endswith("/OM4.zarr"):
        raise ValueError(f"Pass --increment-rms: {data} is not named OM4.zarr")
    return stem[: -len("OM4.zarr")] + name


def _floats(text: str) -> tuple[float, ...]:
    return tuple(float(x) for x in text.split(","))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="python -m samudra.teacher.probe",
        description="Score woof-ocean as a teacher solver against OM4, without training.",
    )
    parser.add_argument(
        "--case", required=True, help="woof-ocean ocean-only case directory"
    )
    parser.add_argument("--out", required=True, help="output directory")
    parser.add_argument("--data", default=DEFAULT_DATA, help="processed OM4 store")
    parser.add_argument("--start-indices", type=_ints, default=DEFAULT_START_INDICES)
    parser.add_argument("--pair-lags", type=_ints, default=ProbeConfig.pair_lags)
    parser.add_argument("--linearity-lag", type=int, default=ProbeConfig.linearity_lag)
    parser.add_argument(
        "--linearity-scales", type=_floats, default=ProbeConfig.linearity_scales
    )
    parser.add_argument("--max-abs-lat", type=float, default=ProbeConfig.max_abs_lat)
    parser.add_argument(
        "--no-wfo", action="store_true", help="drive with zero freshwater flux"
    )
    parser.add_argument(
        "--increment-rms",
        help="increment RMS store for scores in Delta-norm units "
        "(default: OM4_increment_rms.zarr beside --data)",
    )
    parser.add_argument(
        "--heat-flux-feedback",
        type=float,
        default=0.0,
        help="W m-2 K-1 of hfds lost per kelvin of SST anomaly (default 0: prescribed flux)",
    )
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")

    from samudra.teacher.woof import WoofOceanTeacher

    config = ProbeConfig(
        start_indices=args.start_indices,
        pair_lags=args.pair_lags,
        linearity_lag=args.linearity_lag,
        linearity_scales=args.linearity_scales,
        max_abs_lat=args.max_abs_lat,
    )
    trajectory = OM4Trajectory.open(args.data, use_wfo=not args.no_wfo)
    increment_rms_path = args.increment_rms or _beside(
        args.data, "OM4_increment_rms.zarr"
    )
    increment_rms = trajectory.increment_rms(increment_rms_path)
    teacher = WoofOceanTeacher(
        args.case, trajectory.grid, heat_flux_feedback=args.heat_flux_feedback
    )
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "provenance.json").write_text(
        json.dumps(
            {
                "data": args.data,
                "case": str(Path(args.case).resolve()),
                "use_wfo": not args.no_wfo,
                "increment_rms": increment_rms_path,
                "probe": asdict(config),
                "teacher": teacher.config(),
            },
            indent=2,
            default=str,
        )
    )
    records = Probe(teacher, trajectory, config, increment_rms).run()
    records.to_csv(out / "records.csv", index=False)
    summary = summarize(records)
    summary.to_csv(out / "summary.csv", index=False)
    verdict = pair_verdict(records)
    verdict.to_csv(out / "pair_verdict.csv", index=False)
    logger.info("Summary:\n%s", summary.to_string(index=False))
    logger.info("Pair verdict:\n%s", verdict.to_string(index=False))


if __name__ == "__main__":
    main()
