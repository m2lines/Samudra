<!--
SPDX-FileCopyrightText: 2026 Samudra Authors

SPDX-License-Identifier: CC-BY-4.0
-->

# Solver teachers (experimental)

An autoregressive emulator is trained on states from the data, but at
inference it feeds on its own predictions, which drift away from anything it
saw in training. Solver-as-Teacher ([SaT](https://tum-pbs.github.io/Solver-as-Teacher/),
arXiv:2611.37497) closes that gap by running a numerical solver from the states
the emulator actually visits and training on the solver's next step.

SaT assumes the solver's dynamics are the ones the emulator should learn.
Samudra learns OM4, and the solvers cheap enough to run during training are
different ocean models. So `samudra.teacher` uses the solver as a *residual*
teacher. With u the OM4 trajectory, û_k the emulator's state, and S the solver's
step, the target is

    target_{k+1} = u_{k+1} + [S(û_k) - S(u_k)]

The data supplies the state, and the solver supplies only how the next state
responds to the emulator's departure from the data. A solver bias that does not
depend on the state cancels.

The first solver is [woof-ocean](https://github.com/recastsystems/woof-ocean), an
experimental differentiable GPU ocean and sea-ice model. Its physics differ from
OM4's in ways that matter (no momentum advection, terrain-following levels, land
north of 82° N), which is why it is used as a residual teacher.

## Phase 0: the probe

Before any training, `python -m samudra.teacher.probe` scores the solver
against OM4 itself. Its module documentation defines each score. The decisive
one is the *pair test*. A later OM4 state u_j stands in for an emulator state,
so the right answer u_{j+1} is known. The residual target is compared with
error persistence, u_{k+1} + (u_j - u_k). If the residual target does not beat
error persistence (`pair_verdict.csv`: `residual_over_error_persistence < 1`),
the solver's sensitivity adds nothing and training with it is not worth trying.

The adapter maps the solver's increment back, not its state: mapping a 1°
state to woof-ocean's levels and back costs about 0.3 °C in the thermocline,
more than a 5-day change. The probe's `mapping_loss` shows how much of OM4's
own 5-day change a round trip smooths away. On a stand-in for woof-ocean's 1°
grid (OM4's own bathymetry with an 82° N polar cap) that is about 20% for
temperature and salinity and 25–40% for currents, and about 90% of OM4's wet
cells are valid; the rest are north of the polar cap, below the solver's sea
floor, or on coastlines the two grids draw differently. woof-ocean's real grid
is built from ETOPO, so its numbers will differ. The increment makes only the
return trip, so it loses less than a round trip.

### Running it

woof-ocean needs Linux x86-64, an NVIDIA GPU, and a driver that supports
CUDA 13. On that machine:

```bash
uv sync --dev --extra teacher
# An ocean-only real-Earth case at 1°, built from public data (ETOPO, WOA23, OISST).
uv run gpuwm-ocean fetch --date 2026-01-15 --ocean-only --days 0
uv run gpuwm-ocean init --date 2026-01-15 --res 1 --ocean-only --days 0 --out cases/woof-1deg
uv run python -m samudra.teacher.probe --case cases/woof-1deg --out probe-out
```

The probe reads OM4 v2026-09 at 1° from OSN by default (`--data` to change it),
and writes `records.csv`, `summary.csv`, `pair_verdict.csv`, and
`provenance.json`.

### Known limitations

* OM4 states are 5-day means. Each one starts the solver as a snapshot at the
  middle of its window; the solver runs half a window with that window's
  forcing, then averages over the next window with its forcing. Its
  adjustment to the start is part of its output (`change_ratio` in the probe
  shows how much).
* The solver's sea ice comes from its case's start date, and under it
  woof-ocean adds its own ice-ocean fluxes to OM4's. Scores exclude latitudes
  beyond 60° by default.
* All of `hfds` enters as non-solar heat at the top level. River runoff is off,
  because OM4's `wfo` already includes it.

::: samudra.teacher.probe
