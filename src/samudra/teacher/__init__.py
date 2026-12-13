# SPDX-FileCopyrightText: 2026 Samudra Authors
#
# SPDX-License-Identifier: Apache-2.0

"""Numerical solvers as teachers for the emulator (experimental).

Solver-as-Teacher (SaT; arXiv:2611.37497, https://github.com/tum-pbs/Solver-as-Teacher)
supervises an autoregressive emulator with a numerical solver run from the
states the emulator itself visits, so it learns to recover from its own errors.
SaT assumes the solver's dynamics are the ones to learn. Samudra learns OM4, and
the solvers cheap enough to call during training are different models, so this
package uses the solver as a *residual* teacher: the target is the data plus the
solver's response to the emulator's departure from it
(`samudra.teacher.residual`).

Modules:

* `state`: physical-unit states, forcing, grids, and validity masks.
* `protocol`: the `TeacherSolver` interface.
* `residual`: residual-teacher targets.
* `regrid`, `woof_grid`: mapping between the emulator grid and a solver's.
* `woof`: woof-ocean (GPU, optional dependency) as a `TeacherSolver`.
* `om4`: OM4 trajectories from processed releases.
* `probe`: the no-training feasibility probe (`python -m samudra.teacher.probe`).
"""
