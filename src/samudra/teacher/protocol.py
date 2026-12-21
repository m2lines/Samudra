# SPDX-FileCopyrightText: 2026 Samudra Authors
#
# SPDX-License-Identifier: Apache-2.0

"""The interface a numerical solver satisfies to act as a teacher."""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from samudra.teacher.state import EmulatorGrid, OceanState, SurfaceForcing, ValidMask


class TeacherDiverged(RuntimeError):
    """A teacher solver produced non-finite values on cells it claims are valid."""


@runtime_checkable
class TeacherSolver(Protocol):
    """A black-box solver that advances an emulator-grid state by one emulator step.

    The emulator's states are time means over a window (five days for OM4).
    Given the mean over window k, the forcing over window k, and the forcing
    over window k + 1, `advance` returns the solver's mean over window k + 1.
    It needs no gradients: the teacher's output is a training target, never
    part of the backward pass.

    Implementations map to and from their own grid internally. `valid` marks the
    emulator cells where the solver's output means something. Outside it the
    solver either has no water or represents the ocean too differently to
    compare, and `advance` returns NaN there.
    """

    @property
    def grid(self) -> EmulatorGrid: ...

    @property
    def valid(self) -> ValidMask: ...

    def advance(
        self,
        state: OceanState,
        forcing: SurfaceForcing,
        next_forcing: SurfaceForcing,
    ) -> OceanState: ...
