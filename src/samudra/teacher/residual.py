# SPDX-FileCopyrightText: 2026 Samudra Authors
#
# SPDX-License-Identifier: Apache-2.0

"""Residual-teacher targets: data trajectory plus the solver's response to a perturbation.

Solver-as-Teacher (SaT; arXiv:2611.37497) trains an emulator on the
solver's step from each state the emulator visits, S(û_k). That target is right
only if the solver's dynamics are the ones the emulator should learn. When the
teacher is a different, cheaper model than the one that produced the training
data, S(û_k) carries the teacher's own biases.

The residual target keeps the data and borrows only the teacher's sensitivity:

    target_{k+1} = u_{k+1} + [S(û_k) - S(u_k)]

where u is the data trajectory and û_k the emulator's state. If the teacher
differs from the data's dynamics by a bias that does not depend on the state,
the bias cancels exactly. If the teacher's response to the perturbation
û_k - u_k is right to first order, so is the target. With û_k = u_k the target
is the data.
"""

from __future__ import annotations

from samudra.teacher.state import OceanState, ValidMask


def residual_teacher_target(
    reference_next: OceanState,
    teacher_from_student: OceanState,
    teacher_from_reference: OceanState,
    valid: ValidMask,
) -> OceanState:
    """u_{k+1} + [S(û_k) - S(u_k)] on `valid`, and u_{k+1} elsewhere.

    Both teacher states must come from the same solver, forcing, and step.
    """
    correction = teacher_from_student - teacher_from_reference
    return (reference_next + correction).where(valid, reference_next)
