# SPDX-FileCopyrightText: 2026 Samudra Authors
#
# SPDX-License-Identifier: Apache-2.0

"""Which way a validation score is better: lower, higher, or nearer a target.

Checkpoint selection and the search runner compare scores through ``rank_score``,
which turns a score into a number where lower is always better, so both keep
and report the raw score while ranking by its mode.
"""

import math
from typing import Any, Literal

from pydantic import Field

from samudra.config_base import BaseConfig


class TargetMode(BaseConfig):
    """The best score is the one nearest ``target``, such as a spread-to-error
    ratio that should be near 1.
    """

    target: float = Field(allow_inf_nan=False)


#: ``min`` keeps the lowest score, ``max`` the highest, and ``{target: t}`` the
#: one nearest ``t``.
ScoreMode = Literal["min", "max"] | TargetMode


def rank_score(score: float, mode: ScoreMode) -> float:
    """``score`` as a number where lower is better, for ``mode``."""
    match mode:
        case "min":
            return score
        case "max":
            return -score
        case TargetMode(target=target):
            return abs(score - target)
    raise ValueError(f"Unknown score mode {mode!r}")


def worst_score(mode: ScoreMode) -> float:
    """A score that every finite score under ``mode`` ranks better than or equal to."""
    return -math.inf if mode == "max" else math.inf


def describe_mode(mode: ScoreMode) -> Any:
    """``mode`` as plain data: ``"min"``, ``"max"`` or ``{"target": t}``."""
    if isinstance(mode, TargetMode):
        return mode.model_dump()
    return mode


def parse_mode(value: Any) -> ScoreMode:
    """The mode that ``describe_mode`` wrote as ``value``."""
    if value in ("min", "max"):
        return value
    if isinstance(value, dict):
        return TargetMode.model_validate(value)
    raise ValueError(f"Unknown score mode {value!r}")
