# SPDX-FileCopyrightText: 2026 Samudra Authors
#
# SPDX-License-Identifier: Apache-2.0

"""How the trainer checks, reduces and logs an objective's metrics.

An objective declares ``metric_names`` and reports them in
``TrainBatchOutput.metrics``; see ``samudra.objective.Objective``. The trainer
checks the declaration once, with :func:`declare`, and from then on holds a
:class:`DeclaredMetrics`, or ``None`` for an objective that reports none. The
type carries what the check found: code holding a ``DeclaredMetrics`` knows its
names are valid, and code holding ``None`` adds no collective.
"""

import dataclasses
from collections.abc import Mapping
from typing import Any

import torch

from samudra.objective import ReportsMetrics


@dataclasses.dataclass(frozen=True)
class DeclaredMetrics:
    """An objective's metric names: at least one, each non-empty, without
    ``/``, and none repeated. Constructing one checks this, so every instance
    holds valid names.
    """

    names: tuple[str, ...]

    def __post_init__(self) -> None:
        names = self.names
        if (
            not isinstance(names, tuple)
            or not names
            or not all(isinstance(n, str) and n and "/" not in n for n in names)
        ):
            raise ValueError(
                "metric_names must be a non-empty tuple of non-empty names "
                f"without '/', got {names!r}"
            )
        if len(set(names)) != len(names):
            raise ValueError(f"metric_names repeats a name: {names!r}")

    def stack(
        self, reported: Mapping[str, torch.Tensor], device: torch.device | str
    ) -> torch.Tensor:
        """The reported values, in the order of ``names``, as one float32
        tensor on ``device``.

        Every rank stacks the same names in the same order, so one collective
        reduces them all. An objective may report its metrics on any device (a
        constant is often a CPU tensor); they move to the trainer's, where the
        collective and the running sums are. A name missing from ``reported``,
        an undeclared key, or a value that isn't a 0-d tensor is an error.
        """
        if (keys := set(reported)) != set(self.names):
            raise ValueError(
                f"An objective must report exactly its metric_names {self.names} "
                f"on every batch; missing {sorted(set(self.names) - keys)}, "
                f"undeclared {sorted(keys - set(self.names))}"
            )
        if shaped := {
            n: tuple(reported[n].shape) for n in self.names if reported[n].dim()
        }:
            raise ValueError(f"Metrics must be 0-d tensors, got shapes {shaped}")
        return torch.stack(
            [reported[n].detach().to(device, torch.float32) for n in self.names]
        )

    def log(self, logs: dict[str, Any], prefix: str, values: torch.Tensor) -> None:
        """Add ``values``, stacked in the order of ``names``, to ``logs`` as
        ``<prefix>/<name>``, as floats. A key already in ``logs`` is an error
        rather than overwritten.
        """
        for name, value in zip(self.names, values.tolist(), strict=True):
            key = f"{prefix}/{name}"
            if key in logs:
                raise ValueError(f"Metric {name!r} would overwrite the log {key!r}")
            logs[key] = value


def declare(objective: object) -> DeclaredMetrics | None:
    """The metrics ``objective`` declares, checked, or ``None`` if it declares
    none (it isn't a ``ReportsMetrics``, or its ``metric_names`` is empty).
    """
    if not isinstance(objective, ReportsMetrics):
        return None
    names = objective.metric_names
    if names == ():
        return None
    try:
        return DeclaredMetrics(names)
    except ValueError as error:
        raise ValueError(f"{type(objective).__name__}: {error}") from None
