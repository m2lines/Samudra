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
    ``/``, and none repeated; and which of them are ``optional``, a batch
    reporting them only when it has them. Constructing one checks this, so
    every instance holds valid names.

    Values are reduced as sums with counts, a ``(2, len(names))`` tensor of
    each metric's summed values and the number of batches that reported it,
    so a metric's mean is over the batches (on every rank) that reported it.
    A required metric is reported by every batch, so its mean is the plain
    mean.
    """

    names: tuple[str, ...]
    optional: tuple[str, ...] = ()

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
        if not isinstance(self.optional, tuple) or not set(self.optional) <= set(names):
            raise ValueError(
                f"optional_metric_names must be a tuple of metric_names, got "
                f"{self.optional!r} for metric_names {names!r}"
            )

    def stack(
        self, reported: Mapping[str, torch.Tensor], device: torch.device | str
    ) -> torch.Tensor:
        """One batch's values as sums with counts: a float32 ``(2,
        len(names))`` tensor on ``device``, in the order of ``names``, whose
        first row is the reported values (0 for an optional metric the batch
        left out) and whose second is 1 where reported.

        Every rank stacks the same names in the same order, so one collective
        (a sum) reduces them all. An objective may report its metrics on any
        device (a constant is often a CPU tensor); they move to the trainer's,
        where the collective and the running sums are. A required name missing
        from ``reported``, an undeclared key, or a value that isn't a 0-d
        tensor is an error.
        """
        keys = set(reported)
        missing = set(self.names) - set(self.optional) - keys
        if missing or keys - set(self.names):
            raise ValueError(
                f"An objective must report its metric_names {self.names} on every "
                f"batch, except optional ones {self.optional}; missing "
                f"{sorted(missing)}, undeclared {sorted(keys - set(self.names))}"
            )
        if shaped := {n: tuple(v.shape) for n, v in reported.items() if v.dim()}:
            raise ValueError(f"Metrics must be 0-d tensors, got shapes {shaped}")
        zero = torch.zeros((), device=device)
        values = torch.stack(
            [
                reported[n].detach().to(device, torch.float32) if n in keys else zero
                for n in self.names
            ]
        )
        counts = torch.tensor([float(n in keys) for n in self.names], device=device)
        return torch.stack([values, counts])

    def log(self, logs: dict[str, Any], prefix: str, totals: torch.Tensor) -> None:
        """Add each metric's mean, from ``totals`` (summed ``stack``s), to
        ``logs`` as ``<prefix>/<name>``, as a float. A metric no batch
        reported is left out. A key already in ``logs`` is an error rather
        than overwritten.
        """
        sums, counts = totals.tolist()
        for name, total, count in zip(self.names, sums, counts, strict=True):
            if count == 0:
                continue
            key = f"{prefix}/{name}"
            if key in logs:
                raise ValueError(f"Metric {name!r} would overwrite the log {key!r}")
            logs[key] = total / count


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
        return DeclaredMetrics(names, getattr(objective, "optional_metric_names", ()))
    except ValueError as error:
        raise ValueError(f"{type(objective).__name__}: {error}") from None
