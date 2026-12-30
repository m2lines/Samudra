# SPDX-FileCopyrightText: 2026 Samudra Authors
#
# SPDX-License-Identifier: Apache-2.0

"""How the trainer checks, reduces and logs an objective's metrics.

An objective declares ``metric_names`` and reports them in
``TrainBatchOutput.metrics``; see ``samudra.objective.Objective``.
"""

from collections.abc import Mapping, Sequence
from typing import Any

import torch


def declared_metric_names(objective: object) -> tuple[str, ...]:
    """The ``metric_names`` ``objective`` declares, or none, checked."""
    names = getattr(objective, "metric_names", ())
    if not isinstance(names, tuple) or not all(
        isinstance(name, str) and name and "/" not in name for name in names
    ):
        raise ValueError(
            f"{type(objective).__name__}.metric_names must be a tuple of non-empty "
            f"names without '/', got {names!r}"
        )
    if len(set(names)) != len(names):
        raise ValueError(
            f"{type(objective).__name__}.metric_names repeats a name: {names!r}"
        )
    return names


def stack_metrics(
    names: Sequence[str],
    metrics: Mapping[str, torch.Tensor],
    device: torch.device | str,
) -> torch.Tensor:
    """The values of ``names`` in ``metrics``, in that order, as one tensor
    on ``device``.

    Every rank stacks the same names in the same order, so one collective
    reduces them all. An objective may report its metrics on any device (a
    constant is often a CPU tensor); they move to the trainer's, where the
    collective and the running sums are. A name missing from ``metrics``, a key
    ``names`` doesn't declare, or a value that isn't a 0-d tensor is an error.
    """
    if (reported := set(metrics)) != set(names):
        raise ValueError(
            f"An objective must report exactly its metric_names {tuple(names)} "
            f"on every batch; missing {sorted(set(names) - reported)}, "
            f"undeclared {sorted(reported - set(names))}"
        )
    if shaped := {
        name: tuple(metrics[name].shape) for name in names if metrics[name].dim()
    }:
        raise ValueError(f"Metrics must be 0-d tensors, got shapes {shaped}")
    return torch.stack(
        [metrics[name].detach().to(device, torch.float32) for name in names]
    )


def add_metric_logs(
    logs: dict[str, Any], prefix: str, names: Sequence[str], values: torch.Tensor
) -> None:
    """Add ``values``, stacked in the order of ``names``, to ``logs`` as
    ``<prefix>/<name>``, as floats. A key already in ``logs`` is an error
    rather than overwritten.
    """
    for name, value in zip(names, values.tolist(), strict=True):
        key = f"{prefix}/{name}"
        if key in logs:
            raise ValueError(f"Metric {name!r} would overwrite the log {key!r}")
        logs[key] = value
