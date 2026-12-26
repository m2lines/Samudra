# SPDX-FileCopyrightText: 2026 Samudra Authors
#
# SPDX-License-Identifier: Apache-2.0

"""Activation checkpointing that keeps a module's running state right."""

from collections.abc import Callable
from typing import TypeVar

import torch
import torch.utils.checkpoint
from torch import nn

T = TypeVar("T")


def checkpoint(module: nn.Module, fn: Callable[[], T]) -> T:
    """``fn()``, with its activations recomputed in the backward pass instead
    of kept.

    Recomputing runs ``fn``'s forward pass a second time, and in training mode
    that would update ``module``'s buffers twice, BatchNorm's running
    statistics among them. The recomputation restores them, so each forward
    pass counts once. Bind ``fn``'s arguments now, as ``functools.partial``
    does: it runs again during the backward pass, when a loop's variables have
    moved on.
    """
    calls = 0

    def run() -> T:
        nonlocal calls
        calls += 1
        if calls == 1:
            return fn()
        buffers = list(module.buffers())
        saved = [buffer.detach().clone() for buffer in buffers]
        try:
            return fn()
        finally:
            # Also when the recomputation stops early, once it has what the
            # backward pass needs.
            with torch.no_grad():
                for buffer, value in zip(buffers, saved):
                    buffer.copy_(value)

    return torch.utils.checkpoint.checkpoint(run, use_reentrant=False)  # type: ignore[return-value]
