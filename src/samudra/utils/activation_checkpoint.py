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
    """``fn()``, running ``module``, with its activations recomputed in the
    backward pass instead of kept.

    Recomputing runs ``fn``'s forward pass a second time, and in training mode
    that would update ``module``'s buffers twice, BatchNorm's running
    statistics among them. The recomputation restores the buffers the forward
    pass changed, so each forward pass counts once. Random draws, such as
    dropout's, repeat in the recomputation, on the CPU and on each device
    ``module`` is on. Bind ``fn``'s arguments now, as ``functools.partial``
    does: it runs again during the backward pass, when a loop's variables have
    moved on.
    """
    calls = 0

    def run(*_devices: torch.Tensor) -> T:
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
            # backward pass needs. Only the buffers it changed: writing to
            # others could invalidate them where they're saved for the
            # backward pass. (Values, not version counters, say what changed:
            # BatchNorm updates its statistics without counting a version.)
            with torch.no_grad():
                for buffer, value in zip(buffers, saved):
                    if not torch.equal(buffer, value):
                        buffer.copy_(value)

    # Checkpointing saves and restores the random state of the devices its
    # arguments are on, so pass it an empty tensor on each of the module's.
    # (Not the module's own tensors: it checks its arguments are unchanged
    # when it recomputes, and a later step may update a buffer.)
    devices = {tensor.device for tensor in (*module.parameters(), *module.buffers())}
    return torch.utils.checkpoint.checkpoint(  # type: ignore[return-value]
        run, *(torch.empty(0, device=device) for device in devices), use_reentrant=False
    )
