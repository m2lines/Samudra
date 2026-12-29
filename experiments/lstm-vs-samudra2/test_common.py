# SPDX-FileCopyrightText: 2026 Samudra Authors
#
# SPDX-License-Identifier: Apache-2.0

"""Checks of the emulator every arm runs (common.py's ``Recurrent``), with a stub
network, and that each plugin's model builds one, so the plugins' own tests
check only their networks.

uv run pytest experiments/lstm-vs-samudra2/test_common.py
"""

import importlib
from typing import Any, cast

import common
import pytest
import torch
from fixtures import DATA, TINY_UNET
from pydantic import TypeAdapter
from torch import nn

from samudra.config import MODELS
from samudra.emulator import Emulator, RolloutState

CTX = cast(Any, None)


class Counter(nn.Module):
    """A stub network: its memory, and its output, count calls since a fresh start."""

    def forward(self, prognostic, boundary, ctx, memory=None):
        count = torch.ones(()) if memory is None else memory + 1
        return count.expand_as(prognostic), count


@pytest.mark.parametrize("carry, counts", [(True, [1, 2, 3]), (False, [1, 1, 1])])
def test_memory_carries_from_call_to_call_only_with_carry(carry, counts):
    configured = Emulator(nn.Identity(), out_channels=1, input_steps=1)
    emulator = common.Recurrent(Counter(), configured, carry=carry)
    history = torch.zeros(1, 1, 2, 2)
    state = emulator.start(history, CTX)
    seen = []
    for _ in range(3):
        output, memory = emulator.predict(state, history, CTX)
        seen.append(int(output.flatten()[0]))
        state = RolloutState(history, memory)
    assert seen == counts
    assert (memory is None) == (not carry)  # Nothing is carried without carry.


@pytest.mark.parametrize("carry", [True, False])
@pytest.mark.parametrize(
    "module, model",
    [
        ("memory", {"type": "unet_memory", "checkpointing": None, "unet": TINY_UNET}),
        ("samudra_latent", {"type": "rolled_unet", "unet": TINY_UNET}),
        ("backbone", {"type": "latent_lstm", "widths": (8, 12, 16), "dilations": (1,)}),
    ],
)
def test_each_plugin_s_model_builds_its_network_in_a_recurrent_emulator(
    module, model, carry
):
    importlib.import_module(module)  # Registers its model type.
    config = TypeAdapter(MODELS.annotation()).validate_python({**model, "carry": carry})
    emulator = config.build(cast(Any, DATA))
    assert isinstance(emulator, common.Recurrent) and emulator.carry is carry
    assert emulator.out_channels == DATA.out_channels
