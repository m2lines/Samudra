# SPDX-FileCopyrightText: 2026 Samudra Authors
#
# SPDX-License-Identifier: Apache-2.0

"""Checks of memory.py's contract, on a tiny network with no data.

uv run pytest experiments/lstm-vs-samudra2/test_memory.py
"""

import importlib.util
from pathlib import Path
from typing import Any, cast

import pytest
import torch

from samudra.config import SamudraConfig
from samudra.emulator import Emulator, RolloutState

_spec = importlib.util.spec_from_file_location(
    "memory", Path(__file__).with_name("memory.py")
)
assert _spec is not None and _spec.loader is not None
memory = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(memory)

CHANNELS, FORCING, GRID = 3, 2, (24, 48)
CTX = cast(Any, None)  # The tiny network uses no grid context.


def _control() -> Emulator:
    torch.manual_seed(0)
    config = SamudraConfig.model_validate(
        {
            "checkpointing": None,
            "unet": {
                "ch_width": [8, 12, 16, 16],
                "dilation": [1, 1, 1, 1],  # The tiny grid is too narrow for 8.
                "core_block": {"block_type": "conv_next_block", "norm": "batch"},
            },
        }
    )
    network = config.build_network(
        prog_channels=2 * CHANNELS,
        boundary_channels=2 * FORCING,
        out_channels=CHANNELS,
        input_steps=2,
        grid_sizes=[GRID],
    )
    return Emulator(network, out_channels=CHANNELS, input_steps=2)


def _inputs(seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    generator = torch.Generator().manual_seed(seed)
    history = torch.randn(2, 2 * CHANNELS, *GRID, generator=generator)
    forcing = torch.randn(2, 2 * FORCING, *GRID, generator=generator)
    return history, forcing


def _arm(name: str, control: Emulator) -> Emulator:
    return memory.emulator_for(memory.ARMS[name], None)(control, cast(Any, None))


@pytest.mark.parametrize("arm", ["mem", "reset"])
def test_a_memory_arm_starts_as_the_control(arm):
    control = _control().eval()
    recurrent = _arm(arm, control).eval()
    history, forcing = _inputs(0)
    state = recurrent.start(history, CTX)
    with torch.no_grad():
        for _ in range(3):
            expected, _ = control.predict(RolloutState(state.history), forcing, CTX)
            got, memory_out = recurrent.predict(state, forcing, CTX)
            torch.testing.assert_close(got, expected, rtol=0, atol=0)
            state = RolloutState(state.history, memory_out)


def _with_live_readouts(emulator: Emulator) -> Emulator:
    with torch.no_grad():
        for cell in cast(Any, emulator).cells:
            cell.readout.weight.normal_(std=0.5)
    return emulator.eval()


def test_mem_carries_its_state_and_reset_does_not():
    history, forcing = _inputs(0)
    other, _ = _inputs(1)
    for arm, carries in (("mem", True), ("reset", False)):
        recurrent = _with_live_readouts(_arm(arm, _control()))
        with torch.no_grad():
            # Two rollouts that differ only in their first call's input.
            a = recurrent.predict(recurrent.start(history, CTX), forcing, CTX)[1]
            b = recurrent.predict(recurrent.start(other, CTX), forcing, CTX)[1]
            second_a, _ = recurrent.predict(RolloutState(history, a), forcing, CTX)
            second_b, _ = recurrent.predict(RolloutState(history, b), forcing, CTX)
        assert (not torch.equal(second_a, second_b)) == carries, arm


def test_memory_stays_within_one_over_a_long_rollout():
    recurrent = _with_live_readouts(_arm("mem", _control()))
    history, forcing = _inputs(0)
    state = recurrent.start(100 * history, CTX)
    with torch.no_grad():
        for step in range(200):
            _, mem = recurrent.predict(state, 100 * forcing, CTX)
            state = RolloutState(100 * _inputs(step + 2)[0], mem)
    # Within [-1, 1]: in float32, tanh of a large input is exactly ±1.
    assert all(bool((h.abs() <= 1).all()) for h in state.memory)


def test_the_controls_weights_load_into_a_memory_arm_and_others_do_not(tmp_path):
    control = _control()
    path = tmp_path / "control.pt"
    torch.save({"format_version": 1, "model": control.state_dict()}, path)
    recurrent = _arm("mem", _control())
    memory.load_weights(recurrent, path)
    loaded = recurrent.state_dict()
    for name, value in control.state_dict().items():
        if isinstance(value, torch.Tensor):
            torch.testing.assert_close(loaded[name], value)

    stray = {**control.state_dict(), "extra.weight": torch.zeros(1)}
    torch.save({"format_version": 1, "model": stray}, path)
    with pytest.raises(ValueError, match="doesn't fit"):
        memory.load_weights(recurrent, path)
