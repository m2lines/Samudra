# SPDX-FileCopyrightText: 2026 Samudra Authors
#
# SPDX-License-Identifier: Apache-2.0

"""Checks of samudra_latent.py's network, on a tiny U-Net.

uv run pytest experiments/lstm-vs-samudra2/test_samudra_latent.py

Whether the latent carries is the emulator's contract, checked in test_common.py.
"""

from types import SimpleNamespace
from typing import Any, cast

import samudra_latent
import torch

CTX = cast(Any, None)


def _rolled(control, forcing: torch.Tensor) -> samudra_latent.RolledUNet:
    """The rolled arm's network around ``control``'s, for two steps of ``forcing``."""
    names = ["f"] * (forcing.shape[1] // 2)
    data = SimpleNamespace(layout=SimpleNamespace(boundary_var_names=names))
    arm = samudra_latent.ARMS["rolled"]
    emulator = samudra_latent.build(arm, control, data)
    return cast(samudra_latent.RolledUNet, emulator.network).eval()


def test_decoding_the_encoding_is_the_controls_call(make_control, make_inputs):
    """So the markov arm, which encodes every call, is the control exactly."""
    control = make_control().eval()
    history, forcing = make_inputs(0)
    network = _rolled(control, forcing)
    with torch.no_grad():
        expected = control.network(history, forcing, CTX)
        got, _ = network(history, forcing, CTX, None)
    torch.testing.assert_close(got, expected, rtol=0, atol=0)


def test_the_processor_starts_as_the_identity(make_control, make_inputs):
    history, forcing = make_inputs(0)
    network = _rolled(make_control(), forcing)
    _, other_forcing = make_inputs(1)
    with torch.no_grad():
        latent = network.encode(history, forcing, CTX)
        rolled = network.processor(latent, other_forcing)
    for a, b in zip(samudra_latent._latent(rolled), samudra_latent._latent(latent)):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
