# SPDX-FileCopyrightText: 2026 Samudra Authors
#
# SPDX-License-Identifier: Apache-2.0

"""Checks of rolled_unet.py, on a tiny U-Net.

uv run pytest experiments/lstm-vs-samudra2/test_rolled_unet.py
"""

from typing import cast

import pytest
import rolled_unet
import torch
from fixtures import CTX, DATA, TINY_UNET, carried, inputs, tiny_control


def _rolled(**fields) -> rolled_unet.RolledEmulator:
    config = rolled_unet.RolledUNetConfig.model_validate(
        {"checkpointing": None, "unet": TINY_UNET, **fields}
    )
    return cast(rolled_unet.RolledEmulator, config.build(DATA))


def _network(control) -> rolled_unet.RolledUNet:
    """The rolled arm's network, around the control's weights."""
    network = cast(rolled_unet.RolledUNet, _rolled().network).eval()
    network.samudra.load_state_dict(control.network.state_dict())
    return network


def test_decoding_the_encoding_is_the_controls_call():
    """So the markov arm, which encodes every call, is the control exactly."""
    control = tiny_control().eval()
    history, forcing = inputs(0)
    with torch.no_grad():
        expected = control.network(history, forcing, CTX)
        got, _ = _network(control)(history, forcing, CTX, None)
    torch.testing.assert_close(got, expected, rtol=0, atol=0)


def test_the_processor_starts_as_the_identity():
    network = _network(tiny_control())
    history, forcing = inputs(0)
    _, other_forcing = inputs(1)
    with torch.no_grad():
        latent = network.encode(history, forcing, CTX)
        rolled = network.processor(latent, other_forcing)
    for a, b in zip(
        rolled_unet.latent_levels(rolled), rolled_unet.latent_levels(latent)
    ):
        torch.testing.assert_close(a, b, rtol=0, atol=0)


@pytest.mark.parametrize("carry", [True, False])
def test_the_latent_carries_only_with_carry(carry):
    seen = carried(_rolled(carry=carry).eval())
    assert all((memory is None) == (not carry) for memory in seen)
