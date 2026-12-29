# SPDX-FileCopyrightText: 2026 Samudra Authors
#
# SPDX-License-Identifier: Apache-2.0

"""Checks of latent_lstm.py, at toy size.

uv run pytest experiments/lstm-vs-samudra2/test_latent_lstm.py
"""

from typing import cast

import latent_lstm
import pytest
import torch
from fixtures import CTX, DATA, carried, inputs

TINY = {"widths": (8, 12, 16), "forcing_widths": (4, 4, 8), "dilations": (1, 2)}


def _emulator(**fields) -> latent_lstm.LatentEmulator:
    torch.manual_seed(0)
    config = latent_lstm.LatentLSTMConfig.model_validate({**TINY, **fields})
    return cast(latent_lstm.LatentEmulator, config.build(DATA).eval())


def test_a_latent_replaces_the_history():
    network = _emulator().network
    history, forcing = inputs(0)
    other, _ = inputs(1)
    with torch.no_grad():
        first, latent = network(history, forcing, CTX, None)
        from_other, _ = network(other, forcing, CTX, None)
        a, _ = network(history, forcing, CTX, latent)
        b, _ = network(other, forcing, CTX, latent)
    assert not torch.equal(first, from_other)  # Starting fresh, the history counts.
    torch.testing.assert_close(a, b, rtol=0, atol=0)  # Given a latent, it doesn't.


@pytest.mark.parametrize("carry", [True, False])
def test_the_latent_carries_only_with_carry(carry):
    seen = carried(_emulator(carry=carry))
    assert all((memory is None) == (not carry) for memory in seen)
