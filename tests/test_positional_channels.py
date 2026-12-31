# SPDX-FileCopyrightText: 2026 Samudra Authors
#
# SPDX-License-Identifier: Apache-2.0

import torch

from samudra.config import SamudraConfig, UNetBackboneConfig
from samudra.models import NetworkSpec, Samudra
from samudra.utils.data import CanonicalSource
from tests.conftest import make_step_context


def test_positional_parameters_update(dummy_source: CanonicalSource):
    """Verify that positional parameters can learn something in a tiny example."""
    source = dummy_source
    h, w = source.grid_size
    masks = source.masks

    # Create the model itself with learned positional embeddings
    config = SamudraConfig(
        unet=UNetBackboneConfig(
            ch_width=[2],
            dilation=[1],
            n_layers=[1],
        ),
        pos_channels=1,
    )
    model = config.build_network(
        NetworkSpec(
            history_channels=1,
            forcing_channels=1,
            out_channels=1,
            input_steps=1,
            output_steps=1,
            grid_shapes=(source.grid_size,),
            grid_type="gaussian",
        )
    )
    assert isinstance(model, Samudra)

    # Verify we have created the positional embeddings
    assert model.positional_params is not None
    assert model.positional_params.shape == (config.pos_channels, h, w)
    assert not torch.allclose(
        model.positional_params.detach(),
        torch.zeros_like(model.positional_params),
    )

    # Run a step and confirm they have changed
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    prog = torch.randn(1, 1, h, w)
    boundary = torch.randn(1, 1, h, w)
    optimizer.zero_grad()
    out = model(
        prog,
        boundary,
        make_step_context(masks.prognostic, source.resolution, source.resolution),
    )
    loss = out.sum()
    loss.backward()
    before = model.positional_params.detach().clone()
    optimizer.step()
    assert not torch.allclose(model.positional_params.detach(), before)
