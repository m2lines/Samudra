# SPDX-FileCopyrightText: 2026 Samudra Authors
#
# SPDX-License-Identifier: Apache-2.0

"""The recurrent demos from ``tests/test_extending_demos.py``, importable without the
test suite's fixtures, for ``bench.py``. Copied verbatim: keep them in step.
"""

from typing import Any, cast

import torch
from torch import nn

import samudra as sam


class RecurrentEmulator(sam.Emulator):
    """An emulator whose network carries memory from step to step.

    The network provides ``initial_memory(history, ctx)`` and
    ``forward(history, forcing, ctx, memory) -> (output, memory)``; the memory
    (here an LSTM's hidden and cell states) travels in the rollout state, so
    training detaches it with the history and forecasts thread it through.
    """

    def start(self, history, ctx):
        # Emulator.network is typed as any nn.Module, so reach its method by cast.
        network = cast(Any, self.network)
        return sam.RolloutState(history, network.initial_memory(history, ctx))

    def predict(self, state, forcing, ctx, **inputs):
        return self.network(state.history, forcing, ctx, state.memory)


class ConvLSTM(nn.Module):
    """A convolutional LSTM (Shi et al. 2015) with a 1x1 output head."""

    def __init__(self, in_channels, out_channels, hidden=8):
        super().__init__()
        self.hidden = hidden
        self.gates = nn.Conv2d(in_channels + hidden, 4 * hidden, 3, padding=1)
        self.head = nn.Conv2d(hidden, out_channels, 1)

    def initial_memory(self, history, ctx):
        zeros = history.new_zeros(len(history), self.hidden, *history.shape[-2:])
        return zeros, zeros

    def forward(self, history, forcing, ctx, memory):
        h, c = memory
        gates = self.gates(torch.cat([history, forcing, h], 1))
        i, f, o, g = gates.chunk(4, dim=1)
        c = f.sigmoid() * c + i.sigmoid() * g.tanh()
        h = o.sigmoid() * c.tanh()
        return self.head(h), (h, c)


class ConservativeColumn(nn.Module):
    """A mass-conserving LSTM (Hoedt et al. 2021) for each column's heat.

    Heat moves only between a column's wet levels, plus the surface heat flux:
    each step, a column-stochastic mixing matrix (its columns sum to 1)
    redistributes the levels' heat, and an input gate that sums to 1 spreads
    the flux over them. So the column's total heat changes by exactly the
    flux. Heat on level ``k`` is ``weights[k] * thetao_k`` for normalized
    ``thetao_k``; with ``weights[k] = dz_k * std(thetao_k)`` that is physical
    heat up to a constant factor and offset. An LSTM over the column's state
    sets the gates; its memory is the rollout state's. The other variables
    come from an unconstrained 1x1 convolution.
    """

    def __init__(self, data, weights, hidden=8):
        super().__init__()
        if data.output_steps != 1 or data.input_steps != 1:
            raise ValueError("this demo predicts one step from one state")
        names = data.layout.prognostic_var_names
        self.heat = [i for i, n in enumerate(names) if n.startswith("thetao_")]
        self.flux = data.layout.boundary_var_names.index("hfds")
        self.levels = len(self.heat)
        self.register_buffer("weights", torch.as_tensor(weights).view(1, -1, 1, 1))
        self.register_buffer("heat_index", torch.tensor(self.heat), persistent=False)
        in_channels = data.in_channels
        self.hidden = hidden
        self.lstm = nn.Conv2d(in_channels + hidden, 4 * hidden, 1)
        self.mixing = nn.Conv2d(hidden, self.levels * self.levels, 1)
        self.input_gate = nn.Conv2d(hidden, self.levels, 1)
        self.flux_scale = nn.Parameter(torch.ones(()))
        self.others = nn.Conv2d(in_channels, data.out_channels, 1)

    def initial_memory(self, history, ctx):
        zeros = history.new_zeros(len(history), self.hidden, *history.shape[-2:])
        return zeros, zeros

    def surface_flux(self, forcing):
        """The heat entering each column this step, in weighted units."""
        return self.flux_scale * forcing[:, self.flux : self.flux + 1]

    def forward(self, history, forcing, ctx, memory):
        h, c = memory
        i, f, o, g = self.lstm(torch.cat([history, forcing, h], 1)).chunk(4, dim=1)
        c = f.sigmoid() * c + i.sigmoid() * g.tanh()
        h = o.sigmoid() * c.tanh()

        wet = ctx.label_mask[self.heat].unsqueeze(0)  # (1, levels, lat, lon)
        heat = self.weights * history[:, self.heat] * wet
        # mix[:, i, j]: the share of level j's heat that moves to level i, over
        # wet levels i only, so each column of the matrix sums to 1. Dry levels
        # get the most negative finite logit rather than -inf: their share is
        # still exactly 0, and an all-dry column stays finite (step masks it).
        dry = torch.finfo(h.dtype).min
        logits = self.mixing(h).unflatten(1, (self.levels, self.levels))
        mix = logits.masked_fill(~wet.unsqueeze(2), dry).softmax(dim=1)
        into = self.input_gate(h).masked_fill(~wet, dry).softmax(dim=1)
        heat = torch.einsum("bijyx,bjyx->biyx", mix, heat)
        heat = heat + into * self.surface_flux(forcing)

        output = self.others(torch.cat([history, forcing], 1))
        thetao = torch.where(wet, heat / self.weights, 0.0)
        output = output.index_copy(1, self.heat_index, thetao)
        return output, (h, c)
