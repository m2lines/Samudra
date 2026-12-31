# SPDX-FileCopyrightText: 2026 Samudra Authors
#
# SPDX-License-Identifier: Apache-2.0

"""Composability tests: research directions written against the public API.

Each demo is a simplified research idea (a baseline, a probabilistic or
recurrent emulator, a conservation-aware model) written as cleanly as the
public API allows. An emulator overrides ``predict`` (and ``start``, if it
carries memory) and declares the data each step needs in ``inputs``. An
objective drives ``start`` and ``step``. A demo that fails, or that needs a
private name to keep working, means a change closed an extension point that
users build on.
"""

import dataclasses
from contextlib import closing
from typing import Any, cast

import pytest
import torch
from torch import nn

import samudra as sam
from samudra.utils.multiton import MultitonScope
from tests.conftest import cache_dir

TRAIN, VAL = ("1975-08-15", "1975-10-20"), ("1975-10-25", "1975-12-25")


@pytest.fixture
def data(data_source, pytestconfig):
    root = cache_dir(pytestconfig) / data_source.name
    with MultitonScope():
        yield sam.data.om4(
            "om4_twodeg",
            prognostic="thermo_dynamic_5",
            forcing="tau_hfds",
            location=root / "data.zarr",
            means=root / "means.nc",
            stds=root / "stds.nc",
            train=TRAIN,
            val=VAL,
        )


def fit(emulator, objective, data, length=1, **kwargs):
    # Finish the short epoch so workers can deliver every prefetched batch
    # before shutdown (see #1112).
    trainer = sam.Trainer(
        emulator,
        objective,
        data,
        curriculum=sam.Curriculum.constant(length=length, batch_size=2),
        **kwargs,
    )
    trainer.fit(epochs=1)
    return trainer


pytestmark = pytest.mark.parametrize("data_source", ["mock-om4"], indirect=True)


# --- Your own network ------------------------------------------------------


class TinyConv(nn.Module):
    """The smallest network that fits the contract: two 3x3 convolutions."""

    def __init__(self, in_channels: int, out_channels: int, width: int = 8):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, width, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(width, out_channels, 3, padding=1),
        )

    def forward(self, prognostic, boundary, ctx):
        return self.net(torch.cat([prognostic, boundary], dim=1))


def test_own_network_trains_and_forecasts(data):
    emulator = sam.Emulator.for_data(
        TinyConv(data.in_channels, data.out_channels), data
    )
    fit(emulator, sam.objective.Rollout(sam.losses.mse), data)
    forecast = emulator.forecast(data, steps=2)
    assert forecast.sizes["time"] == 2


# --- Baselines --------------------------------------------------------------


class Persistence(sam.Emulator):
    """The next state is the current one: no network, no parameters."""

    def __init__(self, data):
        super().__init__(
            nn.Identity(),
            out_channels=data.out_channels,
            input_steps=data.input_steps,
            output_steps=data.output_steps,
        )

    def predict(self, state, forcing, ctx, **inputs):
        # Each output step repeats the newest state.
        newest = self.newest(state.history)
        states = newest.repeat(1, self.output_steps, 1, 1)
        return states, state.memory


def test_persistence_forecasts_its_initial_state(data):
    forecast = Persistence(data).forecast(data, steps=2)
    first, second = forecast.thetao.isel(time=0), forecast.thetao.isel(time=1)
    assert bool((first.fillna(0) == second.fillna(0)).all())


SECONDS_PER_DAY = 86_400


class SeasonalCycle(sam.Emulator):
    """A learned climatology: one state per five-day slot of the year.

    It ignores the ocean's state and reads only the date of the step it
    predicts, which it declares in ``inputs``; the data supplies it in
    training, validation and forecasts. ``time`` counts seconds since 1970 in
    the data's calendar, so the slot is approximate across leap years.
    """

    inputs = ("time",)
    slots = 73

    def __init__(self, data):
        super().__init__(
            nn.Identity(),
            out_channels=data.out_channels,
            input_steps=data.input_steps,
            output_steps=data.output_steps,
        )
        self.table = nn.Parameter(torch.zeros(self.slots, data.out_channels, 1, 1))

    def predict(self, state, forcing, ctx, **inputs):
        day = (inputs["time"][:, 0] / SECONDS_PER_DAY) % 365.25
        slot = (day // (365.25 / self.slots)).long()
        mean = self.table[slot].expand(-1, -1, *state.history.shape[-2:])
        return mean, state.memory


def test_a_climatology_learns_from_the_date_of_each_step(data):
    emulator = SeasonalCycle(data)
    fit(emulator, sam.objective.Rollout(sam.losses.mse), data, eval_with_ema=False)
    assert emulator.table.detach().abs().sum() > 0
    assert emulator.forecast(data, steps=2).sizes["time"] == 2


# --- CRPS ensembles ----------------------------------------------------------


def almost_fair_crps(prediction, label, ctx, members, alpha=0.95):
    """Per-channel almost-fair CRPS (Lang et al. 2024) over wet cells.

    ``prediction`` and ``label`` have a row per member, each window's members
    together, as ``loss_coordinates`` returns them; the label's rows within a
    window are equal. Spread uses the sorted-members identity:
    sum_{i<j} |x_i - x_j| = sum_k (2k - M + 1) x_(k).
    """
    ensemble = prediction.unflatten(0, (-1, members))
    label = label.unflatten(0, (-1, members))[:, 0]
    skill = (ensemble - label[:, None]).abs().mean(dim=1)
    rank = torch.arange(members, device=ensemble.device, dtype=ensemble.dtype)
    weights = (2 * rank - members + 1).view(1, members, 1, 1, 1)
    pairwise = (weights * ensemble.sort(dim=1).values).sum(dim=1)
    spread = (alpha / (members * (members - 1)) + (1 - alpha) / members**2) * pairwise
    wet = ctx.label_mask.expand_as(skill)
    return ((skill - spread) * wet).sum(dim=(0, 2, 3)) / wet.sum(
        dim=(0, 2, 3)
    ).clamp_min(1)


class NoisyConv(nn.Module):
    """A network that turns a noise field into spread."""

    def __init__(self, in_channels, out_channels, noise_channels=2):
        super().__init__()
        self.conv = TinyConv(in_channels + noise_channels, out_channels)
        self.noise_channels = noise_channels

    def forward(self, prognostic, boundary, ctx, *, noise):
        return self.conv(torch.cat([prognostic, noise], 1), boundary, ctx)


class NoisyEmulator(sam.Emulator):
    """Draws each step's noise from the rollout state's generator."""

    def predict(self, state, forcing, ctx, **inputs):
        if state.generator is None:
            raise ValueError("a noisy emulator needs start(..., generator=)")
        network = cast(Any, self.network)
        b, _, h, w = state.history.shape
        noise = torch.randn(
            b,
            network.noise_channels,
            h,
            w,
            generator=state.generator,
            device=state.history.device,
        )
        return network(state.history, forcing, ctx, noise=noise), state.memory


class EnsembleCRPS:
    """Roll out ``members`` members per sample and score them with CRPS."""

    reports_loss_per_channel = True

    def __init__(self, members=4, seed=0):
        self.members = members
        self.seed = seed
        self.generator = None

    def window(self, stage):
        return sam.objective.Window(steps=stage.length)

    def loss(self, emulator, batch):
        if self.generator is None:
            self.generator = torch.Generator(emulator.device).manual_seed(self.seed)
        state = emulator.start(
            batch[0].prognostic,
            batch.ctx,
            members=self.members,
            generator=self.generator,
        )
        per_step = []
        for step in batch.steps:
            y, next_state = emulator.step(state, step.forcing, batch.ctx, **step.inputs)
            prediction, label, ctx = emulator.loss_coordinates(
                state, y, step.label, batch.ctx
            )
            per_step.append(almost_fair_crps(prediction, label, ctx, self.members))
            state = next_state
        total = torch.stack(per_step).sum(dim=0)
        return sam.objective.TrainBatchOutput(total.mean(), loss_per_channel=total)


def test_crps_ensemble_trains_and_a_seed_repeats_its_forecast(data):
    emulator = NoisyEmulator.for_data(
        NoisyConv(data.in_channels, data.out_channels), data
    )
    # The library's own validation rolls the noisy emulator out too, so it
    # must pass it a generator.
    validation = [
        sam.callbacks.Validation(data, sam.losses.mse, max_batches=1),
        sam.callbacks.RolloutValidation(data, model_steps=1),
    ]
    fit(emulator, EnsembleCRPS(members=4), data, callbacks=validation)

    def forecast(seed):
        generator = torch.Generator(emulator.device).manual_seed(seed)
        return emulator.forecast(data, steps=1, generator=generator).thetao

    assert forecast(0).equals(forecast(0))
    assert not forecast(0).equals(forecast(1))


# --- Flow matching -----------------------------------------------------------


class TimeConditionedConv(nn.Module):
    """A network that takes the flow time as a keyword input."""

    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv = TinyConv(in_channels + 1, out_channels)

    def forward(self, prognostic, boundary, ctx, *, flow_time):
        t = flow_time.view(-1, 1, 1, 1).expand(-1, 1, *prognostic.shape[-2:])
        return self.conv(torch.cat([prognostic, t], 1), boundary, ctx)


class FlowEmulator(sam.Emulator):
    """Samples the next state by integrating a learned velocity from noise.

    It generates in its target's coordinates, so with ``Increments`` it samples
    the increment on the newest state.
    """

    sample_steps = 4

    def velocity(self, x_t, t, history, forcing, ctx):
        return self.network(torch.cat([x_t, history], 1), forcing, ctx, flow_time=t)

    def predict(self, state, forcing, ctx, **inputs):
        # step decodes the sample through the target and masks land.
        x = torch.randn_like(state.history[:, -self.out_channels :])
        for i in range(self.sample_steps):
            t = torch.full((len(x),), i / self.sample_steps, device=x.device)
            x = x + self.velocity(x, t, state.history, forcing, ctx) / self.sample_steps
        return x, state.memory


class FlowMatching:
    """Regress the velocity on ``target - noise`` at a random flow time."""

    reports_loss_per_channel = True

    def window(self, stage):
        return sam.objective.Window(steps=1)

    def loss(self, emulator, batch):
        first = batch[0]
        target = emulator.target.encode(first.prognostic, first.label)
        noise = torch.randn_like(target)
        t = torch.rand(len(target), device=target.device)
        x_t = torch.lerp(noise, target, t.view(-1, 1, 1, 1))
        v = emulator.velocity(x_t, t, first.prognostic, first.forcing, batch.ctx)
        per_channel = sam.losses.mse(v, target - noise, batch.ctx)
        return sam.objective.TrainBatchOutput(
            per_channel.mean(), loss_per_channel=per_channel
        )


def test_flow_matching_trains_and_samples_increments(data):
    network = TimeConditionedConv(
        data.in_channels + data.out_channels, data.out_channels
    )
    target = sam.targets.Increments.for_data(data)
    emulator = FlowEmulator.for_data(network, data, target=target)
    fit(emulator, FlowMatching(), data)
    forecast = emulator.forecast(data, steps=2)
    assert forecast.sizes["time"] == 2


# --- Recurrent emulators: an LSTM's memory rides in the rollout state ------


class RecurrentEmulator(sam.Emulator):
    """An emulator whose network carries memory from step to step.

    The network provides ``initial_memory(history, ctx)`` and
    ``forward(history, forcing, ctx, memory) -> (output, memory)``; the memory
    (here an LSTM's hidden and cell states) travels in the rollout state, so
    training detaches it with the history and forecasts thread it through.
    """

    def start(self, history, ctx, **settings):
        # The library's start repeats the history for any ensemble members and
        # keeps the generator; the memory is built for the repeated history.
        state = super().start(history, ctx, **settings)
        # Emulator.network is typed as any nn.Module, so reach its method by cast.
        network = cast(Any, self.network)
        memory = network.initial_memory(state.history, ctx)
        return dataclasses.replace(state, memory=memory)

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


def test_a_conv_lstm_trains_through_truncated_rollouts_and_forecasts(data):
    network = ConvLSTM(data.in_channels, data.out_channels)
    emulator = RecurrentEmulator.for_data(network, data)
    objective = sam.objective.Rollout(sam.losses.mse, detach_every=2)
    fit(emulator, objective, data, length=3)
    assert emulator.forecast(data, steps=3).sizes["time"] == 3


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


def test_a_conservative_column_changes_heat_by_exactly_the_surface_flux(data):
    weights = torch.tensor([5.0, 10.0, 15.0, 20.0, 30.0])  # dz * std, per level
    network = ConservativeColumn(data, weights)
    emulator = RecurrentEmulator.for_data(network, data)
    loaders = data.loaders(
        sam.objective.Window(steps=1),
        batch_size=2,
        val_batch_size=2,
        device=torch.device("cpu"),
        seed=0,
    )

    def check_column_heat(batch):
        first = batch[0]

        state = emulator.start(first.prognostic, batch.ctx)
        prediction, _ = emulator.step(state, first.forcing, batch.ctx)

        def column_heat(x):
            wet = batch.ctx.label_mask[network.heat]
            return (network.weights * x[:, network.heat] * wet).sum(dim=1)

        flux = network.surface_flux(first.forcing)[:, 0]
        wet_columns = batch.ctx.label_mask[network.heat].any(dim=0)
        gained = column_heat(prediction) - column_heat(first.prognostic)
        torch.testing.assert_close(
            gained[:, wet_columns], flux[:, wet_columns], rtol=1e-5, atol=1e-4
        )

    with closing(loaders):
        checked = 0
        for batch in loaders.train:
            check_column_heat(batch)
            checked += 1
        assert checked > 0

    fit(emulator, sam.objective.Rollout(sam.losses.mse, detach_every=2), data, length=3)
