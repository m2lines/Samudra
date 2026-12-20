# SPDX-FileCopyrightText: 2026 Samudra Authors
#
# SPDX-License-Identifier: Apache-2.0

"""The Extending Samudra demos, written against the public API as a design test.

Each demo is written as cleanly as today's API allows. Where it needs a seam
from ``docs/design/extending-samudra.md`` that doesn't exist yet, the test that
uses the seam is a strict xfail: it starts passing, and so fails as an xfail,
when the seam lands.
"""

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


def fit(emulator, objective, data, **kwargs):
    trainer = sam.Trainer(
        emulator,
        objective,
        data,
        curriculum=sam.Curriculum.constant(length=1, batch_size=2),
        max_train_batches=2,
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
            nn.Identity(), out_channels=data.out_channels, input_steps=data.input_steps
        )

    def step(self, prognostic, boundary, ctx):
        newest = prognostic[:, -self.out_channels :]
        return torch.where(ctx.label_mask, newest, 0.0)


def test_persistence_forecasts_its_initial_state(data):
    forecast = Persistence(data).forecast(data, steps=2)
    first, second = forecast.thetao.isel(time=0), forecast.thetao.isel(time=1)
    assert bool((first.fillna(0) == second.fillna(0)).all())


@pytest.mark.xfail(strict=True, reason="seam: the step context carries no time")
def test_climatology_reads_the_date_from_the_step_context(data):
    class DateProbe(sam.Emulator):
        def step(self, prognostic, boundary, ctx):
            ctx.time  # a climatology baseline looks up its seasonal mean here
            return prognostic[:, -self.out_channels :]

    probe = DateProbe(
        nn.Identity(), out_channels=data.out_channels, input_steps=data.input_steps
    )
    probe.forecast(data, steps=1)


# --- CRPS ensembles ----------------------------------------------------------


def almost_fair_crps(ensemble, label, ctx, alpha=0.95):
    """Per-channel almost-fair CRPS (Lang et al. 2024) over wet cells.

    ``ensemble`` is (batch, members, channels, lat, lon). Spread uses the
    sorted-members identity: sum_{i<j} |x_i - x_j| = sum_k (2k - M + 1) x_(k).
    """
    members = ensemble.shape[1]
    skill = (ensemble - label[:, None]).abs().mean(dim=1)
    rank = torch.arange(members, device=ensemble.device, dtype=ensemble.dtype)
    weights = (2 * rank - members + 1).view(1, members, 1, 1, 1)
    pairwise = (weights * ensemble.sort(dim=1).values).sum(dim=1)
    spread = (alpha / (members * (members - 1)) + (1 - alpha) / members**2) * pairwise
    wet = ctx.label_mask.expand_as(skill)
    return ((skill - spread) * wet).sum(dim=(0, 2, 3)) / wet.sum(
        dim=(0, 2, 3)
    ).clamp_min(1)


class NoisyConv(TinyConv):
    """A network that turns a noise field into spread, drawing the noise itself.

    Drawing noise inside the network is today's workaround: ``step`` can't pass
    noise in, so members can't be keyed to a generator.
    """

    def __init__(self, in_channels, out_channels, noise_channels=2):
        super().__init__(in_channels + noise_channels, out_channels)
        self.noise_channels = noise_channels

    def forward(self, prognostic, boundary, ctx):
        b, _, h, w = prognostic.shape
        noise = torch.randn(b, self.noise_channels, h, w, device=prognostic.device)
        return super().forward(torch.cat([prognostic, noise], 1), boundary, ctx)


class EnsembleCRPS:
    """Roll out ``members`` members per sample and score them with CRPS."""

    def __init__(self, members=4):
        self.members = members

    def window(self, length):
        return sam.objective.Window(steps=length)

    def loss(self, emulator, batch):
        x, _ = batch.get_initial_input()
        x = x.repeat_interleave(self.members, 0)
        per_step = []
        for k in range(len(batch)):
            _, forcing = batch.get_input(k)
            y = emulator.step(x, forcing.repeat_interleave(self.members, 0), batch.ctx)
            ensemble = y.unflatten(0, (-1, self.members))
            per_step.append(almost_fair_crps(ensemble, batch.get_label(k), batch.ctx))
            x = emulator.advance_history(x, y)
        total = torch.stack(per_step).sum(dim=0)
        return sam.objective.TrainBatchOutput(total.mean(), total)

    def after_batch(self, emulator, batch, output):
        pass

    def state_dict(self):
        return None

    def load_state_dict(self, state):
        pass


def test_crps_ensemble_trains_and_its_members_differ(data):
    emulator = sam.Emulator.for_data(
        NoisyConv(data.in_channels, data.out_channels), data
    )
    fit(emulator, EnsembleCRPS(members=4), data)
    members = [emulator.forecast(data, steps=1) for _ in range(2)]
    assert not members[0].thetao.equals(members[1].thetao)


@pytest.mark.xfail(
    strict=True, reason="seam: step passes no keyword inputs to the network"
)
def test_step_passes_noise_through_to_the_network(data):
    class TakesNoise(nn.Module):
        def __init__(self, in_channels, out_channels):
            super().__init__()
            self.conv = TinyConv(in_channels, out_channels)

        def forward(self, prognostic, boundary, ctx, *, noise):
            return self.conv(prognostic, boundary, ctx) + noise.mean()

    emulator = sam.Emulator.for_data(
        TakesNoise(data.in_channels, data.out_channels), data
    )
    rollout = data.validation_rollout()
    prognostic, boundary = rollout.get_initial_input()
    emulator.step(prognostic, boundary, rollout.ctx, noise=torch.zeros(1))  # type: ignore[call-arg]


# --- Flow matching -----------------------------------------------------------


class FlowEmulator(sam.Emulator):
    """Samples the next state by integrating a learned velocity from noise.

    The network sees ``[x_t, prognostic, flow time]`` as channels: a constant
    channel for the flow time is today's workaround for a conditioning input.
    """

    sample_steps = 4

    def velocity(self, x_t, t, prognostic, boundary, ctx):
        time_channel = t.view(-1, 1, 1, 1).expand(-1, 1, *x_t.shape[-2:])
        return self.network(
            torch.cat([x_t, prognostic, time_channel], 1), boundary, ctx
        )

    def step(self, prognostic, boundary, ctx):
        x = torch.randn_like(prognostic[:, -self.out_channels :])
        for i in range(self.sample_steps):
            t = torch.full((len(x),), i / self.sample_steps, device=x.device)
            x = x + self.velocity(x, t, prognostic, boundary, ctx) / self.sample_steps
        return torch.where(ctx.label_mask, x, 0.0)


class FlowMatching:
    """Regress the velocity on ``target - noise`` at a random flow time."""

    def window(self, length):
        return sam.objective.Window(steps=1)

    def loss(self, emulator, batch):
        prognostic, boundary = batch.get_input(0)
        target = batch.get_label(0)
        noise = torch.randn_like(target)
        t = torch.rand(len(target), device=target.device)
        x_t = torch.lerp(noise, target, t.view(-1, 1, 1, 1))
        v = emulator.velocity(x_t, t, prognostic, boundary, batch.ctx)
        per_channel = sam.losses.mse(v, target - noise, batch.ctx)
        return sam.objective.TrainBatchOutput(per_channel.mean(), per_channel)

    def after_batch(self, emulator, batch, output):
        pass

    def state_dict(self):
        return None

    def load_state_dict(self, state):
        pass


def test_flow_matching_trains_and_samples_forecasts(data):
    network = TinyConv(data.in_channels + data.out_channels + 1, data.out_channels)
    emulator = FlowEmulator(
        network, out_channels=data.out_channels, input_steps=data.input_steps
    )
    fit(emulator, FlowMatching(), data)
    forecast = emulator.forecast(data, steps=2)
    assert forecast.sizes["time"] == 2


@pytest.mark.xfail(strict=True, reason="seam: the target component replaces residual=")
def test_flow_matching_generates_in_the_emulators_target_space(data):
    emulator = sam.Emulator.for_data(
        TinyConv(data.in_channels, data.out_channels), data
    )
    emulator.target.encode  # type: ignore[union-attr]  # a sampler generates increments through this
