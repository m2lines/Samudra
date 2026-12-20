# SPDX-FileCopyrightText: 2026 Samudra Authors
#
# SPDX-License-Identifier: Apache-2.0

"""The Extending Samudra demos, written against the public API as a design test.

Each demo is written as cleanly as the API allows. Where it needs a seam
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

    def step(self, prognostic, boundary, ctx, **inputs):
        newest = prognostic[:, -self.out_channels :]
        return torch.where(ctx.label_mask, newest, 0.0)


def test_persistence_forecasts_its_initial_state(data):
    forecast = Persistence(data).forecast(data, steps=2)
    first, second = forecast.thetao.isel(time=0), forecast.thetao.isel(time=1)
    assert bool((first.fillna(0) == second.fillna(0)).all())


@pytest.mark.xfail(strict=True, reason="seam: the step context carries no time")
def test_climatology_reads_the_date_from_the_step_context(data):
    class DateProbe(sam.Emulator):
        def step(self, prognostic, boundary, ctx, **inputs):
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
    """A network that turns a noise field into spread.

    The noise arrives as a keyword input to ``step``. A forecast passes none,
    so the network draws its own; ``forecast(members=)`` would key it instead.
    """

    def __init__(self, in_channels, out_channels, noise_channels=2):
        super().__init__(in_channels + noise_channels, out_channels)
        self.noise_channels = noise_channels

    def forward(self, prognostic, boundary, ctx, *, noise=None):
        if noise is None:
            b, _, h, w = prognostic.shape
            noise = torch.randn(b, self.noise_channels, h, w, device=prognostic.device)
        return super().forward(torch.cat([prognostic, noise], 1), boundary, ctx)


class EnsembleCRPS:
    """Roll out ``members`` members per sample and score them with CRPS."""

    def __init__(self, members=4, noise_channels=2):
        self.members = members
        self.noise_channels = noise_channels

    def window(self, length):
        return sam.objective.Window(steps=length)

    def loss(self, emulator, batch):
        x, _ = batch.get_initial_input()
        x = x.repeat_interleave(self.members, 0)
        per_step = []
        for k in range(len(batch)):
            _, forcing = batch.get_input(k)
            b, _, h, w = x.shape
            noise = torch.randn(b, self.noise_channels, h, w, device=x.device)
            y = emulator.step(
                x, forcing.repeat_interleave(self.members, 0), batch.ctx, noise=noise
            )
            ensemble = y.unflatten(0, (-1, self.members))
            per_step.append(almost_fair_crps(ensemble, batch.get_label(k), batch.ctx))
            x = emulator.advance_history(x, y)
        total = torch.stack(per_step).sum(dim=0)
        return sam.objective.TrainBatchOutput(total.mean(), total)


def test_crps_ensemble_trains_and_its_members_differ(data):
    emulator = sam.Emulator.for_data(
        NoisyConv(data.in_channels, data.out_channels), data
    )
    fit(emulator, EnsembleCRPS(members=4), data)
    members = [emulator.forecast(data, steps=1) for _ in range(2)]
    assert not members[0].thetao.equals(members[1].thetao)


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

    def velocity(self, x_t, t, prognostic, boundary, ctx):
        inputs = torch.cat([x_t, prognostic], 1)
        return self.network(inputs, boundary, ctx, flow_time=t)

    def step(self, prognostic, boundary, ctx, **inputs):
        x = torch.randn_like(prognostic[:, -self.out_channels :])
        for i in range(self.sample_steps):
            t = torch.full((len(x),), i / self.sample_steps, device=x.device)
            x = x + self.velocity(x, t, prognostic, boundary, ctx) / self.sample_steps
        return torch.where(ctx.label_mask, self.target.decode(prognostic, x), 0.0)


class FlowMatching:
    """Regress the velocity on ``target - noise`` at a random flow time."""

    def window(self, length):
        return sam.objective.Window(steps=1)

    def loss(self, emulator, batch):
        prognostic, boundary = batch.get_input(0)
        target = emulator.target.encode(prognostic, batch.get_label(0))
        noise = torch.randn_like(target)
        t = torch.rand(len(target), device=target.device)
        x_t = torch.lerp(noise, target, t.view(-1, 1, 1, 1))
        v = emulator.velocity(x_t, t, prognostic, boundary, batch.ctx)
        per_channel = sam.losses.mse(v, target - noise, batch.ctx)
        return sam.objective.TrainBatchOutput(per_channel.mean(), per_channel)


def test_flow_matching_trains_and_samples_increments(data):
    network = TimeConditionedConv(
        data.in_channels + data.out_channels, data.out_channels
    )
    target = sam.targets.Increments.for_data(data)
    emulator = FlowEmulator.for_data(network, data, target=target)
    fit(emulator, FlowMatching(), data)
    forecast = emulator.forecast(data, steps=2)
    assert forecast.sizes["time"] == 2
