# SPDX-FileCopyrightText: 2026 Samudra Authors
#
# SPDX-License-Identifier: Apache-2.0

"""Contract tests for crps.py, at toy sizes.

OMP_NUM_THREADS=2 uv run pytest experiments/crps -m "not cuda and not manual"
"""

import itertools
import os
from pathlib import Path
from typing import Any, cast

import pytest
import torch
import yaml
from crps import (
    CRPSSamudraConfig,
    NoiseConditionedNorm,
    SamplingEmulator,
    ensemble_scores,
    fair_crps,
)

import samudra as sam
from samudra.config import SamudraConfig, TrainConfig
from samudra.models import NetworkSpec
from samudra.train import build_trainer
from samudra.utils.ctx import BatchGrid
from samudra.utils.multiton import MultitonScope

ROOT = Path(__file__).parents[2]
CTX = cast(Any, None)  # Samudra reads the context only for 3-D coordinates.
TINY_UNET = {
    "ch_width": [4, 8],
    "dilation": [1, 2],
    "n_layers": [1, 1],
    "core_block": {"block_type": "conv_next_block", "norm": "instance"},
}
SPEC = NetworkSpec(
    history_channels=6,
    forcing_channels=4,
    out_channels=6,
    input_steps=1,
    output_steps=1,
    grid_shapes=((8, 16),),
    grid_type="gaussian",
)


def context(wet: torch.Tensor, area: torch.Tensor | None = None) -> sam.StepContext:
    """A context whose channel k sits on depth level k, wet where ``wet[k]``,
    with cell areas ``area`` (unit areas by default).
    """
    channels, ny, nx = wet.shape
    lat, lon = torch.linspace(-80.0, 80.0, ny), torch.arange(nx) * (360.0 / nx)
    return sam.StepContext(
        geometry=sam.Geometry.from_grid(
            lat=lat,
            lon=lon,
            wet=wet,
            thickness=[1.0] * channels,
            grid_type="gaussian",
            area=torch.ones(ny, nx) if area is None else area,
        ),
        variables=sam.Variables.of(
            prognostic=[f"v_{k}" for k in range(channels)],
            forcing=["f"],
            input_steps=1,
            output_steps=1,
        ),
        grid=BatchGrid((lat, lon), (lat, lon)),
    )


def test_identical_members_score_their_area_weighted_absolute_error_over_ocean():
    generator = torch.Generator().manual_seed(0)
    x = torch.randn(2, 3, 4, 5, generator=generator, dtype=torch.float64)
    y = torch.randn(2, 3, 4, 5, generator=generator, dtype=torch.float64)
    area = torch.rand(4, 5, generator=generator, dtype=torch.float64)
    wet = torch.rand(3, 4, 5, generator=generator) > 0.3
    x = x.masked_fill(~wet, torch.nan)  # Land values must not count.

    members = x[:, None].expand(-1, 4, -1, -1, -1)
    crps = fair_crps(members, y, context(wet, area), alpha=1.0)

    weights = area * wet
    error = ((x - y).abs().nan_to_num() * weights).sum(dim=(0, 2, 3))
    # The geometry's reductions run in float32.
    expected = error / (2 * weights.sum(dim=(1, 2)))
    torch.testing.assert_close(crps, expected.float())


def test_two_members_bracketing_the_truth_score_zero_unless_almost_fair():
    # The fair score's flat direction: any pair around the truth scores zero,
    # however far apart. alpha < 1 charges for the spread.
    members = torch.tensor([-1.0, 3.0]).view(1, 2, 1, 1, 1)
    label = torch.zeros(1, 1, 1, 1)
    ctx = context(torch.ones(1, 1, 1, dtype=torch.bool))
    assert fair_crps(members, label, ctx, alpha=1.0).item() == 0.0
    # (1 - alpha) / 4 * |x1 - x2|
    assert fair_crps(members, label, ctx, alpha=0.5).item() == 0.5


def test_the_fair_crps_is_unbiased_for_a_discrete_distribution():
    # Average the estimator over every equally likely 3-member ensemble drawn
    # from a uniform distribution on three values: it must equal the
    # distribution's CRPS, E|X - y| - E|X - X'| / 2, exactly.
    support, y, m = torch.tensor([0.0, 1.0, 3.0], dtype=torch.float64), 2.0, 3
    ensembles = torch.tensor(list(itertools.product(support.tolist(), repeat=m)))
    members = ensembles.to(torch.float64).view(-1, m, 1, 1, 1)
    label = torch.full((len(members), 1, 1, 1), y, dtype=torch.float64)
    ctx = context(torch.ones(1, 1, 1, dtype=torch.bool))
    estimate = fair_crps(members, label, ctx, alpha=1.0)

    exact = (support - y).abs().mean() - 0.5 * (
        support[:, None] - support[None]
    ).abs().mean()
    torch.testing.assert_close(estimate, exact.view(1).float())


def test_at_initialization_the_crps_network_computes_the_stock_network():
    torch.manual_seed(0)
    stock = SamudraConfig.model_validate(
        {"checkpointing": None, "unet": TINY_UNET}
    ).build_network(SPEC)
    torch.manual_seed(0)
    noisy = CRPSSamudraConfig.model_validate({"unet": TINY_UNET}).build_network(SPEC)
    assert sum(isinstance(m, NoiseConditionedNorm) for m in noisy.modules()) > 0

    x, forcing = torch.randn(2, 6, 8, 16), torch.randn(2, 4, 8, 16)
    noise = torch.randn(2, 4, 8, 16)
    with torch.no_grad():
        assert torch.equal(noisy(x, forcing, CTX, noise=noise), stock(x, forcing, CTX))


def test_members_differ_by_their_noise_and_a_seed_repeats_them():
    torch.manual_seed(0)
    network = CRPSSamudraConfig.model_validate({"unet": TINY_UNET}).build_network(SPEC)
    for module in network.modules():  # As if trained: noise reaches the output.
        if isinstance(module, NoiseConditionedNorm):
            torch.nn.init.normal_(module.film.weight, std=0.5)
    emulator = SamplingEmulator(
        network, out_channels=6, input_steps=1, output_steps=1
    ).eval()
    ctx = context(torch.ones(6, 8, 16, dtype=torch.bool))
    history = torch.randn(1, 6, 8, 16).repeat(2, 1, 1, 1)  # Two members.
    forcing = torch.randn(1, 4, 8, 16).repeat(2, 1, 1, 1)

    def members(seed: int) -> torch.Tensor:
        torch.manual_seed(seed)
        with torch.no_grad():
            return emulator.step(emulator.start(history, ctx), forcing, ctx)[0]

    first = members(0)
    assert not torch.allclose(first[0], first[1])
    assert torch.equal(members(0), first)


@pytest.fixture
def mock_om4() -> Path:
    """The mock OM4 store the root test suite caches."""
    # Library gap: tests/conftest.py builds the mock OM4 data, and it isn't
    # public API, so a plugin's tests find its cache by convention or skip.
    if shared := os.environ.get("SAMUDRA_TEST_DATA_CACHE"):
        path = Path(shared).expanduser() / "v1" / "mock-om4"
    else:
        path = ROOT / ".data_cache" / "mock-om4"
    if not path.exists():
        pytest.skip("no mock OM4 data: run `uv run pytest tests/test_trainer.py`")
    return path


def test_the_plugin_trains_from_a_config_and_scores_an_ensemble(mock_om4, tmp_path):
    with open(ROOT / "tests" / "configs" / "train_default.yaml") as f:
        values = yaml.safe_load(f)
    values |= {
        "plugins": ["crps"],
        "model": {"type": "samudra_crps", "unet": TINY_UNET},
        "loss": {"type": "crps"},
        "objective": {"type": "crps_ensemble", "members": 2},
        "steps": 2,
    }
    path = tmp_path / "train.yaml"
    path.write_text(yaml.safe_dump(values))
    cfg = TrainConfig.from_yaml_and_cli(
        [
            str(path),
            f"--experiment.data_root={mock_om4}",
            f"--experiment.base_output_dir={tmp_path}",
            "--backend=cpu",
            "--epochs=1",
            "--data.loading.num_workers=0",
        ]
    )
    with MultitonScope():
        trainer = build_trainer(cfg)
        trainer.fit(cfg.epochs)

    films = [
        m.film for m in trainer.model.modules() if isinstance(m, NoiseConditionedNorm)
    ]
    assert films and all(film.weight.any() for film in films)  # Left zero.

    data = trainer.data
    assert isinstance(data, sam.OceanData)
    one = ensemble_scores(trainer.model, data, members=1, steps=2, seed=0)
    two = ensemble_scores(trainer.model, data, members=2, steps=2, seed=0)
    assert (one["variance"] == 0).all()
    assert (two["variance"] > 0).all()
