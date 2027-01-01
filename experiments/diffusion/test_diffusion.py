# SPDX-FileCopyrightText: 2026 Samudra Authors
#
# SPDX-License-Identifier: Apache-2.0

"""Contract tests for diffusion.py, at toy sizes.

OMP_NUM_THREADS=2 uv run pytest experiments/diffusion -m "not cuda and not manual"
"""

import math
import os
from pathlib import Path

import pytest
import torch
import yaml
from diffusion import (
    DiffusionEmulator,
    DiffusionSamudraConfig,
    NoiseLevelNorm,
    ensemble_scores,
    heun_sample,
    karras_sigmas,
)

import samudra as sam
from samudra.callbacks import Checkpoint
from samudra.config import TrainConfig
from samudra.models import NetworkSpec
from samudra.targets import Increments
from samudra.train import build_trainer
from samudra.utils.ctx import BatchGrid
from samudra.utils.multiton import MultitonScope

ROOT = Path(__file__).parents[2]
TINY_UNET = {
    "ch_width": [4, 8],
    "dilation": [1, 2],
    "n_layers": [1, 1],
    "core_block": {"block_type": "conv_next_block", "norm": "instance"},
}
VARS, GRID = 3, (8, 16)  # Two input steps of three channels, one output step.
Q = torch.tensor([0.5, 2.0, 1.0])  # Each channel's increment RMS.


def tiny_emulator(steps: int = 3) -> DiffusionEmulator:
    torch.manual_seed(0)
    config = DiffusionSamudraConfig.model_validate(
        {"unet": TINY_UNET, "sampling_steps": steps}
    )
    network = config.build_network(
        NetworkSpec(
            history_channels=2 * VARS,
            forcing_channels=4,
            out_channels=VARS,
            input_steps=2,
            output_steps=1,
            grid_shapes=(GRID,),
            grid_type="gaussian",
        )
    )
    target = Increments(scale=Q, output_steps=1, scale_kind="increment_rms")
    return DiffusionEmulator(
        network,
        sampling_steps=steps,
        sigma_min=config.sigma_min,
        sigma_max=config.sigma_max,
        rho=config.rho,
        out_channels=VARS,
        input_steps=2,
        output_steps=1,
        target=target,
    ).eval()


def ctx_with_land() -> sam.StepContext:
    """Channel k on depth level k, with a corner of land at every level."""
    wet = torch.ones(VARS, *GRID, dtype=torch.bool)
    wet[:, :3, :5] = False
    lat, lon = torch.linspace(-80.0, 80.0, GRID[0]), torch.arange(GRID[1]) * 22.5
    return sam.StepContext(
        geometry=sam.Geometry.from_grid(
            lat=lat, lon=lon, wet=wet, thickness=[1.0] * VARS, grid_type="gaussian"
        ),
        variables=sam.Variables.of(
            prognostic=[f"v_{k}" for k in range(VARS)],
            forcing=["f"],
            input_steps=2,
            output_steps=1,
        ),
        grid=BatchGrid((lat, lon), (lat, lon)),
    )


def inputs(batch: int = 1) -> tuple[torch.Tensor, torch.Tensor]:
    generator = torch.Generator().manual_seed(1)
    history = torch.randn(batch, 2 * VARS, *GRID, generator=generator)
    forcing = torch.randn(batch, 4, *GRID, generator=generator)
    return history, forcing


def test_at_zero_noise_the_denoiser_returns_its_input_on_ocean():
    emulator, ctx = tiny_emulator(), ctx_with_land()
    history, forcing = inputs(batch=2)
    x = torch.randn(2, VARS, *GRID)
    with torch.no_grad():
        denoised = emulator.network(
            history, forcing, ctx, noisy=x, sigma=torch.zeros(2)
        )
    assert torch.equal(denoised, torch.where(ctx.label_mask, x, 0.0))


def test_the_schedule_runs_from_sigma_max_to_sigma_min_then_zero():
    sigmas = karras_sigmas(5, 0.002, 80.0, 7.0)
    assert sigmas[0] == 80.0 and sigmas[-2] == 0.002 and sigmas[-1] == 0.0
    assert all(a > b for a, b in zip(sigmas, sigmas[1:]))
    assert karras_sigmas(1, 0.002, 80.0, 7.0) == [80.0, 0.0]


def test_two_heun_steps_match_a_hand_computation():
    # D(x; s) = x / 2 + s. From x0 at sigma 2: a Heun step to sigma 1 gives
    # 0.6875 x0 + 0.75, and the last, Euler, step to 0 returns D there.
    def denoise(x: torch.Tensor, sigma: float) -> torch.Tensor:
        return x / 2 + sigma

    x0 = torch.tensor([2.0, -6.0], dtype=torch.float64)
    sample = heun_sample(denoise, x0, [2.0, 1.0, 0.0])
    assert torch.equal(sample, (0.6875 * x0 + 0.75) / 2 + 1)


def test_one_step_from_zero_noise_is_the_denoiser_at_sigma_max():
    emulator, ctx = tiny_emulator(steps=1), ctx_with_land()
    history, forcing = inputs()
    zero = torch.zeros(1, VARS, *GRID)
    with torch.no_grad():
        prediction, _ = emulator.step(
            emulator.start(history, ctx), forcing, ctx, noise=zero
        )
        denoised = emulator.network(
            history, forcing, ctx, noisy=zero, sigma=torch.tensor([80.0])
        )
    # Heun's last step is Euler to 0, which returns D up to rounding.
    expected = history[:, -VARS:] + Q.view(1, -1, 1, 1) * denoised
    torch.testing.assert_close(prediction, expected)


def test_a_seed_repeats_a_sample_and_another_seed_differs():
    emulator, ctx = tiny_emulator(), ctx_with_land()
    history, forcing = inputs()

    def sample(seed: int) -> torch.Tensor:
        torch.manual_seed(seed)
        with torch.no_grad():
            return emulator.step(emulator.start(history, ctx), forcing, ctx)[0]

    first = sample(0)
    assert torch.equal(sample(0), first)
    assert not torch.allclose(sample(1), first)


def test_land_keeps_the_newest_input_and_land_noise_changes_nothing():
    emulator, ctx = tiny_emulator(), ctx_with_land()
    history, forcing = inputs()
    noise = torch.randn(1, VARS, *GRID)
    other = torch.where(ctx.label_mask, noise, 100.0)  # Differs on land only.

    def predict(initial: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            state = emulator.start(history, ctx)
            return emulator.step(state, forcing, ctx, noise=initial)[0]

    prediction = predict(noise)
    land = ~ctx.label_mask.expand_as(prediction)
    assert torch.equal(prediction[land], history[:, -VARS:][land])
    assert torch.equal(predict(other), prediction)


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


def test_the_plugin_trains_from_a_config_and_samples_forecasts(mock_om4, tmp_path):
    with open(ROOT / "tests" / "configs" / "train_default_2step.yaml") as f:
        values = yaml.safe_load(f)
    values["data"].update(input_steps=2, output_steps=1)
    values |= {
        "plugins": ["diffusion"],
        # The mock data has no increment RMS store, so increments are unscaled.
        "model": {
            "type": "samudra_diffusion",
            "unet": TINY_UNET,
            "target": "increments",
            "sampling_steps": 2,
        },
        "objective": "denoising",
        "callbacks": [{"type": "denoising_validation"}],
        # Selecting by the callback's metric needs it in the epoch's logs
        # before the checkpoint runs.
        "validation_score": {"metric": "val/denoising/sigma_1", "mode": "min"},
        "rollout_validation": {"model_steps": 2},
        "steps": 1,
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

    films = [m.film for m in trainer.model.modules() if isinstance(m, NoiseLevelNorm)]
    assert films and all(film.weight.any() for film in films)  # Left zero.
    checkpoint = next(c for c in trainer.callbacks if isinstance(c, Checkpoint))
    assert math.isfinite(checkpoint.best_score)

    data = trainer.data
    assert isinstance(data, sam.OceanData)
    forecast = trainer.model.forecast(data, steps=2)
    assert forecast.sizes["time"] == 2
    two = ensemble_scores(trainer.model, data, members=2, steps=2, seed=0)
    assert (two["variance"] > 0).all()
