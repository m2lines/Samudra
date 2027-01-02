# SPDX-FileCopyrightText: 2026 Samudra Authors
#
# SPDX-License-Identifier: Apache-2.0

"""Contract tests for otter.py, at toy sizes.

OMP_NUM_THREADS=2 uv run pytest experiments/otter -m "not cuda and not manual"
"""

import os
from pathlib import Path
from typing import Any

import pytest
import torch
import yaml
from otter import (
    DatedEmulator,
    FeedForwardConfig,
    OtterConfig,
    RolloutWithAux,
    SwinBlock,
    SwinSamudraConfig,
    SwinStage,
    SwinUNet,
)

import samudra as sam
from samudra import ModelBatch
from samudra.config import SamudraConfig, TrainConfig
from samudra.models import NetworkSpec
from samudra.targets import Increments
from samudra.train import build_trainer
from samudra.utils.multiton import MultitonScope

ROOT = Path(__file__).parents[2]
PROG, FORCING, OUT = 6, 4, 3  # two input states of 3 channels, two of 2 forcing
# Patch 2, one downward stage, window 3: whole windows need multiples of
# 2 * 2**1 * 3 = 12 cells, which is also the roll the network commutes with.
TINY: dict[str, Any] = {
    "dim": 8,
    "heads": 2,
    "patch_size": 2,
    "window": 3,
    "blocks_per_stage": [1],
    "bottom_blocks": 1,
    "time_scales": 4,
    "position_scales": 8,
    "dropout": 0.0,
    "drop_path": 0.0,
}
GRID = (12, 48)
DAY = 86_400


def spec(grid: tuple[int, int]) -> NetworkSpec:
    return NetworkSpec(
        history_channels=PROG,
        forcing_channels=FORCING,
        out_channels=OUT,
        input_steps=2,
        output_steps=1,
        grid_shapes=(grid,),
        grid_type="gaussian",
    )


def network(grid=GRID, **overrides: Any) -> SwinUNet:
    torch.manual_seed(0)
    config = OtterConfig.model_validate({**TINY, **overrides})
    return config.build_network(spec(grid)).eval()


def context(wet: torch.Tensor) -> sam.StepContext:
    """A global 1-level grid with ``wet`` as its mask; every channel surface."""
    h, w = wet.shape
    axes = (
        torch.linspace(-90 + 90 / h, 90 - 90 / h, h),
        torch.linspace(180 / w, 360 - 180 / w, w),
    )
    return sam.StepContext(
        geometry=sam.Geometry.from_grid(
            lat=axes[0],
            lon=axes[1],
            wet=wet[None],
            thickness=[1.0],
            grid_type="gaussian",
        ),
        variables=sam.Variables.of(
            prognostic=[f"x{k}" for k in range(OUT)],
            forcing=[f"f{k}" for k in range(FORCING // 2)],
            input_steps=2,
            output_steps=1,
        ),
        grid=sam.BatchGrid(axes, axes),
    )


def inputs(grid=GRID, batch=2) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    g = torch.Generator().manual_seed(1)
    prognostic = torch.randn(batch, PROG, *grid, generator=g)
    forcing = torch.randn(batch, FORCING, *grid, generator=g)
    time = torch.tensor([[10_000 * DAY], [10_100 * DAY]])[:batch]
    return prognostic, forcing, time


def coast(grid=GRID) -> torch.Tensor:
    """Ocean with scattered land and a 12-cell-wide continent, which leaves
    some windows without ocean at every stage.
    """
    wet = torch.rand(grid, generator=torch.Generator().manual_seed(2)) > 0.3
    wet[:, 24:36] = False
    return wet


def test_the_network_commutes_with_longitude_rolls_of_whole_bottom_windows():
    # Otter's position embedding reads longitude, so it is off here.
    net = network(position_scales=0)
    prognostic, forcing, time = inputs()
    wet = coast()
    with torch.no_grad():
        y = net(prognostic, forcing, context(wet), time=time)
        rolled = net(
            prognostic.roll(12, -1),
            forcing.roll(12, -1),
            context(wet.roll(12, -1)),
            time=time,
        )
    torch.testing.assert_close(rolled, y.roll(12, -1))


def swin_block(pole_mask: bool) -> SwinBlock:
    torch.manual_seed(0)
    return SwinBlock(
        8,
        2,
        3,
        pole_mask,
        feedforward=FeedForwardConfig(),
        dropout=0.0,
        attn_dropout=0.0,
        drop_path=0.0,
    ).eval()


def test_ocean_tokens_do_not_attend_to_land_tokens():
    block = swin_block(pole_mask=True)
    x = torch.randn(1, 6, 12, 8, generator=torch.Generator().manual_seed(3))
    wet = coast((6, 12))
    changed = x.clone()
    changed[:, ~wet] = 100.0
    with torch.no_grad():
        assert torch.equal(block(x, wet)[0][:, wet], block(changed, wet)[0][:, wet])
        # Without the mask, the same change reaches the ocean.
        assert not torch.equal(
            block(x, None)[0][:, wet], block(changed, None)[0][:, wet]
        )


@pytest.mark.parametrize("pole_mask", [True, False])
def test_shifted_windows_cross_the_poles_only_without_the_pole_mask(pole_mask):
    block = swin_block(pole_mask)
    x = torch.randn(1, 6, 12, 8, generator=torch.Generator().manual_seed(3))
    changed = x.clone()
    changed[:, -1] = 100.0  # The northernmost row of tokens.
    with torch.no_grad():
        southernmost = block(x, None)[0][:, 0], block(changed, None)[0][:, 0]
    # The shift puts the last row above the first in one window.
    assert torch.equal(*southernmost) == pole_mask


def test_a_zero_head_forecasts_persistence_through_scaled_increments():
    net = network()
    with torch.no_grad():
        net.head.weight.zero_()
        assert net.head.bias is not None
        net.head.bias.zero_()
    scale = torch.rand(OUT, generator=torch.Generator().manual_seed(4)) + 0.5
    target = Increments(scale=scale, output_steps=1, scale_kind="increment_rms")
    emulator = DatedEmulator(
        net, out_channels=OUT, input_steps=2, output_steps=1, target=target
    )
    prognostic, forcing, time = inputs()
    ctx = context(coast())
    with torch.no_grad():
        state = emulator.start(prognostic, ctx)
        prediction, _ = emulator.step(state, forcing, ctx, time=time)
    assert torch.equal(prediction, prognostic[:, OUT:])


def test_the_date_reaches_the_network():
    net = network()
    prognostic, forcing, time = inputs()
    ctx = context(coast())
    with torch.no_grad():
        y = net(prognostic, forcing, ctx, time=time)
        later = net(prognostic, forcing, ctx, time=time + 90 * DAY)
    assert not torch.allclose(y, later)
    with pytest.raises(TypeError, match="embeds the date"):
        net(prognostic, forcing, ctx)


def test_the_experts_load_balancing_loss_joins_the_training_loss():
    def batch_loss(w: float, objective: Any) -> Any:
        moe = {"type": "moe", "experts": 4, "k": 2, "w_importance": w, "w_load": w}
        net = network(feedforward=moe).train()
        target = Increments(scale=torch.ones(OUT), output_steps=1)
        emulator = DatedEmulator(
            net, out_channels=OUT, input_steps=2, output_steps=1, target=target
        )
        prognostic, forcing, time = inputs()
        wet = coast()
        batch = ModelBatch(context(wet))
        batch.append(prognostic, forcing, torch.randn(2, OUT, *GRID), {"time": time})
        return objective.loss(emulator, batch)

    with_aux = RolloutWithAux(sam.losses.mse)
    balanced = batch_loss(1.0, with_aux)
    assert balanced.loss > balanced.loss_per_channel.mean()
    assert torch.equal(
        balanced.loss, balanced.loss_per_channel.mean() + balanced.metrics["aux"]
    )
    unweighted = batch_loss(0.0, with_aux)
    assert torch.equal(unweighted.loss, unweighted.loss_per_channel.mean())
    # The stock objective would drop the loss: training refuses.
    with pytest.raises(RuntimeError, match="rollout_with_aux"):
        batch_loss(1.0, sam.objective.Rollout(sam.losses.mse))


TINY_UNET = {
    "ch_width": [4, 8, 8],
    "dilation": [1, 1, 1],
    "n_layers": [1, 1, 1],
    "core_block": {"block_type": "conv_next_block", "norm": "batch"},
}


def test_the_swin_unet_computes_what_the_control_does_at_initialization():
    def unet_network(config):
        torch.manual_seed(0)
        return config.build_network(spec((12, 24))).eval()

    common = {"checkpointing": None, "unet": TINY_UNET}
    control = unet_network(SamudraConfig.model_validate(common))
    arm = unet_network(
        SwinSamudraConfig.model_validate(
            {**common, "swin_levels": [1, 2], "swin_window": 3, "swin_head_dim": 4}
        )
    )
    # Levels 1 and 2, and the upward levels at their resolutions.
    assert sum(isinstance(m, SwinStage) for m in arm.modules()) == 4
    prognostic, forcing, _ = inputs((12, 24))
    ctx = context(torch.ones(12, 24, dtype=torch.bool))
    with torch.no_grad():
        assert torch.equal(
            arm(prognostic, forcing, ctx), control(prognostic, forcing, ctx)
        )


@pytest.fixture
def mock_om4() -> Path:
    """The mock OM4 store the root test suite caches (180x360, 1°)."""
    # Library gap: tests/conftest.py builds the mock OM4 data, and it isn't
    # public API, so a plugin's tests find its cache by convention or skip.
    if shared := os.environ.get("SAMUDRA_TEST_DATA_CACHE"):
        path = Path(shared).expanduser() / "v1" / "mock-om4"
    else:
        path = ROOT / ".data_cache" / "mock-om4"
    if not path.exists():
        pytest.skip("no mock OM4 data: run `uv run pytest tests/test_trainer.py`")
    return path


@pytest.mark.parametrize(
    "model, objective",
    [
        # Patch 2, one downward stage, window 15: the 1° grid in whole windows.
        (
            {
                **TINY,
                "type": "otter",
                "window": 15,
                "feedforward": {"type": "moe", "experts": 3, "k": 1},
            },
            {"type": "rollout_with_aux"},
        ),
        (
            {
                "type": "samudra_swin",
                "unet": TINY_UNET,
                "swin_levels": [2],  # 45x90, which a 15-cell window divides.
                "swin_head_dim": 4,
            },
            {"type": "rollout"},
        ),
    ],
    ids=["otter_moe", "samudra_swin"],
)
def test_the_registered_types_train_and_forecast_from_a_config(
    model, objective, mock_om4, tmp_path
):
    with open(ROOT / "tests" / "configs" / "train_default.yaml") as f:
        values = yaml.safe_load(f)
    values["plugins"] = ["otter"]
    values["model"] = model
    values["objective"] = objective
    values["data"]["input_steps"] = 2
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
        forecast = trainer.model.forecast(trainer.data, steps=1)

    assert forecast.sizes["time"] == 1
    assert bool(forecast.thetao.notnull().any())
    swins = [m for m in trainer.model.modules() if isinstance(m, SwinBlock)]
    # Started as the identity, the U-Net's Swin blocks still learn.
    assert all(b.first.attn.proj.weight.any() for b in swins)
