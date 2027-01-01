# SPDX-FileCopyrightText: 2026 Samudra Authors
#
# SPDX-License-Identifier: Apache-2.0

"""Contract tests of the pure-JEPA plugin, at toy size on the repo's mock data.

uv run pytest experiments/jepa/test_jepa.py -m "not cuda and not manual"
"""

import json
from contextlib import closing
from pathlib import Path

import jepa
import numpy as np
import pytest
import torch
import yaml

# tests/conftest.py, on pytest's pythonpath; mypy can't tell it from the
# repository's other conftest modules.
from conftest import (  # type: ignore[import-not-found,attr-defined]
    cache_dir,
    cached_data_source,
)

import samudra as sam
from samudra import ModelBatch
from samudra.config import TrainConfig
from samudra.curriculum import TrainStage
from samudra.train import build_trainer
from samudra.utils.multiton import MultitonScope

CONFIGS = Path(__file__).parent / "configs"
TRAIN, VAL = ("1975-08-15", "1975-10-20"), ("1975-10-25", "1975-12-25")
TINY = {
    "latent_channels": 4,
    "encoder_width": 4,
    "decoder_width": 4,
    "decoder_blocks": 1,
    "middle_dilations": [1, 2],
    "predictor": {
        "ch_width": [4, 4],
        "dilation": [1, 2],
        "n_layers": [1, 1],
        "core_block": {"norm": "instance", "upscale_factor": 1},
    },
}


@pytest.fixture(scope="module")
def mock_root(pytestconfig) -> Path:
    root = cache_dir(pytestconfig)
    cached_data_source(root, "mock-om4")
    return root / "mock-om4"


@pytest.fixture
def data(mock_root):
    with MultitonScope():
        yield sam.data.om4(
            prognostic="thermo_dynamic_5",
            forcing="tau_hfds",
            location=mock_root / "data.zarr",
            means=mock_root / "means.nc",
            stds=mock_root / "stds.nc",
            train=TRAIN,
            val=VAL,
            input_steps=2,
            loading=sam.config.CpuDataLoadingConfig(num_workers=0),
        )


def build(data, **objective):
    torch.manual_seed(0)
    emulator = jepa.PureJEPAConfig.model_validate(TINY).build(data)
    assert isinstance(emulator, jepa.PureJEPA)
    # The head starts at zero (a persistent latent), which would hide the
    # predictor from every gradient; start it elsewhere.
    torch.nn.init.normal_(emulator.network.head.weight, std=0.1)
    config = jepa.PureJEPAObjectiveConfig.model_validate(objective)
    return emulator, config.build(sam.losses.mse, data)


def first_batch(data, steps=2):
    window = sam.objective.Window(steps=steps, inputs=("time",))
    loaders = data.loaders(
        window,
        stage=TrainStage(0, steps, batch_size=2, gradient_accumulation_steps=1),
        val_batch_size=2,
        device=torch.device("cpu"),
        seed=0,
        distributed=None,
    )
    with closing(loaders):
        batch = next(iter(loaders.train))
    # The mock states are the same at every time once read as float32, so
    # give each sample and step its own, for VICReg's spread and the latent's
    # one-step change.
    noisy = ModelBatch(batch.ctx)
    for step in batch.steps:
        noise = torch.randn_like
        noisy.append(
            step.prognostic + noise(step.prognostic),
            step.forcing,
            step.label + noise(step.label),
            step.inputs,
        )
    return noisy


def trained(module):
    return {
        name
        for name, p in module.named_parameters()
        if p.grad is not None and p.grad.abs().sum() > 0
    }


@pytest.mark.parametrize(
    "term,learns",
    [
        ("latent", {"encoder", "predictor", "head"}),
        ("readout", {"decoder"}),
        ("vicreg_variance", {"encoder"}),
    ],
)
def test_each_loss_trains_only_its_own_parts_and_never_the_teacher(data, term, learns):
    weights = {"latent": 0.0, "readout": 0.0, "vicreg_variance": 0.0}
    emulator, objective = build(
        data, **{**weights, term: 1.0}, vicreg_covariance=0.0, vicreg_std_target=10.0
    )
    objective.loss(emulator, first_batch(data)).loss.backward()
    assert {name.split(".")[0] for name in trained(emulator.network)} == learns


@pytest.mark.parametrize("accumulation", [1, 2])
def test_the_teacher_moves_toward_the_encoder_once_per_optimizer_step(
    data, accumulation
):
    decay = 0.75
    emulator, objective = build(data, teacher_decay=decay)
    network = emulator.network
    # A teacher apart from the encoder, so a move per micro-batch would show.
    with torch.no_grad():
        for teacher in network.teacher.parameters():
            teacher.zero_()
    before = [p.detach().clone() for p in network.encoder.parameters()]
    trainer = sam.Trainer(
        emulator,
        objective,
        data,
        curriculum=sam.Curriculum.constant(
            length=2, batch_size=2, gradient_accumulation_steps=accumulation
        ),
        eval_with_ema=False,
        max_train_batches=accumulation,  # One optimizer step.
    )
    trainer.fit(epochs=1)

    after = list(network.encoder.parameters())
    assert any(not torch.equal(a, b) for a, b in zip(after, before))
    for teacher, new in zip(network.teacher.parameters(), after):
        torch.testing.assert_close(teacher, (1 - decay) * new)


def test_the_free_run_reads_only_the_latent(data):
    emulator, _ = build(data)
    emulator.eval()
    batch = first_batch(data)
    first = batch[0]
    state = emulator.start(first.prognostic, batch.ctx)
    garbage = sam.RolloutState(torch.randn_like(state.history), state.memory)
    with torch.no_grad():
        a, _ = emulator.step(state, first.forcing, batch.ctx, **first.inputs)
        b, _ = emulator.step(garbage, first.forcing, batch.ctx, **first.inputs)
    torch.testing.assert_close(a, b, rtol=0, atol=0)


def test_the_arms_differ_only_in_rollout_length():
    def load(name):
        with open(CONFIGS / name) as f:
            return yaml.safe_load(f)

    pj1, pj3 = load("pj1.yaml"), load("pj3.yaml")
    assert (pj1.pop("steps"), pj3.pop("steps")) == (36, 72)
    assert pj1["experiment"].pop("name") != pj3["experiment"].pop("name")
    assert pj1 == pj3


def test_an_arm_config_trains_and_forecasts_on_mock_data(mock_root, tmp_path):
    mock_data = {
        "sources": [
            {
                "type": "om4",
                "prognostic_vars_key": "thermo_dynamic_5",
                "boundary_vars_key": "tau_hfds",
                "train_time": {"start": TRAIN[0], "end": TRAIN[1]},
                "val_time": {"start": VAL[0], "end": VAL[1]},
                "data_location": "data.zarr",
                "data_means_location": "means.nc",
                "data_stds_location": "stds.nc",
            }
        ],
        "loading": {"type": "cpu", "num_workers": 0},
        "input_steps": 2,
        "output_steps": 1,
    }
    rollout = {"days": [10], "frequency": 1, "steps_forward": 1}
    cfg = TrainConfig.from_yaml_and_cli(
        [
            str(CONFIGS / "pj3.yaml"),
            *("--experiment.data_root", str(mock_root)),
            *("--experiment.base_output_dir", str(tmp_path)),
            *("--data", json.dumps(mock_data)),
            *("--model", json.dumps({"type": "pure_jepa", **TINY})),
            *("--rollout_validation", json.dumps(rollout)),
            *("--steps", "2", "--epochs", "1", "--debug", "true"),
            *("--backend", "cpu"),
        ]
    )
    with MultitonScope():
        trainer = build_trainer(cfg)
        trainer.fit()
        assert isinstance(trainer.data, sam.OceanData)
        forecast = trainer.model.forecast(trainer.data, steps=2)
    assert isinstance(trainer.model, jepa.PureJEPA)
    assert isinstance(trainer.objective, jepa.PureJEPAObjective)
    assert forecast.sizes["time"] == 2
    assert bool(forecast.thetao.notnull().any())
    assert np.isfinite(forecast.to_array().fillna(0).values).all()
