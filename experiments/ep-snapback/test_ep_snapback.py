# SPDX-FileCopyrightText: 2026 Samudra Authors
#
# SPDX-License-Identifier: Apache-2.0

"""Contract tests for the plugins in ep_snapback.py.

Run from the repository root:

    PYTHONPATH=experiments/ep-snapback uv run pytest experiments/ep-snapback
"""

import pathlib
import sys

import ep_snapback as ep
import pytest
import torch

import samudra as sam
from samudra import ModelBatch
from samudra.config import TrainConfig
from samudra.train import build_trainer
from samudra.utils.multiton import MultitonScope

HERE = pathlib.Path(__file__).parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO))  # For the repository's test data.
from tests.conftest import TEST_CONFIGS_DIR, cache_dir, cached_data_source  # noqa: E402


def grid(mask: list[list[bool]]) -> sam.StepContext:
    """One surface channel on a grid of unit-area cells."""
    wet = torch.tensor([mask])
    lat = torch.linspace(-10.0, 10.0, wet.shape[1])
    lon = torch.arange(wet.shape[2]) * (360.0 / wet.shape[2])
    return sam.StepContext(
        geometry=sam.Geometry.from_grid(
            lat=lat,
            lon=lon,
            wet=wet,
            thickness=[10.0],
            grid_type="gaussian",
            area=torch.ones(wet.shape[1:]),
        ),
        variables=sam.Variables.of(
            prognostic=["x"], forcing=["f"], input_steps=1, output_steps=1
        ),
        grid=sam.BatchGrid((lat, lon), (lat, lon)),
    )


ALL_WET = grid([[True, True], [True, True]])


class PlusOne(torch.nn.Module):
    """The data's dynamics (each step adds 1) with a constant error ``b``."""

    def __init__(self, b: float) -> None:
        super().__init__()
        self.b = torch.nn.Parameter(torch.tensor(b))

    def forward(self, prognostic, forcing, ctx):
        return prognostic + 1 + self.b


def rollout_loss(objective, steps: int, b: float) -> tuple[torch.Tensor, torch.Tensor]:
    """The loss of a rollout over data u_k = k, and its gradient in ``b``."""
    network = PlusOne(b)
    emulator = sam.Emulator(network, out_channels=1, input_steps=1, output_steps=1)
    batch = ModelBatch(ALL_WET)
    for k in range(steps):
        state = torch.full((1, 1, 2, 2), float(k))
        batch.append(state, torch.zeros(1, 1, 2, 2), state + 1)
    loss = objective.loss(emulator, batch).loss
    loss.backward()
    assert network.b.grad is not None
    return loss.detach(), network.b.grad


@pytest.mark.parametrize("steps", [1, 2, 3])
def test_error_persistence_grades_each_step_on_its_own_increment(steps):
    # A constant one-step error b accumulates to k·b by step k. Snap back
    # charges the accumulated error, error persistence only each step's own.
    b = 0.5
    ep_loss, _ = rollout_loss(
        ep.LabelledRollout(sam.losses.mse, error_persistence=True), steps, b
    )
    snap_loss, _ = rollout_loss(sam.objective.Rollout(sam.losses.mse), steps, b)

    assert ep_loss == pytest.approx(steps * b**2)
    assert snap_loss == pytest.approx(sum((k * b) ** 2 for k in range(1, steps + 1)))


def test_error_persistence_labels_move_with_the_model_s_state():
    # Undetached, each step's error is b, so the gradient of 3b² is 6b. A
    # detached shift would leave step k's error depending on (1 + k)·b.
    b = 0.5
    _, grad = rollout_loss(
        ep.LabelledRollout(sam.losses.mse, error_persistence=True), 3, b
    )

    assert grad == pytest.approx(6 * b)


def test_a_perfect_prediction_costs_nothing_and_land_is_ignored():
    ctx = grid([[True, False], [True, True]])
    state = torch.tensor([[[[1.0, torch.nan], [2.0, 3.0]]]])
    multiscale = ep.MultiscaleLoss("mse", {"global": 1.0, 1: 1.0})
    penalty = penalty_for_one_level(weight=1.0, scale=1.0)

    assert multiscale(state, state, ctx).item() == 0
    cost, _ = penalty([penalty.signed_errors(state, state, ctx)])
    assert cost.item() == 0


def test_the_global_block_charges_a_shared_error_by_cell_count_and_not_a_cancelling_one():
    b = 0.1
    label = torch.zeros(1, 1, 2, 2)
    multiscale = ep.MultiscaleLoss("mse", {"global": 1.0})
    shared = torch.full((1, 1, 2, 2), b)
    cancelling = torch.tensor([[[[b, -b], [-b, b]]]])

    # The cell MSE is b² either way; four cells share the error in one.
    assert multiscale(shared, label, ALL_WET).item() == pytest.approx(b**2 + 4 * b**2)
    assert multiscale(cancelling, label, ALL_WET).item() == pytest.approx(b**2)


def penalty_for_one_level(weight: float, scale: float, std: float = 1.0):
    """A penalty on one channel, one 10 m level and one band."""
    return ep.BandBiasPenalty(
        channels=[0],
        std=[std],
        dz=[10.0],
        band_edges_m=[0.0],
        num_prognostic=1,
        weight=weight,
        scale=scale,
    )


def test_band_bias_squares_the_rollout_mean_signed_error():
    # In normalized units e, which the std converts to 2e of the variable.
    e, steps, weight, scale = 0.25, 4, 3.0, 0.1
    penalty = penalty_for_one_level(weight, scale, std=2.0)
    label = torch.zeros(1, 1, 2, 2)

    def cost(errors):
        cost, mean_error = penalty(
            [penalty.signed_errors(label + err, label, ALL_WET) for err in errors]
        )
        return cost.item(), mean_error.item()

    assert cost([e] * steps) == pytest.approx(
        (weight * steps * (2 * e / scale) ** 2, 2 * e)
    )
    assert cost([e, -e] * (steps // 2)) == pytest.approx((0, 0), abs=1e-12)


@pytest.fixture(scope="module")
def mock_data_root(pytestconfig) -> pathlib.Path:
    source = cached_data_source(cache_dir(pytestconfig), "mock-om4")
    return cache_dir(pytestconfig) / source.name


@pytest.mark.parametrize(
    "objective,loss",
    [
        ("error_persistence", "mse"),
        (
            "rollout",
            {"type": "multiscale", "scales": [{"block": "global"}, {"block": 2}]},
        ),
        ({"type": "band_bias", "weight": 1.0, "band_edges_m": [0.0, 10.0]}, "mse"),
    ],
    ids=["error_persistence", "multiscale", "band_bias"],
)
def test_each_plugin_trains_on_mock_data(objective, loss, mock_data_root, tmp_path):
    cfg = TrainConfig.from_yaml_and_cli(
        [
            str(TEST_CONFIGS_DIR / "train_default_2step.yaml"),
            "--experiment.data_root",
            str(mock_data_root),
            "--experiment.base_output_dir",
            str(tmp_path),
            "--backend",
            "cpu",
        ]
    )
    cfg = TrainConfig.model_validate(
        {**cfg.model_dump(), "objective": objective, "loss": loss}
    )
    with MultitonScope():
        trainer = build_trainer(cfg)
        before = [p.detach().clone() for p in trainer.model.parameters()]
        trainer.probe_optimizer_step()

    after = list(trainer.model.parameters())
    assert all(torch.isfinite(p).all() for p in after)
    assert any(not torch.equal(a, b) for a, b in zip(before, after, strict=True))


@pytest.mark.parametrize(
    "name",
    ["base", "snap_back", "snap_back_multiscale", "snap_back_band_bias", "eval"],
)
def test_the_experiment_s_configs_load(name):
    kind = sam.config.EvalConfig if name == "eval" else TrainConfig
    kind.from_yaml(HERE / "configs" / f"{name}.yaml")
