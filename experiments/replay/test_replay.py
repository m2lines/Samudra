# SPDX-FileCopyrightText: 2026 Samudra Authors
#
# SPDX-License-Identifier: Apache-2.0

"""Contract tests for the replay plugin in replay.py.

Run from the repository root:

    PYTHONPATH=experiments/replay uv run pytest experiments/replay -m "not cuda and not manual"
"""

import contextlib
import pathlib
import sys
from collections.abc import Iterator
from typing import Any

import pytest
import replay
import torch

import samudra as sam
from samudra.config import EvalConfig, TrainConfig
from samudra.datasets import encode_times
from samudra.objective import Rollout, Window
from samudra.train import Trainer, build_trainer
from samudra.utils.multiton import MultitonScope
from samudra.utils.train_progress import TrainBatchProgress

HERE = pathlib.Path(__file__).parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO))  # For the repository's test data.
from tests.conftest import TEST_CONFIGS_DIR, cache_dir, cached_data_source  # noqa: E402


@pytest.fixture(scope="module")
def mock_data_root(pytestconfig) -> pathlib.Path:
    source = cached_data_source(cache_dir(pytestconfig), "mock-om4")
    return cache_dir(pytestconfig) / source.name


def mock_config(data_root: pathlib.Path, output: pathlib.Path, **changes: Any):
    """The repository's 2-step test config on mock OM4 data, with ``changes``."""
    cfg = TrainConfig.from_yaml_and_cli(
        [
            str(TEST_CONFIGS_DIR / "train_default_2step.yaml"),
            "--experiment.data_root",
            str(data_root),
            "--experiment.base_output_dir",
            str(output),
            "--backend",
            "cpu",
        ]
    )
    values = cfg.model_dump()
    values["data"]["loading"]["num_workers"] = 0
    return TrainConfig.model_validate({**values, **changes})


def replay_of(trainer: Trainer) -> replay.Replay:
    assert isinstance(trainer.objective, replay.Replay)
    return trainer.objective


@contextlib.contextmanager
def trainer_in_stage_1(cfg: TrainConfig) -> Iterator[Trainer]:
    with MultitonScope():
        trainer = build_trainer(cfg)
        trainer.init_data_loaders(trainer.curriculum.stage_at(1))
        try:
            yield trainer
        finally:
            trainer._close_loaders()


def test_replay_fraction_0_is_exactly_the_stock_rollout(mock_data_root, tmp_path):
    cfg = mock_config(
        mock_data_root, tmp_path, objective={"type": "replay", "replay_fraction": 0}
    )
    with trainer_in_stage_1(cfg) as trainer:
        objective = replay_of(trainer)
        batch = next(iter(trainer.train_loader))
        stock = Rollout(objective.loss_fn).loss(trainer.model, batch)
        output = objective.loss(trainer.model, batch)
        objective.after_batch(trainer.model, batch, output, progress(batch))

    assert torch.equal(output.loss_per_channel, stock.loss_per_channel)
    assert objective.buffer.cursors == []  # Nothing drawn, nothing read.
    assert output.metrics["mean_lead"].item() == 0


def progress(batch) -> TrainBatchProgress:
    """A batch's progress that ended in an update, as the trainer passes it."""
    return TrainBatchProgress(
        batch.counts(world_size=1), epoch=1, optimizer_stepped=True
    )


def place_entries(objective: replay.Replay, cursors: list[replay.Cursor], state):
    """Fill the buffer with ``cursors``; entries past lead 0 store ``state``."""
    objective.buffer.cursors = list(cursors)
    objective.buffer.states = [None if c.lead == 0 else state.clone() for c in cursors]


def replay_trainer(mock_data_root, tmp_path, cap: int):
    """Two rows a batch, both replayed from a buffer of exactly two entries."""
    cfg = mock_config(
        mock_data_root,
        tmp_path,
        batch_size=2,
        objective={
            "type": "replay",
            "buffer_size": 2,
            "replay_fraction": 1.0,
            "max_lead_steps": [cap],
            "refresh_every": None,
        },
    )
    return trainer_in_stage_1(cfg)


class Timed(sam.Emulator):
    """An emulator that asks for each step's ``time``, which it ignores.

    The mock data's values don't vary in time once in float32, so the tests
    tell windows apart by the times the loader attaches to each step.
    """

    inputs = ("time",)

    def predict(self, state, forcing, ctx, **inputs):
        return super().predict(state, forcing, ctx)


def test_a_replayed_row_is_the_stored_state_and_the_truth_k_steps_after_it(
    mock_data_root, tmp_path
):
    with replay_trainer(mock_data_root, tmp_path, cap=3) as trainer:
        objective, model = replay_of(trainer), trainer.model
        timed = Timed(
            model.network,
            out_channels=model.out_channels,
            input_steps=model.input_steps,
            output_steps=model.output_steps,
            target=model.target,
        )
        window = Window(steps=2, inputs=timed.inputs)
        loaders = trainer.data.loaders(
            window,
            stage=sam.TrainStage(
                index=0, length=2, batch_size=2, gradient_accumulation_steps=1
            ),
            val_batch_size=1,
            device=torch.device("cpu"),
            seed=0,
            distributed=None,
        )
        try:
            batch = next(iter(loaders.train))
            # At replay_fraction 1 nothing of the loader's rows may remain.
            for step in batch:
                for tensor in step.tensors():
                    tensor.fill_(-1)
            objective._prepare(timed.inputs)
            stored = torch.full_like(batch[0].prognostic[0], 7.0)
            # Lead 0 restarts from truth; lead 2 from a state two steps on.
            cursors = [replay.Cursor(1, 0), replay.Cursor(0, 2)]
            place_entries(objective, cursors, stored)

            mixed, slots = objective.replay_batch(timed, batch)

            times = trainer.data.primary_source.time.values
            for row, slot in enumerate(slots):
                cursor = objective.buffer.cursors[slot]
                # Stride 1, one input and one output state per step: window w
                # starts at time w, and its step k predicts time w + 1 + k.
                w = cursor.seed + cursor.lead
                truth = loaders.train[w]
                start = stored if cursor.lead else truth[0].prognostic[0]
                assert torch.equal(mixed[0].prognostic[row], start)
                for k in range(len(batch)):
                    predicted = encode_times(times[w + 1 + k : w + 2 + k])
                    assert torch.equal(mixed[k].inputs["time"][row], predicted)
                    assert torch.equal(mixed[k].forcing[row], truth[k].forcing[0])
                    assert torch.equal(mixed[k].label[row], truth[k].label[0])
        finally:
            loaders.close()


def test_stored_states_are_detached_predictions_and_restart_at_the_cap(
    mock_data_root, tmp_path
):
    cap = 3
    with replay_trainer(mock_data_root, tmp_path, cap=cap) as trainer:
        objective, model = replay_of(trainer), trainer.model
        model.eval()  # So each row's prediction doesn't depend on the others.
        batch = next(iter(trainer.train_loader))
        objective._prepare(model.inputs)
        stored = torch.randn_like(batch[0].prognostic[0])
        # One entry will advance to lead 1, the other reaches the cap.
        before = [replay.Cursor(2, 0), replay.Cursor(0, cap - 1)]
        place_entries(objective, before, stored)

        output = objective.loss(model, batch)
        output.loss.backward()
        objective.after_batch(model, batch, output, progress(batch))

        advanced, capped = objective.buffer.cursors
        assert advanced == replay.Cursor(2, 1)
        assert capped.lead == 0 and objective.buffer.states[1] is None
        # The lead the batch reported is the buffer's after the commit.
        assert output.metrics["mean_lead"].item() == objective.buffer.mean_lead()

        state = objective.buffer.states[0]
        assert state is not None
        assert not state.requires_grad and state.grad_fn is None
        assert state.device.type == "cpu"
        truth = trainer.train_loader[2]
        with torch.no_grad():
            _, expected = model.step(
                model.start(truth[0].prognostic, truth.ctx), truth[0].forcing, truth.ctx
            )
        torch.testing.assert_close(state, expected.history[0].cpu())


def test_the_buffer_keeps_its_size_and_refreshes_as_many_entries_as_it_trains():
    buffer = replay.ReplayBuffer(4, seed=0)
    slots = buffer.draw(2, num_seeds=10)
    states = torch.ones(2, 1, 2, 2)
    buffer.commit(slots, states, advance=1, cap=5, num_seeds=10, refresh_every=None)
    others = [s for s in range(4) if s not in slots]

    # Every untrained entry is refreshed on a refresh batch: 2 trained, 2 others.
    buffer.commit(slots, states, advance=1, cap=5, num_seeds=10, refresh_every=2)

    assert len(buffer.cursors) == len(buffer.states) == 4
    assert [buffer.cursors[s].lead for s in slots] == [2, 2]
    assert all(buffer.cursors[s].lead == 0 for s in others)
    with pytest.raises(ValueError, match="can't draw 5 of 4"):
        buffer.draw(5, num_seeds=10)


def test_the_plugin_trains_a_step_on_mock_data(mock_data_root, tmp_path):
    cfg = mock_config(
        mock_data_root,
        tmp_path,
        objective={"type": "replay", "buffer_size": 1, "max_lead_steps": [3]},
    )
    with MultitonScope():
        trainer = build_trainer(cfg)
        before = [p.detach().clone() for p in trainer.model.parameters()]
        trainer.probe_optimizer_step()

    after = list(trainer.model.parameters())
    assert all(torch.isfinite(p).all() for p in after)
    assert any(not torch.equal(a, b) for a, b in zip(before, after, strict=True))
    buffer = replay_of(trainer).buffer
    assert buffer.cursors[0].lead == 1
    assert buffer.states[0] is not None


def test_the_arms_differ_only_in_objective_and_stages_and_the_eval_loads():
    control = TrainConfig.from_yaml(HERE / "configs" / "control.yaml")
    arm = TrainConfig.from_yaml(HERE / "configs" / "replay.yaml")
    EvalConfig.from_yaml(HERE / "configs" / "eval.yaml")

    assert isinstance(arm.objective, replay.ReplayObjectiveConfig)
    assert [s.length for s in arm.steps.stages] == [4, 4, 4]
    assert [s.length for s in control.steps.stages] == [4]
    differ = {"objective", "steps", "plugins", "plugin_sources", "experiment"}
    a, c = arm.model_dump(), control.model_dump()
    assert {k: v for k, v in a.items() if k not in differ} == {
        k: v for k, v in c.items() if k not in differ
    }
