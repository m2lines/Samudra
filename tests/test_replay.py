# SPDX-FileCopyrightText: 2026 Samudra Authors
#
# SPDX-License-Identifier: Apache-2.0

from typing import cast

import pydantic
import pytest
import torch

from samudra.config import ReplayConfig
from samudra.datasets import ModelBatch, TorchBatchLoader
from samudra.models.base import BaseModel
from samudra.replay import (
    ReplayBuffer,
    ReplayCursor,
    load_replay_buffer,
    save_replay_buffer,
    train_replay_batch,
)
from samudra.train import Trainer
from samudra.utils.ctx import BatchGrid
from samudra.utils.multiton import MultitonScope

NO_GRID = cast(BatchGrid, None)


def plan(buffer: ReplayBuffer, num_batches: int = 1, **kwargs):
    args = dict(
        batch_size=2,
        num_seeds=100,
        window_step=3,
        max_lead_steps=3,
        refresh_every_n_batches=1000,
    )
    return buffer.plan(num_batches=num_batches, **(args | kwargs))


def test_plan_advances_cursors_restarts_at_cap_and_refreshes():
    buffer = ReplayBuffer(buffer_size=4, seed=0)
    plans = plan(buffer, num_batches=40, refresh_every_n_batches=4)

    # Planning fills the buffer with truth seeds but does not advance it.
    assert all(cursor.lead == 0 for cursor in buffer.cursors)
    assert buffer.states == [None] * 4

    cursors = list(buffer.cursors)
    for index, batch in enumerate(plans):
        assert len(set(batch.slots)) == 2
        assert batch.cursors == tuple(cursors[slot] for slot in batch.slots)
        assert batch.window_indices == tuple(c.seed + 3 * c.lead for c in batch.cursors)
        for slot, cursor in zip(batch.slots, batch.cursors, strict=True):
            after = batch.updates[slot]
            if cursor.lead + 1 < 3:
                assert after == ReplayCursor(cursor.seed, cursor.lead + 1)
            else:
                assert after.lead == 0
        refreshed = set(batch.updates) - set(batch.slots)
        assert len(refreshed) == (2 if (index + 1) % 4 == 0 else 0)
        assert all(batch.updates[slot].lead == 0 for slot in refreshed)
        cursors = [batch.updates.get(slot, c) for slot, c in enumerate(cursors)]
    assert max(c.lead for batch in plans for c in batch.cursors) == 2


def test_commit_stores_states_only_for_advanced_entries():
    buffer = ReplayBuffer(buffer_size=2, seed=0)
    (first,) = plan(buffer)
    buffer.commit(first, torch.arange(2.0).reshape(2, 1, 1, 1))
    assert [cursor.lead for cursor in buffer.cursors] == [1, 1]
    for row, slot in enumerate(first.slots):
        state = buffer.states[slot]
        assert state is not None and state.item() == row

    (second,) = plan(buffer, max_lead_steps=2)
    buffer.commit(second, torch.ones(2, 1, 1, 1))
    assert [cursor.lead for cursor in buffer.cursors] == [0, 0]
    assert buffer.states == [None, None]
    assert buffer.batches_trained == 2

    with pytest.raises(RuntimeError, match="planned order"):
        buffer.initial_batch(second, ModelBatch(NO_GRID))


def test_state_dict_round_trip_reproduces_plans():
    buffer = ReplayBuffer(buffer_size=3, seed=1)
    buffer.commit(plan(buffer)[0], torch.randn(2, 1, 1, 1))
    restored = ReplayBuffer(buffer_size=3, seed=2)
    restored.load_state_dict(buffer.state_dict())
    assert plan(restored, num_batches=5) == plan(buffer, num_batches=5)


def test_restored_buffer_rejects_other_training_windows():
    identity = {"times": ["1975-08-15", "1975-08-20"], "stride": 1}
    buffer = ReplayBuffer(buffer_size=3, seed=1)
    buffer.bind_windows(identity)
    restored = ReplayBuffer(buffer_size=3, seed=2)
    restored.load_state_dict(buffer.state_dict())
    restored.bind_windows(dict(identity))
    with pytest.raises(ValueError, match=r"different training windows \(times"):
        restored.bind_windows(identity | {"times": ["1975-08-20", "1975-08-25"]})
    with pytest.raises(ValueError, match=r"different training windows \(stride"):
        restored.bind_windows(identity | {"stride": 2})


class ScalarRecurrence(BaseModel):
    def __init__(self, gradient_detach_interval: int):
        super().__init__(2, 1, 1, False, 1, "circular", gradient_detach_interval)
        self.weight = torch.nn.Parameter(torch.tensor(2.0))

    def forward_once(self, prognostic, boundary, ctx):
        return self.weight * prognostic


@pytest.mark.parametrize("detach_interval,gradient", [(0, 1252.0), (1, 340.0)])
def test_train_replay_batch_chains_gradients_from_replay_state(
    detach_interval, gradient
):
    model = ScalarRecurrence(detach_interval)
    buffer = ReplayBuffer(buffer_size=1, seed=0)
    buffer.cursors = [ReplayCursor(seed=0, lead=1)]
    buffer.states = [torch.ones(1, 1, 1)]
    (replay_plan,) = plan(buffer, batch_size=1)
    batch = ModelBatch(NO_GRID)
    for _ in range(4):
        # Truth initial state 5 must be replaced by the stored state 1.
        batch.append(
            torch.full((1, 1, 1, 1), 5.0),
            torch.ones(1, 1, 1, 1),
            torch.zeros(1, 1, 1, 1),
        )

    def loss_fn(prediction, label, ctx):
        return (prediction - label).square().mean(dim=(0, 2, 3))

    output = train_replay_batch(model, batch, buffer, replay_plan, loss_fn)

    assert output.loss.item() == 4 + 16 + 64 + 256
    output.loss.backward()
    assert model.weight.grad is not None
    assert model.weight.grad.item() == gradient
    # The first prediction is written back, detached, one step older.
    assert buffer.cursors == [ReplayCursor(seed=0, lead=2)]
    (state,) = buffer.states
    assert state is not None and state.item() == 2.0
    assert not state.requires_grad


def test_saved_buffer_loads_only_for_its_epoch(tmp_path):
    buffer = ReplayBuffer(buffer_size=3, seed=1)
    buffer.commit(plan(buffer)[0], torch.randn(2, 1, 1, 1))
    path = tmp_path / "replay_buffer_rank0.pt"
    save_replay_buffer(buffer, path, epoch=4)
    assert list(tmp_path.iterdir()) == [path]

    stale = ReplayBuffer(buffer_size=3, seed=2)
    assert not load_replay_buffer(stale, path, epoch=5)
    assert not load_replay_buffer(stale, tmp_path / "missing.pt", epoch=4)
    assert stale.cursors == []

    restored = ReplayBuffer(buffer_size=3, seed=2)
    assert load_replay_buffer(restored, path, epoch=4)
    assert restored.cursors == buffer.cursors
    assert restored.batches_trained == 1


def test_replay_config_validation():
    with pytest.raises(pydantic.ValidationError, match="one fewer"):
        ReplayConfig(max_lead_steps=[3, 5], max_lead_transition=[])
    with pytest.raises(pydantic.ValidationError, match="increasing"):
        ReplayConfig(max_lead_steps=[5, 3], max_lead_transition=[2])
    with pytest.raises(pydantic.ValidationError, match="increasing"):
        ReplayConfig(max_lead_steps=[3, 5, 7], max_lead_transition=[4, 4])
    with pytest.raises(pydantic.ValidationError, match="positive"):
        ReplayConfig(max_lead_steps=[0, 3], max_lead_transition=[2])
    for epoch in (-1, 0, 1):
        with pytest.raises(pydantic.ValidationError, match="at least 2"):
            ReplayConfig(max_lead_steps=[3, 5], max_lead_transition=[epoch])


@pytest.mark.parametrize(
    "data_source,config_name",
    [("mock-om4", "train_default_2step.yaml")],
    indirect=True,
)
@pytest.mark.parametrize(
    "overrides,message",
    [
        ({"steps": [1, 2], "step_transition": [2]}, "single rollout length"),
        ({"data_stride": [1, 2]}, "single data source and data_stride"),
        ({"replay": {"buffer_size": 1}, "batch_size": 2}, "at least batch_size"),
    ],
)
def test_train_config_rejects_unsupported_replay_setups(
    train_config, overrides, message
):
    config = train_config.model_dump() | {"replay": {}} | overrides
    with pytest.raises(pydantic.ValidationError, match=message):
        type(train_config).model_validate(config)


@pytest.mark.parametrize("backend", ["cpu"], indirect=True)
@pytest.mark.parametrize(
    "data_source,config_name",
    [("mock-om4", "train_default_2step.yaml")],
    indirect=True,
)
def test_replay_training_and_resume(train_config):
    train_config.epochs = 1
    train_config.data.loading.num_workers = 0
    train_config.replay = ReplayConfig(
        buffer_size=2,
        max_lead_steps=[3, 4],
        max_lead_transition=[2],
        refresh_every_n_batches=100,
    )
    with MultitonScope():
        trainer = Trainer(train_config)
        trainer.init_data_loaders(cur_step=2)
        assert trainer.replay_sampler is not None
        assert isinstance(trainer.train_loader, TorchBatchLoader)
        trainer.replay_sampler.set_epoch(1)
        # Each loaded batch holds the truth window at its entry's current time.
        for replay_plan, batch in zip(
            trainer.replay_sampler.plans, trainer.train_loader, strict=True
        ):
            (window,) = replay_plan.window_indices
            expected = trainer.train_loader[window]
            for step in range(2):
                torch.testing.assert_close(batch[step], expected[step])
        trainer.run()
        buffer = trainer.replay_buffer
        assert buffer is not None and trainer.replay_sampler is not None
        assert buffer.batches_trained == len(trainer.replay_sampler) >= 2
        # Batches started from stored predictions, and states exist iff lead > 0.
        assert max(c.lead for p in trainer.replay_sampler.plans for c in p.cursors) == 2
        for cursor, state in zip(buffer.cursors, buffer.states, strict=True):
            assert (state is None) == (cursor.lead == 0)
        saved_cursors = list(buffer.cursors)

    train_config.resume_ckpt_path = str(trainer.ckpt_paths.latest_checkpoint_path)
    train_config.epochs = 2
    with MultitonScope():
        resumed = Trainer(train_config)
        assert resumed.replay_buffer is not None
        assert resumed.replay_buffer.cursors == saved_cursors
        resumed.run()
        assert resumed.replay_sampler is not None
        assert resumed.replay_sampler.max_lead_steps(2) == 4
        assert resumed.replay_buffer.batches_trained == 2 * buffer.batches_trained

    # The same buffer is refused once the training period no longer matches it.
    shifted = train_config.model_dump()
    shifted["data"]["sources"][0]["train_time"]["start"] = "1975-08-20"
    shifted["resume_ckpt_path"] = str(resumed.ckpt_paths.latest_checkpoint_path)
    shifted["epochs"] = 3
    with MultitonScope():
        moved = Trainer(type(train_config).model_validate(shifted))
        with pytest.raises(ValueError, match=r"different training windows \(times"):
            moved.init_data_loaders(cur_step=2)
