# SPDX-FileCopyrightText: 2026 Samudra Authors
#
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from samudra.utils.schedule import (
    CosineSchedulerConfig,
    CosineWithTailSchedulerConfig,
    CosineWithWarmupConfig,
    LinearCooldownSchedulerConfig,
)


def no_updates(epochs):
    raise AssertionError("an epoch schedule doesn't count updates")


def lr_histories(scheduler_config, initial_lrs, epochs):
    """Each parameter group's learning rate at each of ``epochs`` steps."""
    optimizer = torch.optim.SGD(
        [{"params": [torch.zeros(1)], "lr": lr} for lr in initial_lrs]
    )
    scheduler = scheduler_config.build(
        optimizer, scheduler_config.length(epochs, no_updates)
    )
    histories: list[list[float]] = [[] for _ in initial_lrs]
    for _ in range(epochs):
        for history, group in zip(histories, optimizer.param_groups, strict=True):
            history.append(group["lr"])
        optimizer.step()
        scheduler.step()
    return histories


def simulate_lr_history(scheduler_config, initial_lr, epochs):
    return lr_histories(scheduler_config, [initial_lr], epochs)[0]


def test_cosine_with_tail_holds_constant_lr():
    """Test that LR is held constant for tail_epochs after cosine schedule completes.

    The scheduler should:
    1. Run cosine annealing from initial_lr to tail_lr for (total_epochs - tail_epochs)
    2. Hold LR constant at tail_lr for the final tail_epochs
    """
    initial_lr = 0.01
    tail_lr = 0.001
    tail_epochs = 10
    total_epochs = 50

    scheduler_config = CosineWithTailSchedulerConfig(
        tail_lr=tail_lr, tail_epochs=tail_epochs
    )
    lr_history = simulate_lr_history(scheduler_config, initial_lr, total_epochs)

    cosine_epochs = total_epochs - tail_epochs

    tail_lrs = lr_history[cosine_epochs:]
    # The last 10 epochs should all have the same LR value
    for i, lr in enumerate(tail_lrs):
        assert abs(lr - tail_lr) < 1e-7, (
            f"LR at tail epoch {i} ({lr}) doesn't match first tail LR ({tail_lr})"
        )

    # cosine_epochs should start at initial_lr and end at tail_lr, be monotonically decreasing
    assert lr_history[0] == initial_lr, (
        f"LR at start of cosine schedule ({lr_history[0]}) doesn't match initial LR ({initial_lr})"
    )
    assert lr_history[-1] == tail_lr, (
        f"LR at end of cosine schedule ({lr_history[-1]}) doesn't match tail LR ({tail_lr})"
    )
    assert all(lr_history[i] > lr_history[i + 1] for i in range(cosine_epochs - 1)), (
        "LRs are not monotonically decreasing"
    )


def test_cosine__larger_target_than_total__stops_early():
    """Test for a 'kill-switch'-like feature for the learning rate schedule.

    Users should be able to set 'epochs' to a low number and 'target_epochs' to a
    large number, and the LR schedule should take shape as if there were the larger
    number of epochs, but actually end earlier.

    This is useful, for example, to launch experiments with a shorter number of epochs
    than a full training run.
    """
    target_epochs = 70
    total_epochs = 7
    initial_lr = 0.01

    scheduler_config = CosineSchedulerConfig(
        target_epochs=target_epochs,
    )

    # stop early (at (7)).
    lr_history = simulate_lr_history(scheduler_config, initial_lr, total_epochs)
    # do the full LR schedule across all (70) epochs.
    base_lr_history = simulate_lr_history(scheduler_config, initial_lr, target_epochs)

    # Ensure that the full cosine schedule decreases as expected.
    assert base_lr_history[0] / 20 > base_lr_history[-1], (
        "Base learning rate needs to significantly decrease."
    )

    # Ensure cosine schedule's monotonically decreasing property holds
    last_lr = float("inf")
    for lr in lr_history:
        assert last_lr >= lr, "Learning rate needs to be monotonically decreasing"
        last_lr = lr

    assert len(lr_history) == total_epochs

    for short_lr, base_lr in zip(lr_history, base_lr_history):
        assert short_lr == base_lr, (
            "Shortened schedule should be the same shape as standard LR schedule"
        )


def test_cosine_resume_preserves_full_search_horizon():
    """A promoted rung resumes without restoring a short cosine horizon."""
    parameter = torch.nn.Parameter(torch.tensor(0.0))
    first_optimizer = torch.optim.SGD([parameter], lr=1e-3)
    config = CosineSchedulerConfig(target_epochs=3)
    first = config.build(first_optimizer, config.length(1, no_updates))
    first_optimizer.step()
    first.step()

    resumed_parameter = torch.nn.Parameter(torch.tensor(0.0))
    resumed_optimizer = torch.optim.SGD([resumed_parameter], lr=1e-3)
    resumed = config.build(resumed_optimizer, config.length(3, no_updates))
    resumed.load_state_dict(first.state_dict())

    assert resumed.state_dict()["T_max"] == 3


def test_cosine_with_warmup():
    """Test for linearly increasing "warmup" before cosine annealing learning rate."""
    warmup_lr = 0.001
    warmup_epochs = 5
    target_lr = 0.01
    total_epochs = 25

    scheduler_config = CosineWithWarmupConfig(
        warmup_lr=warmup_lr, warmup_epochs=warmup_epochs
    )
    lr_history = simulate_lr_history(scheduler_config, target_lr, total_epochs)

    assert max(lr_history) == target_lr, "The peak LR should be the target LR"
    last_lr = -1
    for i, lr in enumerate(lr_history):
        if i <= warmup_epochs:
            assert last_lr <= lr, "During warmup, LR should increase"

        if i > warmup_epochs:
            assert last_lr > lr, "During cosine annealing, LR should decrease"

        last_lr = lr

    # Ensure that after warmup, the LR does actually decrease
    assert (top := lr_history[warmup_epochs + 1]) > (last := lr_history[-1]), (
        "LR must decrease after warmup"
    )
    assert top / 20 > last, "LR must decrease by a significant amount after warmup"


def test_linear_cooldown_reaches_final_rate():
    parameter = torch.nn.Parameter(torch.ones(()))
    optimizer = torch.optim.SGD([parameter], lr=1.0)
    config = LinearCooldownSchedulerConfig(final_lr=0.1)
    scheduler = config.build(optimizer, 3)
    rates = []
    for _ in range(3):
        rates.append(optimizer.param_groups[0]["lr"])
        optimizer.step()
        scheduler.step()
    assert rates == pytest.approx([0.7, 0.4, 0.1])
    assert optimizer.param_groups[0]["lr"] == pytest.approx(0.1)


def test_linear_cooldown_rejects_increasing_rate():
    optimizer = torch.optim.SGD([torch.nn.Parameter(torch.ones(()))], lr=0.1)
    with pytest.raises(ValueError, match="must not exceed"):
        LinearCooldownSchedulerConfig(final_lr=0.2).build(optimizer, 5)


@pytest.mark.parametrize(
    "config",
    [
        CosineSchedulerConfig(),
        CosineWithTailSchedulerConfig(tail_lr=1e-4, tail_epochs=3),
        CosineWithWarmupConfig(warmup_lr=1e-5, warmup_epochs=3),
        LinearCooldownSchedulerConfig(final_lr=1e-4),
    ],
    ids=lambda config: config.type,
)
def test_each_parameter_group_follows_the_schedule_from_its_own_rate(config):
    together = lr_histories(config, [0.1, 0.01], 10)
    alone = [lr_histories(config, [lr], 10)[0] for lr in (0.1, 0.01)]
    for group, expected in zip(together, alone, strict=True):
        assert group == pytest.approx(expected)


def test_a_per_step_schedule_counts_its_length_and_warmup_in_updates():
    config = CosineWithWarmupConfig(interval="step", warmup_lr=0.0, warmup_steps=4)
    length = config.length(2, updates_through=lambda epochs: 5 * epochs)
    assert length == 10
    optimizer = torch.optim.SGD([torch.zeros(1)], lr=1.0)
    scheduler = config.build(optimizer, length)
    rates = []
    for _ in range(length):
        rates.append(optimizer.param_groups[0]["lr"])
        optimizer.step()
        scheduler.step()
    assert rates[:5] == pytest.approx([0.0, 0.25, 0.5, 0.75, 1.0])
    assert optimizer.param_groups[0]["lr"] == pytest.approx(0.0, abs=1e-12)


@pytest.mark.parametrize(
    "fields",
    [
        {"interval": "step"},
        {"interval": "step", "warmup_steps": 4, "warmup_epochs": 2},
        {"warmup_steps": 4},
    ],
)
def test_a_warmup_is_counted_in_the_schedules_interval(fields):
    with pytest.raises(ValueError, match="warmup"):
        CosineWithWarmupConfig(**fields)


@pytest.mark.parametrize("warmup", [10, 11])
def test_a_warmup_must_leave_room_for_the_cooldown(warmup):
    config = CosineWithWarmupConfig(interval="step", warmup_steps=warmup)
    optimizer = torch.optim.SGD([torch.zeros(1)], lr=1.0)
    with pytest.raises(ValueError, match="shorter than the schedule"):
        config.build(optimizer, 10)
