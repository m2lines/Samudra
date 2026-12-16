# SPDX-FileCopyrightText: 2026 Samudra Authors
# SPDX-License-Identifier: Apache-2.0

"""Recipe integration: source exposure, post-training, resume and replay isolation."""

import random
from collections import Counter
from types import SimpleNamespace
from typing import Any, cast

import numpy as np
import pytest
import torch

from samudra.observations import training as baseline
from samudra.observations.config import ObservationTrainConfig
from samudra.observations.state import TrainingState


@pytest.fixture(autouse=True)
def small_cpu_pool():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def recipe(mix="om4-cm4-obs", **overrides):
    return ObservationTrainConfig.model_validate(
        {
            **ObservationTrainConfig.from_yaml("observations/train.yaml").model_dump(),
            "experiment": {"name": "test", "rand_seed": 7, "wandb": {}},
            "data": {"om4": "om4", "cm4": "cm4"},
            "pretrain_mix": mix,
            **overrides,
        }
    )


@pytest.mark.parametrize(
    "mix, main_counts",
    [
        ("obs", {"obs": 2000}),
        ("om4-obs", {"obs": 1000, "om4": 1000}),
        ("om4-cm4-obs", {"obs": 1000, "om4": 500, "cm4": 500}),
        ("om4-cm4", {"om4": 1000, "cm4": 1000}),
    ],
)
def test_default_recipe_allocates_exact_optimizer_updates(mix, main_counts):
    cfg = recipe(mix)
    assert Counter(cfg.source_at(i) for i in range(cfg.main_updates)) == main_counts
    assert all(
        cfg.source_at(i) == "obs" for i in range(cfg.main_updates, cfg.total_updates)
    )


class TinySources:
    names = ("obs", "om4", "cm4")
    obs = SimpleNamespace(device="cpu")

    def fresh_origin(self, source, rng):
        return int(rng.integers(100))

    def layout(self, source, origin, month):
        if month > 11:
            return None
        return dict(
            start_lead=6 * month,
            end_lead=6 * (month + 1),
            next_start_lead=6 * (month + 1),
        )

    def load(self, source, origin, month=0):
        return dict(
            **self.layout(source, origin, month),
            origin=origin,
            validity=torch.ones(1, 19, 2, 1, 1, dtype=torch.bool),
        )

    def auxiliary(self, source, origin, month, sample):
        return sample


def tiny_objective(
    model,
    data,
    source,
    sample,
    auxiliary,
    seed,
    *,
    cached=None,
    coverage=None,
    weights=None,
    keep_graph=False,
):
    marker = 1000 * (TinySources.names.index(source) + 1)
    if cached is not None:
        # A cached state from another source or month fails at its consumer.
        assert torch.equal(
            cached, torch.full_like(cached, marker + sample["start_lead"])
        )
    target = (
        sample["origin"] / 100
        + torch.rand(()).item()
        + random.random()
        + np.random.random()
        + (seed % 100) / 100
    )
    loss = (model.weight - target).square().mean()
    next_states = torch.full((1, 2, 1, 1, 1), float(marker + sample["next_start_lead"]))
    return loss, {"forecast": loss}, next_states


def make_state(cfg):
    random.seed(cfg.experiment.rand_seed)
    np.random.seed(cfg.experiment.rand_seed)
    torch.manual_seed(cfg.experiment.rand_seed)
    model = torch.nn.Linear(1, 1, bias=False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.learning_rate)
    return TrainingState(
        model,
        optimizer,
        TinySources.names,
        seed=cfg.experiment.rand_seed,
        config=cfg,
        ema_decay=cfg.ema_decay,
        faster_decay_at_start=cfg.faster_decay_at_start,
        replay_per_month=cfg.replay.per_month,
        replay_max_age=cfg.replay.max_age,
    )


def small_recipe(monkeypatch, mix="om4-cm4-obs", **overrides):
    monkeypatch.setattr(baseline, "objective", tiny_objective)
    return recipe(
        mix,
        **{
            "main_updates": 4,
            "post_training_updates": 2,
            "validation_freq": 2,
            "save_freq": 1,
            **overrides,
        },
    )


def validate(model):
    return {baseline.SELECTION_METRIC: float(model.weight.detach().square().mean())}


@pytest.mark.parametrize(
    "mix, main_counts",
    [
        ("om4-cm4-obs", {"obs": 2, "om4": 1, "cm4": 1}),
        ("om4-cm4", {"obs": 0, "om4": 2, "cm4": 2}),
    ],
)
def test_training_startup_populates_each_source_and_post_training_is_obs_only(
    monkeypatch, tmp_path, mix, main_counts
):
    cfg = small_recipe(monkeypatch, mix)
    state = make_state(cfg)
    records: list[dict[str, Any]] = []
    baseline.train(
        cfg,
        state,
        cast(baseline.Sources, TinySources()),
        tmp_path,
        {"pretrain_mix": mix},
        validate,
        records.append,
        stop_after=4,
    )
    assert {
        name: counts["updates"] for name, counts in state.exposure.items()
    } == main_counts
    if mix == "om4-cm4":
        assert state.pools["obs"].draw(state.updates) is None
    baseline.train(
        cfg,
        state,
        cast(baseline.Sources, TinySources()),
        tmp_path,
        {"pretrain_mix": mix},
        validate,
        records.append,
    )
    assert state.in_post_training and state.updates == 6
    assert (
        state.ema.num_updates == 2
    )  # Reset at post-training, retained for both obs updates.
    assert {name: counts["updates"] for name, counts in state.exposure.items()} == {
        **main_counts,
        "obs": main_counts["obs"] + 2,
    }
    for name, counts in state.exposure.items():
        assert counts["fresh"] == counts["updates"] * 4
        assert counts["replay"] == counts["updates"] * 4
        for entries in state.pools[name].entries.values():
            assert all(entry.source == name for entry in entries)
    assert state.optimizer.state[state.model.weight]["step"] == 6
    assert (tmp_path / "ckpt.pt").exists()
    assert (tmp_path / "best_validation_ckpt.pt").exists()
    assert (tmp_path / "main.pt").exists()
    assert (tmp_path / "endpoint.pt").exists()
    assert (tmp_path / "COMPLETE.json").exists()


@pytest.mark.parametrize("mix", ["om4-cm4-obs", "om4-cm4"])
@pytest.mark.parametrize("stop_after", [1, 4, 5])
@pytest.mark.parametrize("scheduler", [None, {"type": "cosine"}])
@pytest.mark.parametrize(
    "post_training_scheduler",
    [
        {"type": "linear_cooldown", "final_lr": 1e-6},
        {"type": "cosine_with_warmup", "warmup_epochs": 1, "warmup_lr": 1e-6},
    ],
)
def test_exact_resume_across_post_training_preserves_rng_optimizer_and_replay(
    monkeypatch, tmp_path, mix, stop_after, scheduler, post_training_scheduler
):
    cfg = small_recipe(
        monkeypatch,
        mix,
        scheduler=scheduler,
        post_training_scheduler=post_training_scheduler,
        post_training_learning_rate=5e-5,
    )
    manifest = {"pretrain_mix": mix}
    full_dir, resumed_dir = tmp_path / "full", tmp_path / "resumed"
    full_dir.mkdir()
    resumed_dir.mkdir()
    uninterrupted = make_state(cfg)
    full_records: list[dict[str, Any]] = []
    baseline.train(
        cfg,
        uninterrupted,
        cast(baseline.Sources, TinySources()),
        full_dir,
        manifest,
        validate,
        full_records.append,
    )
    prefix = make_state(cfg)
    resumed_records: list[dict[str, Any]] = []
    baseline.train(
        cfg,
        prefix,
        cast(baseline.Sources, TinySources()),
        resumed_dir,
        manifest,
        validate,
        resumed_records.append,
        stop_after=stop_after,
    )
    assert prefix.in_post_training == (stop_after > cfg.main_updates)
    restored = make_state(cfg)
    restored.restore(resumed_dir / "ckpt.pt", manifest)
    baseline.train(
        cfg,
        restored,
        cast(baseline.Sources, TinySources()),
        resumed_dir,
        manifest,
        validate,
        resumed_records.append,
    )
    torch.testing.assert_close(
        restored.model.weight, uninterrupted.model.weight, rtol=0, atol=0
    )
    assert resumed_records == full_records
    assert restored.exposure == uninterrupted.exposure
    assert restored.best_score == uninterrupted.best_score
    assert restored.ema == uninterrupted.ema
    left = restored.optimizer.state[restored.model.weight]
    right = uninterrupted.optimizer.state[uninterrupted.model.weight]
    for key in left:
        torch.testing.assert_close(left[key], right[key], rtol=0, atol=0)
    for name in TinySources.names:
        for _ in range(20):
            left_entry = restored.pools[name].draw(6)
            right_entry = uninterrupted.pools[name].draw(6)
            assert (left_entry.origin, left_entry.month, left_entry.start_lead) == (
                right_entry.origin,
                right_entry.month,
                right_entry.start_lead,
            )
            torch.testing.assert_close(
                left_entry.states, right_entry.states, rtol=0, atol=0
            )


def test_replay_objective_forecast_does_not_read_auxiliary_ocean_state():
    torch.manual_seed(21)
    names = [f"{v}_{i}" for v in ("uo", "vo", "thetao", "so") for i in range(19)] + [
        "zos"
    ]
    model_cfg = recipe("obs").model
    model_cfg.backbone.ch_width = [4]
    model_cfg.backbone.dilation = [1]
    model_cfg.backbone.n_layers = [1]
    model_cfg.activation_checkpointing = False
    model = model_cfg.build(names)
    height, width, steps = 6, 8, 2
    mask = torch.ones(77, height, width, dtype=torch.bool)
    lat = torch.linspace(-75, 75, height)
    lon = torch.arange(width) * (360 / width)
    phi, lam = torch.meshgrid(lat.deg2rad(), lon.deg2rad(), indexing="ij")
    context = torch.stack(
        (
            phi.cos() * lam.cos(),
            phi.cos() * lam.sin(),
            phi.sin(),
            torch.zeros_like(phi),
            torch.ones_like(phi),
        )
    )
    surface = torch.randn(1, 19 + steps, 2, height, width)
    sample: baseline.ForecastSample = dict(
        surface=surface,
        forcing=torch.randn(1, 19 + steps, 8, height, width),
        contexts=context[None, None].expand(1, 19 + steps, -1, -1, -1),
        mask=mask,
        validity=torch.ones_like(surface, dtype=torch.bool),
        month_weights=torch.ones(steps) / steps,
        start_lead=6,
        end_lead=8,
        next_start_lead=8,
    )
    captured = []

    def forecast_losses(prediction, unused, units):
        captured.append(prediction.detach().clone())
        error = prediction.square().mean()
        return dict(monthly_ts=error, sst=error, ssh=error)

    data: Any = SimpleNamespace(
        device="cpu",
        grid={"lat": lat},
        forecast_losses=forecast_losses,
        interior_loss=lambda prediction, sample: prediction.square().mean(),
    )
    cache = torch.randn(1, 2, 77, height, width, requires_grad=True)
    first_loss, first_parts, first_states = baseline.objective(
        model, data, "obs", sample, sample, 5, cached=cache
    )
    modified: baseline.ForecastSample = {**sample, "surface": sample["surface"] + 100}
    second_loss, second_parts, second_states = baseline.objective(
        model, data, "obs", sample, modified, 5, cached=cache
    )
    torch.testing.assert_close(captured[0], captured[1], rtol=0, atol=0)
    torch.testing.assert_close(first_states, second_states, rtol=0, atol=0)
    assert first_parts["reconstruction"] != second_parts["reconstruction"]
    second_loss.backward()
    assert cache.grad is None
    assert torch.isfinite(first_loss) and torch.isfinite(second_loss)
    assert not second_states.requires_grad


def test_annual_driver_initializes_once_and_never_reads_future_ocean():
    from samudra.observations.evaluate import complete_month_weights

    starts = np.datetime64("2013-11-01", "ns") + np.arange(73) * np.timedelta64(5, "D")
    ends = starts + np.timedelta64(5, "D")
    months, matrix = complete_month_weights(starts, ends)
    surface = torch.full((1, 92, 2, 1, 1), float("nan"))
    surface[:, :19] = 0
    trajectory = dict(
        interval_starts=starts,
        interval_ends=ends,
        months=months,
        month_matrix=matrix,
        raw_surface=torch.zeros(1, 73, 2, 1, 1),
        monthly_targets=torch.zeros(1, 12, 28, 1, 1),
        surface=surface,
        forcing=torch.zeros(1, 92, 8, 1, 1),
        contexts=torch.zeros(1, 92, 5, 1, 1),
        validity=torch.isfinite(surface),
    )
    profile_mask = torch.ones(28, 1, 1, dtype=torch.bool)
    profile_mask[0] = False
    data: Any = SimpleNamespace(
        std=torch.ones(77),
        area=torch.ones(1, 1),
        mask=torch.ones(77, 1, 1, dtype=torch.bool),
        ts_mask=profile_mask,
        device="cpu",
        physical=lambda value: value,
    )

    class ContinuousModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.initializations = 0
            self.steps = 0

        def initialize(self, surface, forcing, context, mask, validity, *, domain):
            assert domain == "observation"
            self.initializations += 1
            assert surface.shape[1] == 19 and torch.isfinite(surface).all()
            return torch.zeros(1, 2, 77, 1, 1)

        def continue_forecast(self, states, forcing, context, mask, *, domain):
            assert domain == "observation"
            assert torch.all(states[:, -1] == self.steps)
            assert forcing.shape[1] == context.shape[1] == 1
            self.steps += 1
            predicted = states[:, -1:] + 1
            return predicted, torch.cat((states[:, -1:], predicted), dim=1)

    model: Any = ContinuousModel()
    logs = baseline.annual_metrics(
        model, data, cast(baseline.ForecastSample, trajectory)
    )
    assert model.initializations == 1 and model.steps == 73
    assert logs["rollout_val/365d/weighted_rmse/thetao_0"] == 37
    assert np.isfinite(logs[baseline.SELECTION_METRIC])


def test_shared_autocast_honors_configured_cpu_device(monkeypatch):
    from samudra.utils import device

    monkeypatch.setattr(device, "_CHOSEN_DEVICE", torch.device("cpu"))
    values = torch.ones(2, 2)
    with device.autocast(True, torch.bfloat16):
        assert (values @ values).dtype == torch.bfloat16
    with device.autocast(False, torch.bfloat16):
        assert (values @ values).dtype == torch.float32


@pytest.mark.parametrize("accumulation, fresh", [(3, 1), (5, 2)])
def test_configured_accumulation_controls_real_training_exposure(
    monkeypatch, tmp_path, accumulation, fresh
):
    cfg = small_recipe(
        monkeypatch,
        "obs",
        main_updates=2,
        post_training_updates=1,
        gradient_accumulation_steps=accumulation,
        fresh_examples=fresh,
    )
    state = make_state(cfg)
    records: list[dict[str, Any]] = []
    baseline.train(
        cfg,
        state,
        cast(baseline.Sources, TinySources()),
        tmp_path,
        {"config": cfg.scientific_config()},
        validate,
        records.append,
    )
    assert state.updates == cfg.total_updates == 3
    assert state.exposure["obs"] == {
        "updates": 3,
        "fresh": 3 * fresh,
        "replay": 3 * (accumulation - fresh),
    }
    updates = [r for r in records if "train/obs/loss" in r]
    assert len(updates) == 3
    assert all(r["train/obs/fresh"] == fresh for r in updates)
    assert all(r["train/obs/replay"] == accumulation - fresh for r in updates)


def test_signal_during_an_update_saves_that_update_before_exiting(
    monkeypatch, tmp_path
):
    # The signal handler can flip the flag between any two reads of it. Whatever
    # the loop sees, it must not exit without checkpointing the finished update.
    cfg = small_recipe(monkeypatch, "obs", save_freq=100)
    reads = iter([False, True])
    state = make_state(cfg)
    baseline.train(
        cfg,
        state,
        cast(baseline.Sources, TinySources()),
        tmp_path,
        {"mix": "obs"},
        validate,
        lambda record: None,
        stopping=lambda: next(reads, True),
    )
    saved = torch.load(tmp_path / "ckpt.pt", weights_only=False)
    assert saved["updates"] == state.updates


def test_no_replay_has_eight_fresh_examples_and_empty_pools(monkeypatch, tmp_path):
    cfg = small_recipe(monkeypatch, fresh_examples=8)
    state = make_state(cfg)
    baseline.train(
        cfg,
        state,
        cast(baseline.Sources, TinySources()),
        tmp_path,
        {"pretrain_mix": cfg.pretrain_mix},
        validate,
        lambda _: None,
        stop_after=2,
    )
    assert sum(x["fresh"] for x in state.exposure.values()) == 16
    assert all(x["replay"] == 0 for x in state.exposure.values())
    assert all(not pool.entries for pool in state.pools.values())


def test_fork_only_changes_budget_and_does_not_mutate_parent(monkeypatch, tmp_path):
    cfg = small_recipe(monkeypatch)
    state = make_state(cfg)
    manifest = {"config": cfg.scientific_config()}
    baseline.train(
        cfg,
        state,
        cast(baseline.Sources, TinySources()),
        tmp_path,
        manifest,
        validate,
        lambda _: None,
        stop_after=4,
    )
    parent_path = tmp_path / "main.pt"
    parent_bytes = parent_path.read_bytes()
    continued = cfg.model_copy(
        update={"main_updates": 16, "milestone_updates": [8, 12, 16]}
    )
    child = make_state(continued)
    child.restore(parent_path, {"config": continued.scientific_config()}, fork=True)
    assert child.updates == 4 and not child.in_post_training
    torch.testing.assert_close(child.model.weight, state.model.weight, rtol=0, atol=0)
    assert child.ema == state.ema
    child.model.weight.data.add_(1)
    assert parent_path.read_bytes() == parent_bytes
    with pytest.raises(ValueError, match="manifest differs"):
        child.restore(parent_path, {"config": continued.scientific_config()})
    changed = continued.model_copy(update={"learning_rate": 0.002})
    with pytest.raises(ValueError, match="manifest differs"):
        child.restore(parent_path, {"config": changed.scientific_config()}, fork=True)
    state.in_post_training = True
    state.save(tmp_path / "post-trained.pt", manifest)
    with pytest.raises(ValueError, match="main-phase checkpoint"):
        child.restore(
            tmp_path / "post-trained.pt",
            {"config": continued.scientific_config()},
            fork=True,
        )


def test_main_phase_fork_continuation_matches_uninterrupted_main(monkeypatch, tmp_path):
    short = small_recipe(monkeypatch)
    long = short.model_copy(
        update={"main_updates": 16, "milestone_updates": [8, 12, 16]}
    )
    left, right = tmp_path / "short", tmp_path / "long"
    left.mkdir()
    right.mkdir()
    parent = make_state(short)
    baseline.train(
        short,
        parent,
        cast(baseline.Sources, TinySources()),
        left,
        {"config": short.scientific_config()},
        validate,
        lambda _: None,
        stop_after=4,
    )
    child = make_state(long)
    identity = {"config": long.scientific_config()}
    child.restore(left / "main.pt", identity, fork=True)
    baseline.train(
        long,
        child,
        cast(baseline.Sources, TinySources()),
        left,
        identity,
        validate,
        lambda _: None,
        stop_after=5,
    )
    uninterrupted = make_state(long)
    baseline.train(
        long,
        uninterrupted,
        cast(baseline.Sources, TinySources()),
        right,
        identity,
        validate,
        lambda _: None,
        stop_after=5,
    )
    torch.testing.assert_close(
        child.model.weight, uninterrupted.model.weight, rtol=0, atol=0
    )
    assert child.ema == uninterrupted.ema
    assert child.exposure == uninterrupted.exposure
    assert child.rng.bit_generator.state == uninterrupted.rng.bit_generator.state
    for key, value in child.optimizer.state[child.model.weight].items():
        torch.testing.assert_close(
            value,
            uninterrupted.optimizer.state[uninterrupted.model.weight][key],
            rtol=0,
            atol=0,
        )
    for name in child.pools:
        for _ in range(10):
            a, b = child.pools[name].draw(5), uninterrupted.pools[name].draw(5)
            assert (a.origin, a.month, a.origin_update) == (
                b.origin,
                b.month,
                b.origin_update,
            )
            torch.testing.assert_close(a.states, b.states, rtol=0, atol=0)
