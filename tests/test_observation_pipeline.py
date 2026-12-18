# SPDX-FileCopyrightText: 2026 Samudra Authors
# SPDX-License-Identifier: Apache-2.0
"""Pending-batch resume, prefetch equivalence, and global-batch DDP semantics."""

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from test_observation_baseline_harness import (  # type: ignore[import-not-found]
    TinySources,
    make_state,
    recipe,
    validate,
)

from samudra.observations import training as baseline
from samudra.observations.pipeline import map_tensors, pin_host_tensor
from samudra.observations.qualify import equal_tree


def test_staging_copies_shared_forecast_and_reconstruction_tensors_once():
    tensor = torch.arange(12).reshape(2, 2, 3)
    sample = {"fields": tensor, "forcing": tensor, "raw": {"duplicate": tensor}}
    calls = []

    def copy(value):
        calls.append(value)
        return value.clone()

    result = map_tensors([{"sample": sample, "auxiliary": sample}], copy)[0]
    assert len(calls) == 1
    assert result["sample"]["fields"] is result["auxiliary"]["forcing"]
    assert "raw" not in result["sample"]
    torch.testing.assert_close(result["sample"]["fields"], tensor, rtol=0, atol=0)


def test_pin_staging_materializes_broadcast_masks_without_changing_values(monkeypatch):
    mask = torch.arange(12).reshape(1, 1, 3, 4).remainder(2).bool()
    expanded = mask.expand(1, 26, 3, 4)

    def pin_with_preserved_strides(value):
        # Match pin_memory's layout-preserving copy without requiring CUDA.
        result = torch.empty_strided(value.shape, value.stride(), dtype=value.dtype)
        return result.copy_(value)

    monkeypatch.setattr(torch.Tensor, "pin_memory", pin_with_preserved_strides)
    with pytest.raises(RuntimeError, match="single memory location"):
        expanded.pin_memory()
    staged = pin_host_tensor(expanded)
    torch.testing.assert_close(staged, expanded, rtol=0, atol=0)
    staged[:, 0] = ~staged[:, 0]
    torch.testing.assert_close(staged[:, 1:], expanded[:, 1:], rtol=0, atol=0)
    torch.testing.assert_close(expanded[:, :1], mask, rtol=0, atol=0)


@pytest.mark.cuda
def test_pin_staging_copies_expanded_mask_to_cuda_exactly():
    mask = torch.arange(12).reshape(1, 1, 3, 4).remainder(2).bool()
    expanded = mask.expand(1, 26, 3, 4)
    staged = pin_host_tensor(expanded)
    assert staged.is_pinned()
    torch.testing.assert_close(
        staged.to("cuda", non_blocking=True).cpu(), expanded, rtol=0, atol=0
    )


class TinyData(SimpleNamespace):
    def to(self, device):
        return self


class Sources(TinySources):
    obs = TinyData(device="cpu")


def objective(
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
    target = sample["origin"] / 100 + seed % 100 / 100
    loss = (model.weight - target).square().mean()
    marker = 1000 * (TinySources.names.index(source) + 1)
    if cached is not None:
        assert torch.equal(
            cached, torch.full_like(cached, marker + sample["start_lead"])
        )
    states = torch.full((1, 2, 1, 1, 1), float(marker + sample["next_start_lead"]))
    return loss, {"forecast": loss}, states


def configuration(**changes):
    return recipe(
        mix="om4-obs",
        main_updates=4,
        post_training_updates=2,
        save_freq=1,
        validation_freq=6,
        engine="pipeline",
        **changes,
    )


def run(cfg, state, folder, limit):
    folder.mkdir(parents=True, exist_ok=True)
    baseline.train(
        cfg,
        state,
        Sources(),
        folder,
        {"config": cfg.scientific_config()},
        validate,
        lambda _: None,
        stop_after=limit,
    )


def test_prefetch_keeps_inputs_pending_plan_optimizer_and_rng_exact(
    monkeypatch, tmp_path
):
    torch.set_num_threads(1)
    monkeypatch.setattr(baseline, "objective", objective)
    cfg = configuration()
    state = make_state(cfg)
    run(cfg, state, tmp_path / "on", 3)
    assert state.pending_plan["update"] == 3
    anchor = tmp_path / "on/ckpt.pt"
    run(cfg, state, tmp_path / "expected", 6)
    expected = torch.load(tmp_path / "expected/endpoint.pt", weights_only=False)
    off = cfg.model_copy(update={"prefetch_enabled": False})
    assert off.scientific_config() == cfg.scientific_config()
    state.restore(anchor, {"config": cfg.scientific_config()})
    run(off, state, tmp_path / "off", 6)
    actual = torch.load(tmp_path / "off/endpoint.pt", weights_only=False)
    equal_tree(actual, expected)
    assert state.pending_plan is None and state.in_post_training
    assert state.exposure["obs"]["fresh"] + state.exposure["obs"]["replay"] == 32
    assert state.exposure["om4"]["fresh"] + state.exposure["om4"]["replay"] == 16


def _distributed_worker(rank, root):
    torch.set_num_threads(1)
    root = Path(root)
    dist.init_process_group(
        "gloo", init_method=(root / "rendezvous").as_uri(), rank=rank, world_size=2
    )
    try:
        baseline.objective = objective
        cfg = configuration()
        state = make_state(cfg)
        folder = root / "distributed"
        run(cfg, state, folder, 2)
        if rank == 0:
            state.save(root / "anchor.pt", {"config": cfg.scientific_config()})
        dist.barrier()
        run(cfg, state, root / "expected", 6)
        dist.barrier()
        state.restore(root / "anchor.pt", {"config": cfg.scientific_config()})
        run(cfg, state, root / "resumed", 6)
        weights = [torch.zeros_like(state.model.weight) for _ in range(2)]
        dist.all_gather(weights, state.model.weight.detach())
        torch.testing.assert_close(weights[0], weights[1], rtol=0, atol=0)
        if rank == 0:
            equal_tree(
                torch.load(root / "expected/endpoint.pt", weights_only=False),
                torch.load(root / "resumed/endpoint.pt", weights_only=False),
            )
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("main_updates", [3, 4])
def test_pipeline_main_phase_fork_matches_continuous_main(
    monkeypatch, tmp_path, main_updates
):
    torch.set_num_threads(1)
    monkeypatch.setattr(baseline, "objective", objective)
    short = configuration().model_copy(
        update={"main_updates": main_updates, "milestone_updates": [main_updates]}
    )
    long = short.model_copy(update={"main_updates": 8, "milestone_updates": [8]})
    parent = make_state(short)
    run(short, parent, tmp_path / "short", main_updates)
    child = make_state(long)
    child.restore(
        tmp_path / "short/main.pt", {"config": long.scientific_config()}, fork=True
    )
    run(long, child, tmp_path / "fork", 5)
    direct = make_state(long)
    run(long, direct, tmp_path / "direct", 5)
    equal_tree(
        torch.load(tmp_path / "fork/ckpt.pt", weights_only=False),
        torch.load(tmp_path / "direct/ckpt.pt", weights_only=False),
    )


def test_ddp_preserves_global_batch_replay_capacity_and_exact_resume(
    monkeypatch, tmp_path
):
    torch.set_num_threads(1)
    monkeypatch.setattr(baseline, "objective", objective)
    cfg = configuration()
    state = make_state(cfg)
    run(cfg, state, tmp_path / "single", 6)
    mp.spawn(_distributed_worker, args=(str(tmp_path),), nprocs=2, join=True)
    expected = torch.load(tmp_path / "single/endpoint.pt", weights_only=False)
    actual = torch.load(tmp_path / "resumed/endpoint.pt", weights_only=False)
    assert actual["exposure"] == expected["exposure"]
    for name in actual["model"]:
        torch.testing.assert_close(
            actual["model"][name], expected["model"][name], rtol=1e-6, atol=1e-7
        )
    equal_tree(actual["pools"], expected["pools"])
    equal_tree(actual["sampler_rng"], expected["sampler_rng"])
    assert len(actual["rank_rng"]) == 2
    with pytest.raises(ValueError, match="world size differs"):
        state.restore(
            tmp_path / "resumed/endpoint.pt", {"config": cfg.scientific_config()}
        )


def test_fork_to_post_training_replans_against_original_replay_view(
    monkeypatch, tmp_path
):
    torch.set_num_threads(1)
    monkeypatch.setattr(baseline, "objective", objective)
    parent_cfg = configuration().model_copy(
        update={"main_updates": 8, "milestone_updates": [3, 8]}
    )
    child_cfg = parent_cfg.model_copy(
        update={"main_updates": 3, "milestone_updates": [3]}
    )
    parent = make_state(parent_cfg)
    run(parent_cfg, parent, tmp_path / "parent", 3)
    assert parent.pending_plan["source"] == "om4"
    child = make_state(child_cfg)
    child.restore(
        tmp_path / "parent/main-3.pt",
        {"config": child_cfg.scientific_config()},
        fork=True,
    )
    assert child.pending_plan is None
    run(child_cfg, child, tmp_path / "fork", 5)
    direct = make_state(child_cfg)
    run(child_cfg, direct, tmp_path / "direct", 5)
    equal_tree(
        torch.load(tmp_path / "fork/endpoint.pt", weights_only=False),
        torch.load(tmp_path / "direct/endpoint.pt", weights_only=False),
    )


def test_fork_rejects_changed_active_scheduler_horizon_before_loading(tmp_path):
    from samudra.utils.schedule import CosineSchedulerConfig

    parent_cfg = configuration().model_copy(
        update={"scheduler": CosineSchedulerConfig()}
    )
    parent = make_state(parent_cfg)
    parent.save(tmp_path / "parent.pt", {"config": parent_cfg.scientific_config()})
    child_cfg = parent_cfg.model_copy(
        update={"main_updates": 8, "milestone_updates": [8]}
    )
    child = make_state(child_cfg)
    before = child.model.weight.detach().clone()
    with pytest.raises(ValueError, match="scheduler horizon"):
        child.restore(
            tmp_path / "parent.pt", {"config": child_cfg.scientific_config()}, fork=True
        )
    torch.testing.assert_close(child.model.weight, before, rtol=0, atol=0)


class MisalignedSources(Sources):
    """Next month starts one step after where this month's states end."""

    def load(self, source, origin, month=0):
        sample = super().load(source, origin, month)
        sample["next_start_lead"] -= 1
        return sample


@pytest.mark.parametrize("engine", ["sequential", "pipeline"])
def test_replay_refuses_states_that_miss_next_months_input_time(
    monkeypatch, tmp_path, engine
):
    monkeypatch.setattr(baseline, "objective", objective)
    cfg = configuration().model_copy(update={"engine": engine})
    with pytest.raises(ValueError, match="Replay boundary differs"):
        baseline.train(
            cfg,
            make_state(cfg),
            MisalignedSources(),
            tmp_path,
            {"config": cfg.scientific_config()},
            validate,
            lambda _: None,
            stop_after=1,
        )


@pytest.mark.parametrize("engine", ["sequential", "pipeline"])
def test_stop_limit_before_the_restored_update_fails(tmp_path, engine):
    cfg = configuration().model_copy(update={"engine": engine})
    state = make_state(cfg)
    state.updates = 3
    with pytest.raises(ValueError, match="Stop limit precedes"):
        baseline.train(
            cfg,
            state,
            Sources(),
            tmp_path,
            {"config": cfg.scientific_config()},
            validate,
            lambda _: None,
            stop_after=1,
        )


def test_multi_month_post_training_chains_months_and_replays_after_the_last(
    monkeypatch, tmp_path
):
    torch.set_num_threads(1)
    calls = []

    def chained(model, data, source, sample, auxiliary, seed, **kwargs):
        cached = kwargs["cached"]
        calls.append(
            (sample["start_lead"], cached is not None and cached.requires_grad)
        )
        loss, parts, states = objective(model, data, source, sample, auxiliary, seed)
        if kwargs["keep_graph"]:
            states = states + 0 * model.weight.sum()  # Carries the model's graph.
        return loss, parts, states

    monkeypatch.setattr(baseline, "objective", chained)
    parent_cfg = configuration()
    run(parent_cfg, make_state(parent_cfg), tmp_path / "parent", 4)
    # Post-training-only settings may differ from the parent on a fork.
    cfg = parent_cfg.model_copy(update={"post_training_rollout_months": [3]})
    child = make_state(cfg)
    child.restore(
        tmp_path / "parent/main.pt", {"config": cfg.scientific_config()}, fork=True
    )
    calls.clear()
    run(cfg, child, tmp_path / "child", 6)
    # Each example forecasts three consecutive months; the later two start from
    # the previous month's states with their gradients.
    assert len(calls) == 3 * 2 * cfg.gradient_accumulation_steps
    for index in range(0, len(calls), 3):
        (first, _), (second, linked), (third, linked_again) = calls[index : index + 3]
        assert (second, third) == (first + 6, first + 12)
        assert linked and linked_again
    # Replay continues after a chain's last month: fresh post-training examples
    # (initialized at updates 4 and 5) re-enter the pool at month 3.
    added = [
        entry
        for entries in child.pools["obs"].entries.values()
        for entry in entries
        if entry.origin_update >= 4
    ]
    assert added and all(entry.month == 3 for entry in added)


def test_rollout_months_apply_only_to_post_training_in_equal_stages():
    cfg = recipe(
        mix="om4-obs",
        main_updates=4,
        post_training_updates=4,
        post_training_rollout_months=[2, 4],
    )
    assert [cfg.rollout_months_at(u) for u in range(cfg.total_updates)] == [
        1, 1, 1, 1, 2, 2, 4, 4,
    ]  # fmt: skip
    for months in ([0], [13], []):
        with pytest.raises(ValueError, match="rollout_months"):
            recipe(mix="om4-obs", post_training_rollout_months=months)
