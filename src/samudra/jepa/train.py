# SPDX-FileCopyrightText: 2026 Samudra Authors
#
# SPDX-License-Identifier: Apache-2.0

"""Train a pure JEPA; select the checkpoint on a free run over the selection year.

One stage from scratch: free-rollout windows of ``rollout_steps`` 5-day steps
with backprop through every step (per-step gradient checkpointing), EMA
teacher, AdamW, grad clip, cosine LR. Optional replay buffer of the model's own
free-run states. Multi-GPU through torchrun: plain data parallel, gradients
averaged by one all-reduce per step; rank 0 alone runs selection and writes
checkpoints. A run that stopped early continues from ``last.pt`` with
``resume``; the replay buffer is not checkpointed and refills from truth.

Outputs in ``output_dir/name``: config.yaml, history.csv, last.pt, best.pt,
training_complete.json.
"""

import csv
import json
import logging
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.distributed as dist
import yaml
from torch.utils.data import DataLoader, Subset

from samudra.backend import init_train_backend
from samudra.jepa.config import PureJEPATrainConfig
from samudra.jepa.data import Cache, Windows
from samudra.jepa.model import Geometry, PureJEPA, autocast
from samudra.jepa.objective import ContentScales, objective
from samudra.jepa.replay import Replay
from samudra.utils.atomic import atomic_path
from samudra.utils.distributed import get_rank, get_world_size, set_seed

logger = logging.getLogger(__name__)

# Config keys that may differ between a run and its resumption. `epochs` is not
# one of them: it is the period of the cosine learning-rate schedule.
_RESUMABLE = ("num_workers", "backend", "resume")


@torch.no_grad()
def free_selection(
    model: PureJEPA,
    cache: Cache,
    indices: np.ndarray,
    lead_steps: list[int],
    device: torch.device,
) -> float:
    """Mean decoded field error of one free run over ``indices`` at ``lead_steps``."""
    if max(lead_steps) > len(indices):
        raise ValueError(
            f"Selection lead {max(lead_steps)} is past the {len(indices)} selection frames"
        )
    first = int(indices[0])
    a = cache.tensor(cache.anchors[first - 2 : first], device)
    state = model.initialize(a[:1], a[1:])
    values = []
    with autocast(device):
        for k, t in enumerate(indices):
            t = int(t)
            forcing = (
                cache.tensor(cache.forcing[t - 2 : t - 1], device),
                cache.tensor(cache.forcing[t - 1 : t], device),
                cache.tensor(cache.forcing[t : t + 1], device),
            )
            fields, state = model.step(
                state, forcing, cache.tensor([cache.phase[t]], device)
            )
            if k + 1 in lead_steps:
                truth = cache.tensor(cache.anchors[t : t + 1], device)
                values.append(float(model.field_error(fields.float(), truth)))
    return float(np.mean(values))


def _average_gradients(params: list[torch.nn.Parameter], world: int) -> None:
    """Replace every gradient by its mean over ranks with a single all-reduce.

    A parameter no loss term reaches has no gradient on any rank (the terms are
    the same on every rank) and is left without one, as on a single GPU.
    """
    grads = [q.grad for q in params if q.grad is not None]
    flat = torch.cat([g.reshape(-1) for g in grads])
    dist.all_reduce(flat)
    flat /= world
    offset = 0
    for g in grads:
        g.copy_(flat[offset : offset + g.numel()].view_as(g))
        offset += g.numel()


def _save(checkpoint: dict[str, Any], path: Path) -> None:
    with atomic_path(path) as temporary:
        torch.save(checkpoint, temporary)


def train(cfg: PureJEPATrainConfig) -> None:
    """Run (or resume) the training described by ``cfg``."""
    launched = int(os.environ.get("WORLD_SIZE", "1"))
    if launched > 1 and cfg.backend not in ("auto", "nccl"):
        raise ValueError(f"WORLD_SIZE={launched} requires backend nccl or auto")
    device, distributed = init_train_backend("nccl" if launched > 1 else cfg.backend)
    try:
        _train(cfg, device)
    finally:
        if distributed is not None:
            dist.destroy_process_group()


def _train(cfg: PureJEPATrainConfig, device: torch.device) -> None:
    world, rank = get_world_size(), get_rank()
    main = rank == 0
    if cfg.batch_size % world:
        raise ValueError("batch_size must be divisible by the number of GPUs")
    replay_rows = cfg.replay.windows_per_rank if cfg.replay else 0
    truth_rows = cfg.batch_size // world - replay_rows
    if truth_rows < 1:
        raise ValueError(
            f"batch_size {cfg.batch_size} over {world} GPUs leaves no truth window "
            f"next to {replay_rows} replay windows per GPU"
        )
    set_seed(cfg.seed)
    result = cfg.run_dir
    if not cfg.resume and (result / "last.pt").exists():
        raise FileExistsError(
            f"{result} already has a run; use --resume true or change `name`"
        )
    result.mkdir(parents=True, exist_ok=True)
    cache = Cache(cfg.data)
    config = cfg.model_dump(mode="json")
    model = PureJEPA(cfg.model, Geometry.from_cache(cache)).to(device)
    # The EMA teacher is not trained, so it is kept away from weight decay too.
    params = [q for q in model.parameters() if q.requires_grad]
    optimizer = torch.optim.AdamW(
        params, lr=cfg.learning_rate, weight_decay=cfg.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=cfg.epochs, eta_min=cfg.min_learning_rate
    )
    first, best = 0, float("inf")
    if cfg.resume:
        # Checkpoints carry the run config, so they are not weights-only.
        ck = torch.load(result / "last.pt", map_location=device, weights_only=False)
        changed = [
            key
            for key in config
            if key not in _RESUMABLE and config[key] != ck["config"].get(key)
        ]
        if changed:
            raise ValueError(
                f"Resume configuration changed in {changed}; a resumed run may only "
                f"change {[k for k in _RESUMABLE if k != 'resume']}"
            )
        model.load_state_dict(ck["state_dict"])
        optimizer.load_state_dict(ck["optimizer"])
        scheduler.load_state_dict(ck["scheduler"])
        first, best = ck["epoch"], ck["best_selection"]
    if main:
        (result / "config.yaml").write_text(yaml.safe_dump(config))
    if world > 1:
        for t in list(model.parameters()) + list(model.buffers()):
            dist.broadcast(t.data, 0)
    scales = (
        ContentScales.from_cache(cache, model)
        if (cfg.loss.layer_heat or cfg.loss.layer_salt)
        else None
    )
    train_indices = cache.train_indices
    replay = None
    if cfg.replay:
        replay = Replay(
            cache, train_indices, cfg.replay, cfg.rollout_steps, cfg.seed * 31 + rank
        )
        replay.fill(model, device)
    windows = Windows(cache, train_indices, cfg.rollout_steps)
    # every rank takes the same number of windows, so all run the same number of steps
    per_rank = len(windows) // world
    if per_rank // truth_rows < cfg.batches_per_epoch:
        raise ValueError(
            f"{len(windows)} training windows are too few for {cfg.batches_per_epoch} "
            f"batches of {truth_rows} on each of {world} GPUs"
        )
    if main:
        logger.info(
            "parameters %d, windows %d, device %s, gpus %d",
            sum(q.numel() for q in model.parameters()),
            len(windows),
            device,
            world,
        )
    for epoch in range(first, cfg.epochs):
        begun = time.monotonic()
        # Perturbations of the heat-response term: independent per rank, and seeded
        # per epoch so that a resumed run draws what the uninterrupted one would.
        torch.manual_seed(cfg.seed * 7919 + rank + 1 + 1_000_003 * epoch)
        order = np.random.default_rng(cfg.seed * 1000 + epoch).permutation(
            len(windows)
        )[: per_rank * world][rank::world]
        loader = DataLoader(
            Subset(windows, order.tolist()),
            batch_size=truth_rows,
            shuffle=False,
            num_workers=cfg.num_workers,
            pin_memory=device.type == "cuda",
            drop_last=True,
        )
        model.train()
        history = []
        for j, (a, f, phase) in enumerate(loader):
            if j >= cfg.batches_per_epoch:
                break
            a, f, phase = (x.to(device, non_blocking=True) for x in (a, f, phase))
            replay_state = slots = None
            if replay:
                slots, replay_state, ra, rf, rphase = replay.sample(device)
                a, f = torch.cat((a, ra)), torch.cat((f, rf))
                phase = torch.cat((phase, rphase))
            with autocast(device):
                loss, parts, kept = objective(
                    model,
                    a,
                    f,
                    phase,
                    cfg,
                    scales,
                    replay_state,
                    cfg.replay.advance_steps if cfg.replay else None,
                )
            if not torch.isfinite(loss):
                raise FloatingPointError(
                    f"Nonfinite objective at epoch {epoch + 1} batch {j}"
                )
            optimizer.zero_grad()
            loss.backward()
            if world > 1:
                _average_gradients(params, world)
            grad = torch.nn.utils.clip_grad_norm_(params, cfg.grad_clip)
            if not torch.isfinite(grad):
                raise FloatingPointError(
                    f"Nonfinite gradient at epoch {epoch + 1} batch {j}"
                )
            optimizer.step()
            model.update_teacher(cfg.ema_decay)
            if replay:
                assert slots is not None and kept is not None
                replay.update(slots, kept, model, device)
                parts["replay_mean_lead"] = replay.mean_lead()
            parts["loss"] = float(loss.detach())
            history.append(parts)
            if main and (j + 1) % 25 == 0:
                logger.info(
                    "epoch %d batch %d %s %.0fs",
                    epoch + 1,
                    j + 1,
                    json.dumps({k: round(v, 5) for k, v in parts.items()}),
                    time.monotonic() - begun,
                )
        scheduler.step()
        model.eval()
        if not main:
            dist.barrier()
            continue
        score = free_selection(
            model, cache, cache.selection_indices, cfg.selection_lead_steps, device
        )
        if not np.isfinite(score):
            raise FloatingPointError(f"Nonfinite selection score at epoch {epoch + 1}")
        row = dict(
            epoch=epoch + 1,
            **{k: float(np.mean([h[k] for h in history])) for k in history[0]},
        )
        row.update(
            selection=score,
            seconds=time.monotonic() - begun,
            lr=optimizer.param_groups[0]["lr"],
            peak_gpu_gb=torch.cuda.max_memory_allocated(device) / 2**30
            if device.type == "cuda"
            else 0.0,
        )
        logger.info("EPOCH %s", json.dumps(row))
        with (result / "history.csv").open("a", newline="") as out:
            writer = csv.DictWriter(out, fieldnames=list(row))
            if epoch == 0:
                writer.writeheader()
            writer.writerow(row)
        improved = score < best
        best = min(best, score)
        ck = dict(
            state_dict=model.state_dict(),
            optimizer=optimizer.state_dict(),
            scheduler=scheduler.state_dict(),
            epoch=epoch + 1,
            best_selection=best,
            config=config,
            fitted_period=cache.meta["fitted_period"],
        )
        # best.pt first: a run stopped between the two writes still has the
        # checkpoint its resumption compares against.
        if improved:
            _save(ck, result / "best.pt")
        _save(ck, result / "last.pt")
        if world > 1:
            dist.barrier()
    if main:
        ck = torch.load(result / "best.pt", map_location="cpu", weights_only=False)
        summary = dict(
            selected_epoch=ck["epoch"],
            selection=ck["best_selection"],
            parameters=sum(q.numel() for q in model.parameters()),
            gpus=world,
        )
        with atomic_path(result / "training_complete.json") as temporary:
            temporary.write_text(json.dumps(summary, indent=2))
