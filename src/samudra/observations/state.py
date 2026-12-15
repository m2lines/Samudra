# SPDX-FileCopyrightText: 2026 Samudra Authors
# SPDX-License-Identifier: Apache-2.0
"""Concrete optimizer, EMA, sampling and replay state for the baseline recipe."""

import json
import math
import os
import random
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import torch

from samudra.observations.replay import ReplayEntry, ReplayPool
from samudra.utils.ema import EMATracker

if TYPE_CHECKING:
    from samudra.observations.config import ObservationTrainConfig
    from samudra.observations.pipeline import UpdatePlan


def atomic_save(value: object, path: str | Path) -> None:
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("wb") as stream:
        torch.save(value, stream)
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def write_json(value: object, path: str | Path) -> None:
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


class TrainingState[ModelT: torch.nn.Module]:
    def __init__(
        self,
        model: ModelT,
        optimizer: torch.optim.Optimizer,
        sources: Sequence[str],
        seed: int = 1729,
        *,
        config: "ObservationTrainConfig | None" = None,
        ema_decay: float = 0.5 ** (1 / 100),
        faster_decay_at_start: bool = False,
        replay_per_month: int = 2,
        replay_max_age: int = 250,
    ) -> None:
        self.model, self.optimizer = model, optimizer
        self.ema_decay = ema_decay
        self.faster_decay_at_start = faster_decay_at_start
        self.ema = self.new_ema()
        self.rng = np.random.default_rng(seed)
        self.pools = {
            name: ReplayPool(
                name, seed + i + 1, per_month=replay_per_month, max_age=replay_max_age
            )
            for i, name in enumerate(sources)
        }
        self.updates = 0
        self.in_post_training = False
        self.config = config
        self.scheduler: torch.optim.lr_scheduler.LRScheduler | None = None
        self.build_scheduler()
        self.best_score = float("inf")
        self.selection_scores: dict[str, float] = {}
        self.pending_plan: UpdatePlan | None = None
        self.replan_pool_entries: dict[str, dict[int, list[ReplayEntry]]] | None = None
        self.rank_rng: Any = None
        self.exposure = {
            name: {"updates": 0, "fresh": 0, "replay": 0} for name in sources
        }
        # Loss-guard medians and skip counts; empty unless the guard is configured.
        self.loss_guard: dict[str, Any] = {}

    def build_scheduler(self) -> None:
        """Build the shared scheduler for the current phase, measured in updates."""
        if self.config is None:
            self.scheduler = None
            return
        cfg = self.config
        recipe = cfg.post_training_scheduler if self.in_post_training else cfg.scheduler
        steps = cfg.post_training_updates if self.in_post_training else cfg.main_updates
        self.scheduler = recipe.build(self.optimizer, steps) if recipe else None

    def new_ema(self) -> EMATracker:
        return EMATracker(
            self.model,
            decay=self.ema_decay,
            faster_decay_at_start=self.faster_decay_at_start,
        )

    def start_finetune(
        self, path: str | Path, manifest: dict[str, Any]
    ) -> dict[str, Any]:
        """Load a parent checkpoint's EMA weights as this run's starting weights.

        Nothing else carries over: optimizer moments, EMA, scheduler, update count,
        replay pools and selection scores stay fresh. The fine-tune's recipe (window
        length, learning rate, loss units) may differ from the parent's; its
        architecture, data preparation and residual scale may not.
        """
        if self.updates:
            raise ValueError("Fine-tuning starts a new run")
        # Only load trusted, locally produced checkpoints (optimizer/RNG objects).
        saved = torch.load(path, map_location="cpu", weights_only=False)
        parent = saved["manifest"]
        for key in ("preparation_sha256", "increment_rms_sha256"):
            if parent.get(key) != manifest.get(key):
                raise ValueError(f"Fine-tune parent {key} differs: {path}")
        if parent["config"]["model"] != manifest["config"]["model"]:
            raise ValueError(f"Fine-tune parent architecture differs: {path}")
        self.model.load_state_dict(saved["model"])
        EMATracker.from_state(saved["ema"], self.model).copy_to(self.model)
        self.ema = self.new_ema()
        return {
            "parent": str(path),
            "parent_updates": saved["updates"],
            "parent_in_post_training": saved["in_post_training"],
            "weights": "ema",
        }

    @contextmanager
    def averaged_model(self) -> Iterator[ModelT]:
        self.ema.store(self.model.parameters())
        self.ema.copy_to(self.model)
        try:
            yield self.model
        finally:
            self.ema.restore(self.model.parameters())

    def improved_selections(
        self, metrics: Mapping[str, float], selections: Mapping[str, str]
    ) -> list[str]:
        """Record new best scores; return the names whose metric improved."""
        improved = []
        for name, key in selections.items():
            if key not in metrics:
                raise KeyError(
                    f"Selection metric {key!r} for {name!r} was not computed"
                )
            score = metrics[key]
            if not math.isfinite(score):
                raise FloatingPointError(f"Selection score {key!r} is nonfinite")
            if score < self.selection_scores.get(name, math.inf):
                self.selection_scores[name] = score
                improved.append(name)
        return improved

    def save(self, path: str | Path, manifest: dict[str, Any]) -> None:
        atomic_save(
            {
                "manifest": manifest,
                "model": self.model.state_dict(),
                "optimizer": self.optimizer.state_dict(),
                "scheduler": self.scheduler.state_dict() if self.scheduler else None,
                "ema": self.ema.get_state(True),
                "updates": self.updates,
                "in_post_training": self.in_post_training,
                "best_score": self.best_score,
                "selection_scores": self.selection_scores,
                "exposure": self.exposure,
                "loss_guard": self.loss_guard,
                "sampler_rng": self.rng.bit_generator.state,
                "pools": {name: pool.state_dict() for name, pool in self.pools.items()},
                "pending_plan": self.pending_plan,
                "replan_pool_entries": self.replan_pool_entries,
                "rank_rng": self.rank_rng,
                "python_rng": random.getstate(),
                "numpy_rng": np.random.get_state(),
                "torch_rng": torch.get_rng_state(),
                "cuda_rng": [torch.cuda.get_rng_state()]
                if torch.cuda.is_available()
                else [],
                "cuda_rng_scope": "current",
            },
            path,
        )

    def restore(
        self, path: str | Path, manifest: dict[str, Any], *, fork: bool = False
    ) -> None:
        # Only load trusted, locally produced checkpoints (optimizer/RNG objects).
        saved = torch.load(path, map_location="cpu", weights_only=False)
        parent, current = saved["manifest"], manifest
        if fork:
            if (
                saved["scheduler"] is not None
                and parent["config"]["main_updates"]
                != current["config"]["main_updates"]
            ):
                raise ValueError(
                    "Changing the main scheduler horizon on a checkpoint fork is unsupported"
                )
            # Forks may only change the duration and snapshot schedule. Data,
            # architecture, optimizer, sources, loss and code remain identical.
            import copy

            parent, current = copy.deepcopy(parent), copy.deepcopy(current)
            for item in (parent, current):
                for key in (
                    "main_updates",
                    "post_training_updates",
                    "milestone_updates",
                ):
                    item["config"].pop(key, None)
            if (
                saved["in_post_training"]
                or saved["updates"] > manifest["config"]["main_updates"]
            ):
                raise ValueError(
                    "Fork requires an uncooled checkpoint before the new main endpoint"
                )
        if parent != current:
            raise ValueError("Checkpoint code/data/recipe manifest differs")
        if set(saved["pools"]) != set(self.pools):
            raise ValueError("Checkpoint source mixture differs")
        self.model.load_state_dict(saved["model"])
        self.in_post_training = saved["in_post_training"]
        # Rebuild the correct phase before restoring optimizer LR and scheduler
        # position. Post-training's base is the LR at the phase boundary.
        for group, stored in zip(
            self.optimizer.param_groups, saved["optimizer"]["param_groups"], strict=True
        ):
            group["lr"] = stored.get("initial_lr", stored["lr"])
            group["initial_lr"] = group["lr"]
        self.build_scheduler()
        self.optimizer.load_state_dict(saved["optimizer"])
        if (self.scheduler is None) != (saved["scheduler"] is None):
            raise ValueError("Checkpoint scheduler differs from configured phase")
        if self.scheduler is not None:
            self.scheduler.load_state_dict(saved["scheduler"])
        self.ema = EMATracker.from_state(saved["ema"], self.model)
        for key in ("updates", "in_post_training", "best_score", "exposure"):
            setattr(self, key, saved[key])
        # Checkpoints from before the guard existed restore an empty guard.
        self.loss_guard = saved.get("loss_guard", {})
        # Checkpoints from before named selections tracked none.
        self.selection_scores = dict(saved.get("selection_scores", {}))
        if fork:
            self.best_score = float("inf")
            self.selection_scores = {}
        for name, pool in self.pools.items():
            pool.load_state_dict(saved["pools"][name])
        self.pending_plan = saved.get("pending_plan")
        replan = (
            fork
            and self.pending_plan is not None
            and self.config is not None
            and self.pending_plan["source"] != self.config.source_at(self.updates)
        )
        self.replan_pool_entries = saved.get("replan_pool_entries")
        if replan:
            assert self.pending_plan is not None
            self.replan_pool_entries = self.pending_plan["pool_entries_before"]
            saved["sampler_rng"] = self.pending_plan["sampler_rng_before"]
            for name, rng in self.pending_plan["pool_rng_before"].items():
                self.pools[name].rng.bit_generator.state = rng
            self.pending_plan = None
        self.rank_rng = saved.get("rank_rng")
        self.rng.bit_generator.state = saved["sampler_rng"]
        rng = saved
        if self.rank_rng is not None:
            distributed = torch.distributed.is_initialized()
            world_size = torch.distributed.get_world_size() if distributed else 1
            rank = torch.distributed.get_rank() if distributed else 0
            if len(self.rank_rng) != world_size:
                raise ValueError("Checkpoint distributed world size differs")
            rng = self.rank_rng[rank]
        random.setstate(rng["python_rng"])
        np.random.set_state(rng["numpy_rng"])
        torch.set_rng_state(rng["torch_rng"])
        if rng["cuda_rng"]:
            if not torch.cuda.is_available():
                raise ValueError("CUDA checkpoint resume requires CUDA")
            if rng.get("cuda_rng_scope") == "current":
                torch.cuda.set_rng_state(rng["cuda_rng"][0])
            else:
                torch.cuda.set_rng_state_all(rng["cuda_rng"])
