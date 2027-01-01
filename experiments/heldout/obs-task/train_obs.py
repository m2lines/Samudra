# SPDX-FileCopyrightText: 2027 Samudra Authors
# SPDX-License-Identifier: Apache-2.0
"""Observation training on Samudra's public API: the six-hour LLC + observation
task and the five-day OM4 + observation task.

This is the runnable step of porting ``samudra.observations`` to the library
(the paper port in ``obs_task.py`` was written before the API existed). It
reproduces the latest recipe of each task:

- six-hour (``six_hour.py``): ``experiment/llc-obs-multistep-finetune``
  (#1179, code at 3951a48a5), LLC4320 and observations at six-hour steps;
- five-day (``five_day.py``): ``experiment/om4-obs-best`` (#1086, trained at
  cb83b5afd), OM4 and observations at five-day steps, a calendar month per
  training window.

Either task's source mix may be observations alone, the obs-only control.

What the two share is in ``obs_common.py``: the networks, ``ObsContext``,
``ObservationEmulator`` and the loader and callbacks. This file holds the
recipe around them, the same for both: AdamW at a constant rate, then an
optional post-training phase that changes the source mix, cools the rate
linearly and restarts the EMA; a run may start from a reference checkpoint's
weights (and Adam moments), or resume its own.

Run it as ``python train_obs.py config.yaml``, under ``torchrun`` for several
GPUs; ``configs/`` has each task's recipes. ``export_reference.py`` writes a
checkpoint the reference's six-hour 30-day scoring reads. ``check_m0.py``
compares the port's loss with the reference code's on one checkpoint and a few
windows.
"""

from __future__ import annotations

import argparse
import functools
import logging
import os
from collections.abc import Sequence
from pathlib import Path
from typing import Annotated, Any, Literal

import pydantic
import torch
import yaml
from five_day import FiveDayTask
from obs_common import (
    JsonLines,
    NetworkConfig,
    ObservationEmulator,
    PostTraining,
    load_reference_checkpoint,
    reference_names,
)
from six_hour import SixHourTask

import samudra as sam
from samudra.backend import init_train_backend
from samudra.callbacks import Checkpoint
from samudra.config import DistributedConfig
from samudra.config_base import BaseConfig
from samudra.utils.train import CheckpointPaths

logger = logging.getLogger(__name__)

Task = Annotated[SixHourTask | FiveDayTask, pydantic.Field(discriminator="kind")]


class InitConfig(BaseConfig):
    """Start from a reference checkpoint: its trained weights (a fork) or
    their average (a multi-step fine-tune stage). ``optimizer`` also takes
    its Adam moments, as a fork of the reference continues its run.
    """

    path: Path
    weights: Literal["model", "ema"] = "ema"
    optimizer: bool = False


class TrainObsConfig(BaseConfig):
    """A run: the task, the networks and the recipe.

    ``accumulation`` and ``fresh_examples`` count examples per update across
    all ranks, as the reference's ``gradient_accumulation_steps`` does.
    ``resume`` continues a run from one of its checkpoints; it takes
    precedence over ``init``, so a run started from a reference checkpoint
    resumes with its own config.
    """

    task: Task
    output_dir: Path
    model: NetworkConfig
    seed: int = 1729
    main_updates: int = pydantic.Field(default=3000, ge=0)
    post_training_updates: int = pydantic.Field(default=1000, ge=0)
    updates_per_epoch: int = pydantic.Field(default=100, ge=1)
    accumulation: int = pydantic.Field(default=8, ge=1)
    fresh_examples: int = pydantic.Field(default=4, ge=1)
    learning_rate: float = 1e-4
    final_learning_rate: float = 1e-6
    betas: tuple[float, float] = (0.9, 0.95)
    weight_decay: float = 0.01
    ema_decay: float = 0.9930924954370359
    grad_clip: float = 1.0
    validate_every: int = 100
    init: InitConfig | None = None
    resume: Path | None = None

    @pydantic.model_validator(mode="after")
    def _consistent(self) -> TrainObsConfig:
        if self.fresh_examples > self.accumulation:
            raise ValueError("fresh_examples can't exceed accumulation")
        total = self.main_updates + self.post_training_updates
        if total == 0 or total % self.updates_per_epoch:
            raise ValueError("the updates must be a positive number of whole epochs")
        return self


def import_reference_optimizer(trainer: sam.Trainer, saved: dict[str, Any]) -> None:
    """Put a reference checkpoint's Adam moments in the trainer's optimizer,
    matched by parameter name; the learning rate stays this run's.
    """
    emulator = trainer.model
    assert isinstance(emulator, ObservationEmulator)
    reference = saved["optimizer"]
    # The reference's parameters, in its module order: its state dict's keys
    # that name parameters (the rest are buffers, such as capped GELU's cap,
    # and extra states). A state dict lists a module's parameters, its buffers,
    # then its children, so without buffers it is parameters()' order.
    parameters = dict(emulator.named_parameters())
    names = [name for name in reference_names(saved["model"]) if name in parameters]
    indices = [i for group in reference["param_groups"] for i in group["params"]]
    if set(names) != set(parameters) or len(names) != len(indices):
        raise ValueError(
            f"reference optimizer covers {len(indices)} parameters and names "
            f"{len(set(names))} of the emulator's {len(parameters)}"
        )
    position = {name: i for i, name in enumerate(parameters)}
    state = {}
    for name, index in zip(names, indices, strict=True):
        moments = reference["state"].get(index)
        if moments is None:
            continue
        if moments["exp_avg"].shape != parameters[name].shape:
            raise ValueError(f"{name}'s Adam moments have another shape")
        state[position[name]] = moments
    current = trainer.optimizer.state_dict()
    trainer.optimizer.load_state_dict(
        {"state": state, "param_groups": current["param_groups"]}
    )


def build_trainer(
    cfg: TrainObsConfig,
    device: torch.device,
    distributed: DistributedConfig | None = None,
) -> sam.Trainer:
    world_size = 1 if distributed is None else distributed.world_size
    rank = 0 if distributed is None else distributed.rank
    assert world_size is not None and rank is not None
    if cfg.accumulation % world_size:
        raise ValueError(
            f"accumulation {cfg.accumulation} doesn't divide among {world_size} ranks"
        )
    emulator, objective, data, validation = cfg.task.build(
        cfg.model,
        accumulation=cfg.accumulation,
        fresh_examples=cfg.fresh_examples,
        updates_per_epoch=cfg.updates_per_epoch,
        main_updates=cfg.main_updates,
        post_training_updates=cfg.post_training_updates,
        validate_every=cfg.validate_every,
        seed=cfg.seed,
        rank=rank,
    )
    saved = None
    starting = cfg.init is not None and cfg.resume is None
    if starting:
        assert cfg.init is not None
        saved = load_reference_checkpoint(
            emulator, cfg.init.path, weights=cfg.init.weights
        )
    post = cfg.post_training_updates > 0
    total = cfg.main_updates + cfg.post_training_updates
    stage = sam.TrainStage(
        index=0,
        length=objective.window(None).steps,  # type: ignore[arg-type]
        batch_size=1,
        gradient_accumulation_steps=cfg.accumulation // world_size,
    )
    selection = cfg.task.selection

    def schedule(
        optimizer: torch.optim.Optimizer,
    ) -> torch.optim.lr_scheduler.LRScheduler:
        """Constant, then (in post-training) linear to the final rate."""
        final = cfg.final_learning_rate / cfg.learning_rate

        def factor(update: int) -> float:
            if not post or update < cfg.main_updates:
                return 1.0
            done = (update - cfg.main_updates + 1) / cfg.post_training_updates
            return 1.0 + (final - 1.0) * min(done, 1.0)

        return torch.optim.lr_scheduler.LambdaLR(optimizer, factor)

    callbacks: list[sam.Callback] = [validation]
    if post and cfg.main_updates > 0:
        callbacks.append(PostTraining(cfg.main_updates))
    callbacks += [
        JsonLines(cfg.output_dir / "metrics.jsonl"),
        Checkpoint(
            CheckpointPaths(cfg.output_dir / "checkpoints"),
            monitor=selection,
            identity={"metric": selection, "task": cfg.task.kind},
            monitor_every=None,
            save_every=1,
        ),
    ]
    trainer = sam.Trainer(
        emulator,
        objective,
        data,
        curriculum=sam.Curriculum(starts=(1,), stages=(stage,)),
        optimizer=functools.partial(
            torch.optim.AdamW,
            lr=cfg.learning_rate,
            betas=cfg.betas,
            weight_decay=cfg.weight_decay,
        ),
        schedule=schedule,
        schedule_interval="step",
        ema=sam.EMA(decay=cfg.ema_decay, faster_decay_at_start=False),
        grad_clip=cfg.grad_clip,
        callbacks=callbacks,
        val_batch_size=1,
        device=device,
        distributed=distributed,
        # Each batch uses one task's adapters and encoder; the others get no
        # gradient.
        find_unused_parameters=distributed is not None,
        seed=cfg.seed,
    )
    trainer.epochs = total // cfg.updates_per_epoch
    if starting and cfg.init.optimizer:  # type: ignore[union-attr]
        assert saved is not None
        import_reference_optimizer(trainer, saved)
    if cfg.resume is not None:
        # The objective's state holds replay entries and generator states,
        # which a weights-only load refuses. The run's own file: trusted.
        resumed = torch.load(cfg.resume, map_location=device, weights_only=False)
        trainer.load_state_dict(resumed)
        # Callbacks that count updates continue from the objective's count.
        for callback in callbacks:
            if hasattr(callback, "updates"):
                callback.updates = objective.updates  # type: ignore[attr-defined]
            if isinstance(callback, Checkpoint):
                callback.restore(resumed)
    return trainer


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("config", type=Path)
    parser.add_argument("--output-dir", type=Path, help="overrides the config's")
    parser.add_argument("--resume", type=Path, help="a checkpoint to continue from")
    parser.add_argument(
        "--epochs", type=int, help="stop after this epoch (to test resuming)"
    )
    args = parser.parse_args(argv)
    with args.config.open() as f:  # a file, so that !include resolves
        values = yaml.safe_load(f)
    for key in ("output_dir", "resume"):
        if getattr(args, key) is not None:
            values[key] = getattr(args, key)
    cfg = TrainObsConfig.model_validate(values)
    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    (cfg.output_dir / "checkpoints").mkdir(exist_ok=True)
    logging.basicConfig(level=logging.INFO)
    # Distributed only under torchrun, which sets WORLD_SIZE. "auto" also tries
    # when the environment sets RANK alone, as Beta's container does, and fails.
    backend: Literal["nccl", "cuda", "cpu"] = (
        "nccl"
        if "WORLD_SIZE" in os.environ
        else "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )
    device, distributed = init_train_backend(backend)
    try:
        build_trainer(cfg, device, distributed).fit(args.epochs)
    finally:
        if distributed is not None:
            torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()
