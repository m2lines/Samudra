# SPDX-FileCopyrightText: 2026 Samudra Authors
#
# SPDX-License-Identifier: Apache-2.0

"""Train from a samudra training config on the user-defined batch path.

Run under torchrun like ``-m samudra.train``, with the same config and
overrides:

    ACCEPT_RUNNER=tagged torchrun ... tagged_train.py CONFIG [OVERRIDES...]

It builds what ``samudra.train.build_trainer`` builds (emulator, loss, seeds,
W&B, checkpointing, resuming from ``resume_ckpt_path``), but trains on
``TaggedData`` with ``TaggedRollout`` (tagged.py), and validates with
``TaggedValidation``. ``ACCEPT_RUNNER=badval`` adds the stock ``Validation``,
built with the ``OceanData`` the trainer's ``TaggedData`` wraps, which must
stop the fit before it loads a batch.
"""

import gc
import logging
import os
from functools import partial

import dask
import torch
from tagged import TaggedBatch, TaggedData, TaggedRollout, TaggedValidation

from samudra.backend import init_train_backend
from samudra.callbacks import Callback, Checkpoint, Validation, WandBLogging
from samudra.config import TrainConfig, checkpoint_monitor
from samudra.objective import Rollout
from samudra.train import DEBUG_TRAIN_BATCHES, Trainer
from samudra.utils.distributed import is_main_process, set_seed
from samudra.utils.ema import EMA
from samudra.utils.logging import handle_logging, handle_warnings
from samudra.utils.train import CheckpointPaths
from samudra.utils.wandb import WandBLogger

logger = logging.getLogger("tagged_train")


def build_tagged_trainer(cfg: TrainConfig, runner: str) -> Trainer[TaggedBatch]:
    cfg.save_yaml(cfg.experiment.output_dir / "config.yaml")
    device, distributed = init_train_backend(cfg.backend)
    dask.config.set(scheduler="synchronous")
    set_seed(cfg.experiment.rand_seed)

    ocean = cfg.data.build(cfg.experiment.resolved_data_root, include_inference=False)
    emulator = cfg.model.build(ocean)
    loss_fn = cfg.loss.build(ocean, cfg.model, device)
    rollout = cfg.objective.build(loss_fn, ocean)
    if not isinstance(rollout, Rollout):
        raise TypeError(f"expected the rollout objective, got {type(rollout)}")
    objective = TaggedRollout(rollout)
    data = TaggedData(ocean)

    wandb_logger = WandBLogger.init_instance()
    wandb_logger.configure(cfg.experiment.wandb.mode == "online", is_main_process())
    wandb_id, wandb_name = wandb_logger.setup_run(
        cfg.resume_ckpt_path, cfg, data_bundle=ocean.bundle, finetune=cfg.finetune
    )
    saved = (
        Checkpoint.read(cfg.resume_ckpt_path, device)
        if cfg.resume_ckpt_path is not None
        else None
    )
    monitor = checkpoint_monitor(cfg.validation_score, cfg.rollout_validation)
    checkpoint = Checkpoint(
        CheckpointPaths(cfg.experiment.nets_dir),
        monitor=monitor.metric,
        identity=monitor.identity,
        monitor_every=monitor.every,
        mode=monitor.mode,
        save_every=cfg.save_freq,
        extra={"wandb_id": wandb_id, "wandb_name": wandb_name},
    )
    callbacks: list[Callback] = list(cfg.loss.callbacks(loss_fn))
    if runner == "badval":
        callbacks.append(Validation(ocean, loss_fn, log_images=False))
    callbacks.append(TaggedValidation(loss_fn))
    callbacks += [c.build(ocean, cfg.experiment.output_dir) for c in cfg.callbacks]
    callbacks += [checkpoint, WandBLogging(wandb_logger)]

    trainer = Trainer(
        emulator,
        objective,
        data,
        curriculum=cfg.curriculum(),
        optimizer=cfg.optimizer.build(cfg.learning_rate),
        schedule=(
            partial(cfg.scheduler.build, epochs=cfg.epochs)
            if cfg.scheduler is not None
            else None
        ),
        ema=EMA(decay=cfg.ema_decay, faster_decay_at_start=cfg.faster_decay_at_start),
        eval_with_ema=cfg.test_using_ema,
        grad_clip=cfg.grad_clip,
        callbacks=callbacks,
        val_batch_size=cfg.batch_size,
        device=device,
        distributed=distributed,
        seed=cfg.experiment.rand_seed,
        max_train_batches=DEBUG_TRAIN_BATCHES if cfg.debug else None,
    )
    trainer.epochs = cfg.epochs
    if saved is not None:
        trainer.load_state_dict(saved, finetune=cfg.finetune)
        if not cfg.finetune:
            checkpoint.restore(saved)
    return trainer


def main() -> None:
    runner = os.environ["ACCEPT_RUNNER"]
    if runner not in ("tagged", "badval"):
        raise ValueError(f"ACCEPT_RUNNER must be tagged or badval, got {runner!r}")
    cfg = TrainConfig.from_yaml_and_cli()
    cfg.prepare_output_dirs()
    handle_logging(cfg.debug, cfg.experiment.output_dir)
    handle_warnings()
    try:
        trainer = build_tagged_trainer(cfg, runner)
        trainer.fit(cfg.epochs)
    except Exception:
        logger.exception("Training failed with an exception")
        raise
    distributed = trainer.distributed is not None
    del trainer
    gc.collect()
    if distributed:
        torch.distributed.barrier()
        torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()
