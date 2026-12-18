# SPDX-FileCopyrightText: 2026 Samudra Authors
#
# SPDX-License-Identifier: Apache-2.0

"""Callbacks: code that observes training without being part of its math.

The trainer calls every callback's hooks in list order, on every rank. A hook
that should act once, such as writing a file, checks ``is_main_process()``;
one that communicates between ranks must run on all of them.
"""

import datetime
import math
import socket
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch

from samudra.datasets import ModelBatch
from samudra.stepper import TrainBatchOutput
from samudra.utils.device import using_gpu
from samudra.utils.distributed import is_main_process
from samudra.utils.train_progress import TrainBatchProgress
from samudra.utils.training_summary import (
    write_search_metrics,
    write_search_worker_status,
    write_training_summary,
)
from samudra.utils.wandb import WandBLogger

if TYPE_CHECKING:
    from samudra.config import SearchRunConfig
    from samudra.train import Trainer


@dataclass(frozen=True)
class BatchEnd:
    """A training batch, once its gradients are accumulated.

    ``logs`` holds the batch's metrics, averaged across ranks, as they are sent
    to W&B. ``progress`` says how much data the batch held, how long it took
    and whether the optimizer stepped after it.
    """

    batch: ModelBatch
    output: TrainBatchOutput
    progress: TrainBatchProgress
    logs: dict[str, Any]


@dataclass(frozen=True)
class EpochEnd:
    """An epoch, once it is trained, validated and checkpointed.

    ``logs`` holds everything logged for the epoch: ``train_logs``,
    ``validation_logs``, any rollout validation metrics, timings and training
    progress.
    """

    epoch: int
    train_logs: dict[str, Any]
    validation_logs: dict[str, Any]
    logs: dict[str, Any]


class Callback:
    """Observes training. Every hook does nothing until a subclass overrides it."""

    def on_fit_start(self, trainer: "Trainer") -> None:
        pass

    def on_epoch_start(self, trainer: "Trainer", epoch: int) -> None:
        pass

    def on_batch_end(self, trainer: "Trainer", end: BatchEnd) -> None:
        pass

    def on_epoch_end(self, trainer: "Trainer", end: EpochEnd) -> None:
        pass

    def on_fit_end(self, trainer: "Trainer") -> None:
        pass


class WandBLogging(Callback):
    """Logs each batch's and each epoch's metrics to Weights & Biases.

    Validation and the curriculum still log through the same logger directly.
    """

    def __init__(self, logger: WandBLogger) -> None:
        self.logger = logger

    def on_fit_start(self, trainer: "Trainer") -> None:
        self.logger.watch(trainer.model, log="all")

    def on_batch_end(self, trainer: "Trainer", end: BatchEnd) -> None:
        self.logger.log(end.logs, step=trainer.num_batches_seen)

    def on_epoch_end(self, trainer: "Trainer", end: EpochEnd) -> None:
        if is_main_process():
            self.logger.log(end.logs, step=trainer.num_batches_seen)

    def on_fit_end(self, trainer: "Trainer") -> None:
        self.logger.finish()


class SearchStatus(Callback):
    """Writes the files an architecture search reads to follow a run.

    A worker status records the first batch and the first optimizer step; each
    epoch then appends a row of metrics and replaces the training summary.
    """

    def __init__(self, output_dir: Path, search_run: "SearchRunConfig") -> None:
        self.output_dir = output_dir
        self.search_run = search_run

    def on_batch_end(self, trainer: "Trainer", end: BatchEnd) -> None:
        if not is_main_process():
            return
        status = {
            "batches_seen": trainer.num_batches_seen,
            "optimizer_steps": trainer.train_progress.optimizer_steps,
            "loss": float(end.logs["train/batch/loss"]),
            "data_load_seconds": end.logs["train/batch/data_load_time"],
            "data_wait_seconds": end.logs["train/batch/data_wait_time"],
            "batch_seconds": end.progress.batch_seconds,
        }
        if trainer.num_batches_seen == 1:
            write_search_worker_status(self.output_dir, "first_batch", **status)
        if (
            end.progress.optimizer_stepped
            and trainer.train_progress.optimizer_steps == 1
        ):
            write_search_worker_status(self.output_dir, "optimizer_step", **status)

    def on_epoch_end(self, trainer: "Trainer", end: EpochEnd) -> None:
        if not is_main_process():
            return
        train_loss = float(end.train_logs["train/mean/loss"])
        validation_loss = float(end.validation_logs["val/mean/loss"])
        write_training_summary(
            self.output_dir,
            self._summary(
                trainer,
                end,
                train_loss=train_loss,
                validation_loss=validation_loss,
            ),
        )
        write_search_metrics(
            self.output_dir,
            {
                **self.search_run.model_dump(),
                "train_loss": train_loss,
                "validation_loss": validation_loss,
                **end.logs,
            },
        )

    def _summary(
        self,
        trainer: "Trainer",
        end: EpochEnd,
        *,
        train_loss: float,
        validation_loss: float,
    ) -> dict[str, Any]:
        """The small local result an active search reads."""
        scalar_diagnostics: dict[str, int | float] = {}
        for name, value in {**end.train_logs, **end.validation_logs}.items():
            if isinstance(value, torch.Tensor):
                if value.numel() != 1:
                    continue
                value = value.item()
            if isinstance(value, bool):
                continue
            if isinstance(value, (int, float)) and math.isfinite(float(value)):
                scalar_diagnostics[name] = value
        return {
            **scalar_diagnostics,
            "epoch": end.epoch,
            "complete": end.epoch == trainer.epochs,
            "train_loss": train_loss,
            "validation_loss": validation_loss,
            "best_validation_score": float(trainer.best_validation_score),
            "validation_checkpoint_identity": trainer.validation_checkpoint_identity(),
            "epoch_train_seconds": end.logs["epoch_train_seconds"],
            "epoch_validation_seconds": end.logs["epoch_validation_seconds"],
            "epoch_total_seconds": end.logs["epoch_total_seconds"],
            "optimizer_steps": trainer.train_progress.optimizer_steps,
            "wandb_id": trainer.wandb_id,
            "wandb_name": trainer.wandb_name,
            "hostname": socket.gethostname(),
            "torch_version": torch.__version__,
            "device": str(trainer.device),
            "cuda_device_name": (
                torch.cuda.get_device_name(trainer.device) if using_gpu() else None
            ),
            "world_size": trainer.world_size,
            "completed_at": datetime.datetime.now(datetime.UTC).isoformat(),
            **self.search_run.model_dump(),
        }
