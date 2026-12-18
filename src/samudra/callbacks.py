# SPDX-FileCopyrightText: 2026 Samudra Authors
#
# SPDX-License-Identifier: Apache-2.0

"""Callbacks: code that observes training without being part of its math.

The trainer calls every callback's hooks in list order, on every rank. A hook
that should act once, such as writing a file, checks ``is_main_process()``;
one that communicates between ranks must run on all of them.

Order matters at the end of an epoch: validation callbacks add their metrics to
``EpochEnd.logs``, so a ``Checkpoint`` that monitors one of them comes after
them, and loggers come last.
"""

import contextlib
import datetime
import logging
import math
import os
import socket
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch

from samudra.datasets import ModelBatch
from samudra.emulator import CHECKPOINT_FORMAT, migrate_checkpoint
from samudra.utils.device import using_gpu
from samudra.utils.distributed import is_main_process
from samudra.utils.output import TrainBatchOutput
from samudra.utils.rollout_validation import should_run_on_epoch_freq
from samudra.utils.train import CheckpointPaths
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

logger = logging.getLogger(__name__)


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
    """An epoch, once it is trained.

    ``logs`` is what gets logged for the epoch. It starts with ``train_logs``,
    the epoch number, training progress and timings, and callbacks add to it:
    validation adds its metrics, and adds the seconds it took to
    ``epoch_total_seconds``.
    """

    epoch: int
    train_logs: dict[str, Any]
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


class Validation(Callback):
    """One-step validation: adds ``val/...`` metrics to the epoch's logs.

    For now it runs ``Trainer.validate_one_epoch``, which needs the trainer's
    validation loader (rebuilt at each curriculum stage), loss and EMA weights.
    The body moves here once the trainer takes a data object and this callback
    can be given its data directly.
    """

    def on_epoch_end(self, trainer: "Trainer", end: EpochEnd) -> None:
        start = time.perf_counter()
        logs = trainer.validate_one_epoch(end.epoch)
        seconds = time.perf_counter() - start
        logger.info(f"Achieved Validation Loss = {logs['val/mean/loss']:.3f}")
        end.logs.update(logs)
        end.logs["epoch_validation_seconds"] = seconds
        end.logs["epoch_total_seconds"] += seconds


class RolloutValidation(Callback):
    """Every ``frequency`` epochs, adds ``rollout_val/...`` metrics to the logs.

    Like ``Validation``, it runs the trainer's method until the trainer takes a
    data object.
    """

    def __init__(self, frequency: int) -> None:
        self.frequency = frequency

    def on_epoch_end(self, trainer: "Trainer", end: EpochEnd) -> None:
        if not should_run_on_epoch_freq(end.epoch, self.frequency):
            return
        start = time.perf_counter()
        logs = trainer.validate_rollout_one_epoch(end.epoch)
        seconds = time.perf_counter() - start
        end.logs.update(logs)
        end.logs["epoch_rollout_validation_seconds"] = seconds
        end.logs["epoch_total_seconds"] += seconds


class Checkpoint(Callback):
    """Writes and reads checkpoint files, and keeps the one with the best score.

    Every epoch saves the latest checkpoint, the latest EMA weights for
    inference, and every ``save_every`` epochs a numbered copy. On every
    ``monitor_every``-th epoch, ``logs[monitor]`` must be present; when it is
    finite and no worse than the best so far, that epoch is also saved as the
    best, with the EMA weights if training validates with them.

    A checkpoint holds the trainer's ``state_dict()``, the epoch, and the best
    score so far with its ``identity``, which names what the score measures. A
    resumed run keeps its best score only if the identity matches; otherwise
    the first scored epoch becomes the best.
    """

    def __init__(
        self,
        paths: CheckpointPaths,
        *,
        monitor: str,
        identity: dict[str, Any],
        monitor_every: int = 1,
        save_every: int,
    ) -> None:
        self.paths = paths
        self.monitor = monitor
        self.identity = identity
        self.monitor_every = monitor_every
        self.save_every = save_every
        self.best_score = float("inf")

    def on_epoch_end(self, trainer: "Trainer", end: EpochEnd) -> None:
        if not is_main_process():
            return
        epoch = end.epoch
        score = (
            float(end.logs[self.monitor])
            if should_run_on_epoch_freq(epoch, self.monitor_every)
            else None
        )
        with trainer.eval_weights():
            if score is not None and math.isfinite(score) and score <= self.best_score:
                logger.info(
                    f"Epoch validation checkpoint score ({score:.3f}) is lower than "
                    f"previous best score ({self.best_score:.3f})."
                )
                logger.info(
                    "Saving best validation checkpoint to "
                    f"{self.paths.best_validation_checkpoint_path}"
                )
                self.best_score = score
                self.save(trainer, epoch, self.paths.best_validation_checkpoint_path)

        logger.info(f"Saving latest checkpoint to {self.paths.latest_checkpoint_path}")
        self.save(trainer, epoch, self.paths.latest_checkpoint_path)
        if epoch > 0 and epoch % self.save_every == 0:
            path = self.paths.latest_checkpoint_path_with_epoch(epoch)
            logger.info(f"Saving per-epoch checkpoint to {path}")
            self.save(trainer, epoch, path)

        logger.info(f"Saving latest EMA checkpoint to {self.paths.ema_checkpoint_path}")
        self.save(trainer, epoch, self.paths.ema_checkpoint_path, for_inference=True)

    def save(
        self,
        trainer: "Trainer",
        epoch: int,
        path: Path,
        *,
        for_inference: bool = False,
    ) -> None:
        """Atomically write a checkpoint of ``trainer`` after ``epoch``.

        ``for_inference`` saves the EMA weights as the model's, without the
        EMA's separate copy.
        """
        # The state aliases the live weights, so write it before restoring the
        # raw ones: copying would allocate another whole model.
        weights = trainer.ema_weights() if for_inference else contextlib.nullcontext()
        with (
            weights,
            tempfile.NamedTemporaryFile(dir=Path(path).parent, delete=False) as tmp,
        ):
            checkpoint = {
                "format_version": CHECKPOINT_FORMAT,
                "epoch": epoch,
                **trainer.state_dict(include_ema_params=not for_inference),
                "best_validation_score": self.best_score,
                "validation_checkpoint_identity": self.identity,
            }
            torch.save(checkpoint, tmp.name)
            os.replace(tmp.name, path)

    @staticmethod
    def read(path: str | Path, device: torch.device | str) -> dict[str, Any]:
        """A checkpoint file, in the layout this version of samudra loads."""
        logger.info(f"Loading checkpoint from {path}")
        return migrate_checkpoint(torch.load(path, map_location=torch.device(device)))

    def restore(self, checkpoint: dict[str, Any]) -> None:
        """Resume with the best score of a checkpoint ``read`` returned."""
        # Checkpoints from before scores had identities scored validation loss.
        saved = checkpoint.get(
            "validation_checkpoint_identity", {"metric": "validation_loss"}
        )
        self.best_score = (
            checkpoint["best_validation_score"]
            if saved == self.identity
            else float("inf")
        )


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

    def __init__(
        self,
        output_dir: Path,
        search_run: "SearchRunConfig",
        checkpoint: Checkpoint,
    ) -> None:
        self.output_dir = output_dir
        self.search_run = search_run
        # The search ranks runs by the checkpoint's best score.
        self.checkpoint = checkpoint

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
        validation_loss = float(end.logs["val/mean/loss"])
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
        validation_logs = {k: v for k, v in end.logs.items() if k.startswith("val/")}
        for name, value in {**end.train_logs, **validation_logs}.items():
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
            "best_validation_score": float(self.checkpoint.best_score),
            "validation_checkpoint_identity": self.checkpoint.identity,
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
