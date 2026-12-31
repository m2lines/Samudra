# SPDX-FileCopyrightText: 2026 Samudra Authors
#
# SPDX-License-Identifier: Apache-2.0

"""Callbacks: code that observes training without being part of its math.

The trainer calls every callback's hooks in list order, on every rank. A hook
that should act once, such as writing a file, checks ``is_main_process()``;
one that communicates between ranks must run on all of them.

Order matters at the end of an epoch: validation callbacks, and any other
callback, add their metrics to ``EpochEnd.logs``, so a ``Checkpoint`` that
monitors one of them comes after them, and loggers come last.
"""

import contextlib
import datetime
import logging
import math
import os
import socket
import tempfile
import time
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch
from tqdm.auto import tqdm

from samudra.aggregator import Aggregator
from samudra.aggregator.loss import (
    get_channel_loss_dict,
    get_channel_loss_scale_dict,
    get_depth_loss_dict,
    get_variable_loss_dict,
)
from samudra.aggregator.validate.rollout import RolloutValidationAggregator
from samudra.constants import DataLayout
from samudra.curriculum import TrainStage
from samudra.data import OceanData
from samudra.datasets import TrainBatch
from samudra.emulator import CHECKPOINT_FORMAT, migrate_checkpoint
from samudra.objective import TrainBatchOutput
from samudra.stepper import validate_batch, validate_rollout
from samudra.utils.distributed import all_reduce_mean, is_main_process
from samudra.utils.logging import MetricLogger
from samudra.utils.loss import DynamicLoss, LossFnWithContext
from samudra.utils.rollout_validation import (
    RolloutValidationSpec,
    should_log_validation_images,
    should_run_on_epoch_freq,
)
from samudra.utils.score import ScoreMode, rank_score, worst_score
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

    ``batch`` is what the trainer's loader yielded: a ``ModelBatch`` with the
    library's data, or a loader's own ``TrainBatch``. ``logs`` holds the
    batch's metrics, averaged across ranks, as they are sent to W&B.
    ``progress`` says how much data the batch held, how long it took and
    whether the optimizer stepped after it.
    """

    batch: TrainBatch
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
    """Observes training. Every hook does nothing until a subclass overrides it.

    ``on_fit_start`` runs before any data is loaded, so a callback that can't
    work with a trainer (with its data, say) can raise there rather than
    partway through a run.
    """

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


def _require_loss_per_channel(callback: Callback, trainer: "Trainer") -> None:
    if not trainer.reports_loss_per_channel:
        raise ValueError(
            f"{type(callback).__name__} reads the objective's per-channel loss, "
            f"and {type(trainer.objective).__name__} doesn't report one (it "
            "doesn't set reports_loss_per_channel = True)"
        )


class PerChannelLoss(Callback):
    """Logs the objective's per-channel loss by channel, depth and variable.

    ``layout`` names the channels: ``TrainBatchOutput.loss_per_channel`` holds
    one value for each of its prognostic channels, in order, for each output
    step. Each batch adds ``train/loss/channel/<name>_loss``,
    ``train/loss/depth/depth_<depth>_loss`` and
    ``train/loss/variable/<variable>_loss`` to its logs, from the trainer's
    mean over ranks, and the epoch adds their means over its batches to its
    logs. It runs no collective.

    It needs an objective that reports a per-channel loss
    (``reports_loss_per_channel``), and stops a fit before it starts
    otherwise. ``build_trainer`` adds it for one. Place it before the loggers,
    and before a ``Checkpoint`` that monitors one of its metrics.
    """

    def __init__(self, layout: DataLayout) -> None:
        self.layout = layout
        self._device_layout: DataLayout | None = None
        self._sum: torch.Tensor | None = None
        self._batches = 0

    def on_fit_start(self, trainer: "Trainer") -> None:
        _require_loss_per_channel(self, trainer)

    def on_epoch_start(self, trainer: "Trainer", epoch: int) -> None:
        self._sum, self._batches = None, 0

    def on_batch_end(self, trainer: "Trainer", end: BatchEnd) -> None:
        # The trainer checks every batch against reports_loss_per_channel.
        assert end.output.loss_per_channel is not None
        with torch.no_grad():
            loss_per_channel = end.output.loss_per_channel.detach()
            end.logs.update(self._logs(loss_per_channel))
            self._sum = (
                loss_per_channel.clone()
                if self._sum is None
                else self._sum + loss_per_channel
            )
            self._batches += 1

    def on_epoch_end(self, trainer: "Trainer", end: EpochEnd) -> None:
        if self._sum is None:
            return
        means = {
            key: value.item()
            for key, value in self._logs(self._sum / self._batches).items()
        }
        # train_logs too, which the search summary reads.
        end.train_logs.update(means)
        end.logs.update(means)

    def _logs(self, loss_per_channel: torch.Tensor) -> dict[str, torch.Tensor]:
        if self._device_layout is None:
            # Its indices select channels on the device the losses are on.
            self._device_layout = self.layout.to(loss_per_channel.device)
        layout = self._device_layout
        return {
            **get_channel_loss_dict("train", loss_per_channel, data_layout=layout),
            **get_depth_loss_dict("train", loss_per_channel, data_layout=layout),
            **get_variable_loss_dict("train", loss_per_channel, data_layout=layout),
        }


class LossScales(Callback):
    """Adds a ``DynamicLoss``'s channel weights to each batch's logs.

    It logs each weight, each channel's loss before weighting, and their mean,
    ``train/batch/loss_unscaled``, naming the channels by ``layout``. It needs
    an objective that reports a per-channel loss
    (``reports_loss_per_channel``), and stops a fit before it starts
    otherwise. Place it before the loggers.
    """

    def __init__(self, loss_fn: DynamicLoss, layout: DataLayout) -> None:
        self.loss_fn = loss_fn
        self.layout = layout
        self._device_layout: DataLayout | None = None

    def on_fit_start(self, trainer: "Trainer") -> None:
        _require_loss_per_channel(self, trainer)

    def on_batch_end(self, trainer: "Trainer", end: BatchEnd) -> None:
        # The trainer checks every batch against reports_loss_per_channel.
        assert end.output.loss_per_channel is not None
        if self._device_layout is None:
            self._device_layout = self.layout.to(trainer.device)
        with torch.no_grad():
            loss_scale_per_channel = self.loss_fn.loss_scale_per_channel()
            # Reshape from time-major channels to [input_step, variable] and
            # average along the history dimension.
            loss_per_channel = end.output.loss_per_channel.reshape(
                -1, loss_scale_per_channel.shape[0]
            ).mean(dim=0)

            unscaled_loss_per_channel = loss_per_channel / loss_scale_per_channel
            unscaled_loss = torch.mean(unscaled_loss_per_channel)

            end.logs.update(
                {
                    **get_channel_loss_scale_dict(
                        label="train",
                        loss_scale_per_channel=loss_scale_per_channel,
                        data_layout=self._device_layout,
                    ),
                    **get_channel_loss_dict(
                        label="train",
                        loss_per_channel=unscaled_loss_per_channel,
                        data_layout=self._device_layout,
                        loss_name="loss_unscaled",
                    ),
                    "train/batch/loss_unscaled": unscaled_loss,
                }
            )


class ProgressBar(Callback):
    """A progress bar over each epoch's training batches, with the loss.

    The bar shows each batch's training loss as it goes. When the epoch ends
    it shows the epoch's mean training loss and, if a ``Validation`` callback
    comes before this one in the list, the validation loss. ``tqdm`` draws a
    widget in notebooks (including Colab) and text in a terminal. Only the
    main process draws it.
    """

    # None outside an epoch, as in the optimizer-step probe a search runs.
    _bar: tqdm | None = None

    def on_epoch_start(self, trainer: "Trainer", epoch: int) -> None:
        total = len(trainer.train_loader)
        if trainer.max_train_batches is not None:
            total = min(total, trainer.max_train_batches)
        self._bar = tqdm(
            total=total,
            desc=f"Epoch {epoch}/{trainer.epochs}",
            unit="batch",
            dynamic_ncols=True,
            disable=not is_main_process(),
        )

    def on_batch_end(self, trainer: "Trainer", end: BatchEnd) -> None:
        if self._bar is None:
            return
        self._bar.set_postfix(loss=f"{float(end.logs['train/batch/loss']):.4f}")
        self._bar.update()

    def on_epoch_end(self, trainer: "Trainer", end: EpochEnd) -> None:
        if self._bar is None:
            return
        postfix = {"loss": f"{float(end.train_logs['train/mean/loss']):.4f}"}
        if "val/mean/loss" in end.logs:
            postfix["val_loss"] = f"{float(end.logs['val/mean/loss']):.4f}"
        self._bar.set_postfix(postfix)
        self._bar.close()
        self._bar = None


class Validation(Callback):
    """One-step validation: adds ``val/...`` metrics to the logs.

    Runs the emulator one step on each batch of the trainer's validation
    loader, under the trainer's evaluation weights, and scores it with
    ``loss_fn`` and the validation aggregators on ``data``'s primary source.

    It runs every ``every_epochs`` epochs (1-based: epochs 1, 1 + N, ...;
    every epoch when neither is given) and adds to the epoch's logs, or
    instead every ``every_updates`` optimizer
    updates, mid-epoch, adding to the logs of the batch whose update it
    follows; then training resumes in training mode. If the trainer's
    objective defines ``validate``, it also runs on each batch, and its
    metrics are logged as ``val/<name>``; see ``Objective``. With
    ``log_images``, it adds images every ``image_every`` epochs (1-based:
    epochs 1, 1 + image_every, ...), or with ``every_updates`` every
    ``image_every`` validations. ``max_batches`` caps the batches, for
    debugging.

    It scores the trainer's validation batches with ``data``'s grid,
    statistics and layout, so ``data`` must be the data the trainer trains on,
    the same object. A fit with other data, including a loader's own batch
    type, stops before it loads any; validate such a run with a callback of
    your own.
    """

    def __init__(
        self,
        data: OceanData,
        loss_fn: LossFnWithContext,
        *,
        log_images: bool = False,
        image_every: int = 10,
        max_batches: int | None = None,
        every_epochs: int | None = None,
        every_updates: int | None = None,
    ) -> None:
        if every_epochs is not None and every_updates is not None:
            raise ValueError("Set one of every_epochs or every_updates")
        if every_updates is None and every_epochs is None:
            every_epochs = 1
        for name, every in (
            ("every_epochs", every_epochs),
            ("every_updates", every_updates),
        ):
            if every is not None and every < 1:
                raise ValueError(f"{name} must be positive, got {every}")
        self.data = data
        self.loss_fn = loss_fn
        self.log_images = log_images
        self.image_every = image_every
        self.max_batches = max_batches
        self.every_epochs = every_epochs
        self.every_updates = every_updates

    def on_batch_end(self, trainer: "Trainer", end: BatchEnd) -> None:
        if self.every_updates is None or not end.progress.optimizer_stepped:
            return
        updates = trainer.train_progress.optimizer_steps
        if updates % self.every_updates:
            return
        start = time.perf_counter()
        # The epoch being trained; it ends after this batch at the earliest.
        logs = self.validate(
            trainer,
            trainer.start_epoch,
            images=should_log_validation_images(
                updates // self.every_updates, self.image_every
            ),
        )
        trainer.model.train(True)
        logger.info(
            f"Achieved Validation Loss = {logs['val/mean/loss']:.3f} after "
            f"{updates} updates"
        )
        end.logs.update(logs)
        end.logs["validation_seconds"] = time.perf_counter() - start

    def on_fit_start(self, trainer: "Trainer") -> None:
        if trainer.data is not self.data:
            raise ValueError(
                "Validation scores the trainer's validation batches with its own "
                "data's grid and statistics, but the trainer trains on other data "
                f"(a {type(trainer.data).__name__}). Pass Validation the data "
                "object the trainer was built with; for a loader's own batch "
                "type, validate with a callback of your own."
            )

    def on_epoch_end(self, trainer: "Trainer", end: EpochEnd) -> None:
        if self.every_epochs is None or not should_run_on_epoch_freq(
            end.epoch, self.every_epochs
        ):
            return
        start = time.perf_counter()
        logs = self.validate(trainer, end.epoch)
        seconds = time.perf_counter() - start
        logger.info(f"Achieved Validation Loss = {logs['val/mean/loss']:.3f}")
        end.logs.update(logs)
        end.logs["epoch_validation_seconds"] = seconds
        end.logs["epoch_total_seconds"] += seconds

    def validate(
        self, trainer: "Trainer", epoch: int, *, images: bool | None = None
    ) -> Mapping[str, Any]:
        """The ``val/...`` metrics of ``trainer``'s emulator at ``epoch``.

        ``images`` says whether to add images, when ``log_images`` is set; by
        default, every ``image_every`` epochs.
        """
        if images is None:
            images = should_log_validation_images(epoch, self.image_every)
        data, device = self.data, trainer.device
        trainer.model.eval()
        source = data.primary_source
        aggregator = Aggregator.get_validation_aggregator(
            source.metadata,
            data.input_steps,
            data.output_steps,
            source.spherical_area_weights.to(device),
            data.output_steps * len(data.layout.prognostic_var_names),
            data.layout.to(device),
            data.preprocessor,
            include_image_aggregators=self.log_images and images,
        )
        metric_logger = MetricLogger(delimiter="  ")
        header = f"One-Step Validation Epoch: [{epoch}]"
        # The trainer checked these once: an objective that validates has
        # declared metrics.
        validates, declared = trainer.validates, trainer.metrics
        # The objective's metrics, summed over this rank's batches.
        metric_sums = torch.zeros(len(declared.names) if declared else 0, device=device)
        metric_batches = 0

        with torch.no_grad(), trainer.eval_weights():
            for batch_index, batch in enumerate(
                metric_logger.log_every(trainer.val_loader, 1, header)
            ):
                if self.max_batches is not None and batch_index >= self.max_batches:
                    break
                output = validate_batch(trainer.model, batch, self.loss_fn)
                aggregator.record_validation_batch(output)
                metric_logger.update(loss=output.loss)
                if validates is not None and declared is not None:
                    metric_sums += declared.stack(
                        validates.validate(trainer.model, batch), device
                    )
                    metric_batches += 1

        logger.info("Aggregating validation logs")
        logs = dict(aggregator.get_logs(label="val"))
        if validates is not None and declared is not None:
            # Like the loss, a mean over batches, then over ranks.
            means = all_reduce_mean(metric_sums / metric_batches)
            declared.log(logs, "val", means)
        return logs


class RolloutValidation(Callback):
    """Every ``every`` epochs, adds ``rollout_val/...`` metrics to the logs.

    Rolls the emulator out over ``data``'s validation period from its first
    state, on rank 0 only, while the other ranks wait. The horizon is
    ``model_steps`` (-1 for as many as the period holds), or with ``days``,
    one horizon per entry, each logged as ``rollout_val/<n>d/...``. Day horizons
    count from the newest input state, and only whole model calls are scored, so
    a horizon that ends partway through a call rounds down, with a warning.
    ``steps_forward`` bounds how many steps' targets are read at once.
    """

    def __init__(
        self,
        data: OceanData,
        *,
        every: int = 1,
        model_steps: int = -1,
        days: Sequence[int] = (),
        steps_forward: int = 200,
    ) -> None:
        self.data = data
        self.every = every
        self.model_steps = model_steps
        self.days = list(days)
        self.steps_forward = steps_forward
        self._process_group: torch.distributed.ProcessGroup | None = None

    def on_epoch_end(self, trainer: "Trainer", end: EpochEnd) -> None:
        if not should_run_on_epoch_freq(end.epoch, self.every):
            return
        start = time.perf_counter()
        logs = self.validate(trainer, end.epoch)
        seconds = time.perf_counter() - start
        end.logs.update(logs)
        end.logs["epoch_rollout_validation_seconds"] = seconds
        end.logs["epoch_total_seconds"] += seconds

    def _get_process_group(self) -> torch.distributed.ProcessGroup:
        # The rollout on rank 0 can take much longer than the default NCCL
        # collective timeout, which would abort training while the other ranks
        # wait. Waiting in a CPU (gloo) barrier with an explicit long timeout
        # keeps the NCCL watchdog out of the picture.
        if self._process_group is None:
            self._process_group = torch.distributed.new_group(
                backend="gloo", timeout=datetime.timedelta(hours=12)
            )
        return self._process_group

    @contextlib.contextmanager
    def _on_rank_0(self, trainer: "Trainer") -> Iterator[bool]:
        if trainer.distributed is None:
            yield is_main_process()
            return
        group = self._get_process_group()
        if is_main_process():
            try:
                yield True
            finally:
                torch.distributed.barrier(group=group)
        else:
            torch.distributed.barrier(group=group)
            yield False

    def validate(self, trainer: "Trainer", epoch: int) -> dict[str, Any]:
        """The ``rollout_val/...`` metrics of ``trainer``'s emulator at ``epoch``."""
        data, device = self.data, trainer.device
        if len(data.train_sources) > 1:
            logger.info(
                "Skipping rollout validation because it currently supports only "
                "single-source training."
            )
            return {}

        with self._on_rank_0(trainer) as should_validate:
            if not should_validate:
                return {}

            trainer.model.eval()
            rollout_dataset = data.validation_rollout()

            available_steps = len(rollout_dataset)
            if available_steps == 0:
                logger.warning(
                    "Skipping rollout validation because val_time does not contain "
                    "enough timesteps for one autoregressive rollout step."
                )
                return {}

            # Leads count from the newest input state. Targets are all later times, even
            # if the last few don't fill a model call: a day horizon has to fit the
            # data, then rounds down.
            times = data.validation_source.time.values
            start_time = times[data.input_steps - 1]
            target_times = times[data.input_steps :]
            if self.days:
                specs = [
                    RolloutValidationSpec.from_day_horizon(
                        days=days,
                        start_time=start_time,
                        target_times=target_times,
                        output_steps=data.output_steps,
                    )
                    for days in self.days
                ]
                for days, spec in zip(self.days, specs, strict=True):
                    if spec.last_lead_days < days:
                        logger.warning(
                            f"The {spec.label} rollout validation horizon ends at "
                            f"+{spec.last_lead_days:g} days: another model call of "
                            f"{data.output_steps} output step(s) would pass "
                            f"{days} days."
                        )
            else:
                if self.model_steps > available_steps:
                    logger.warning(
                        f"Requested rollout_validation.model_steps="
                        f"{self.model_steps}, "
                        f"but val_time only supports {available_steps} model steps. "
                        f"Using {available_steps} steps."
                    )
                specs = [
                    RolloutValidationSpec.from_model_steps(
                        requested_steps=self.model_steps,
                        available_steps=available_steps,
                        start_time=start_time,
                        target_times=target_times,
                        output_steps=data.output_steps,
                    )
                ]
            logs: dict[str, Any] = {}
            with torch.no_grad(), trainer.eval_weights():
                aggregators_by_step: dict[int, RolloutValidationAggregator] = {}
                labels_by_step: dict[int, str] = {}
                for spec in specs:
                    if spec.model_steps in aggregators_by_step:
                        raise ValueError(
                            f"rollout_validation.days resolved two horizons to the "
                            f"same {spec.model_steps} model steps "
                            f"({labels_by_step[spec.model_steps]} and {spec.label}); "
                            "use more widely spaced day horizons."
                        )
                    logger.info(
                        f"Rollout Validation Epoch: [{epoch}] using {spec.model_steps} "
                        f"model steps ({spec.target_timesteps} target timesteps) "
                        f"for {spec.label}, scoring forecast leads "
                        f"+{spec.first_lead_days:g} to +{spec.last_lead_days:g} days."
                    )
                    label = f"rollout_val/{spec.label}" if self.days else "rollout_val"
                    logs[f"{label}/first_lead_days"] = spec.first_lead_days
                    logs[f"{label}/last_lead_days"] = spec.last_lead_days
                    aggregators_by_step[spec.model_steps] = RolloutValidationAggregator(
                        output_steps=data.output_steps,
                        area_weights=data.primary_source.spherical_area_weights.to(
                            device
                        ),
                        preprocessor=data.preprocessor,
                        data_layout=data.layout.to(device),
                        prognostic_var_names=data.layout.prognostic_var_names,
                        distributed_reduce=False,
                    )
                    labels_by_step[spec.model_steps] = label

                validate_rollout(
                    model=trainer.model,
                    dataset=rollout_dataset,
                    aggregators_by_step=aggregators_by_step,
                    epoch=epoch,
                    num_model_steps=max(aggregators_by_step),
                    # Keep validation target materialization small. A 360-day
                    # rollout with two output steps is 36 model steps; loading that full
                    # target block at once can stall on large Zarr data.
                    num_model_steps_forward=self.steps_forward,
                )

                for horizon_steps, rollout_aggregator in aggregators_by_step.items():
                    label = labels_by_step[horizon_steps]
                    logs.update(rollout_aggregator.get_logs(label=label))

            logger.info("Aggregating rollout validation logs")
            return logs


class Checkpoint(Callback):
    """Writes and reads checkpoint files, and keeps the one with the best score.

    Every epoch saves the latest checkpoint, the latest EMA weights for
    inference, and every ``save_every`` epochs a numbered copy. On every
    ``monitor_every``-th epoch, ``logs[monitor]`` must be present; when it is
    finite and no worse than the best so far, that epoch is also saved as the
    best, with the EMA weights if training validates with them. ``mode`` says
    which scores are better: lower (``"min"``), higher (``"max"``), or nearer a
    target (``TargetMode(target=...)``). A batch whose logs hold ``monitor``
    (validation that runs every so many optimizer updates puts it there, and
    then ``monitor_every`` is ``None``) is scored the same way, and saved as
    the best with the weights after that update; its checkpoint records the
    last whole epoch and is marked ``mid_epoch``, so it can be evaluated or
    fine-tuned from, but training can't resume from it. With
    ``monitor_every`` ``None``, a batch that logs other metrics of the
    monitor's group (the part of its name before the first ``/``) but not
    the monitor raises, rather than never scoring it.

    A checkpoint holds the trainer's ``state_dict()``, the epoch, ``extra``
    (such as the W&B run a resumed run continues), and the best score so far
    with its ``identity``, which names what the score measures. A resumed run
    keeps its best score only if the identity matches; otherwise the first
    scored epoch becomes the best.
    """

    def __init__(
        self,
        paths: CheckpointPaths,
        *,
        monitor: str,
        identity: dict[str, Any],
        monitor_every: int | None = 1,
        mode: ScoreMode = "min",
        save_every: int,
        extra: Mapping[str, Any] | None = None,
    ) -> None:
        self.paths = paths
        self.monitor = monitor
        self.identity = identity
        self.monitor_every = monitor_every
        self.mode = mode
        self.save_every = save_every
        self.extra = dict(extra or {})
        self.best_score = worst_score(mode)

    def on_batch_end(self, trainer: "Trainer", end: BatchEnd) -> None:
        if self.monitor not in end.logs:
            if self.monitor_every is None:
                self._require_monitor_with_its_group(end.logs)
            return
        if not is_main_process():
            return
        self._keep_if_best(
            trainer,
            float(end.logs[self.monitor]),
            trainer.start_epoch - 1,
            mid_epoch=True,
        )

    def _require_monitor_with_its_group(self, logs: Mapping[str, Any]) -> None:
        """Raise if ``logs`` hold metrics of the monitor's group (``val/`` for
        ``val/mean/loss``) but not the monitor, which would otherwise never be
        scored. Every rank's logs have the same keys, so every rank raises.
        """
        group = self.monitor.split("/", 1)[0] + "/"
        if others := sorted(key for key in logs if key.startswith(group)):
            raise KeyError(
                f"The checkpoint monitors {self.monitor!r}, which a batch didn't "
                f"log, though it logged {others[0]!r} and other {group} metrics. "
                "Check validation_score, and that the callback or objective "
                "that reports it runs before the checkpoint."
            )

    def on_epoch_end(self, trainer: "Trainer", end: EpochEnd) -> None:
        if not is_main_process():
            return
        epoch = end.epoch
        if self.monitor_every is not None and should_run_on_epoch_freq(
            epoch, self.monitor_every
        ):
            if self.monitor not in end.logs:
                raise KeyError(
                    f"The checkpoint monitors {self.monitor!r}, which epoch {epoch} "
                    "did not log. Check validation_score, and that the callback or "
                    "objective that reports it runs before the checkpoint."
                )
            self._keep_if_best(trainer, float(end.logs[self.monitor]), epoch)

        logger.info(f"Saving latest checkpoint to {self.paths.latest_checkpoint_path}")
        self.save(trainer, epoch, self.paths.latest_checkpoint_path)
        if epoch > 0 and epoch % self.save_every == 0:
            path = self.paths.latest_checkpoint_path_with_epoch(epoch)
            logger.info(f"Saving per-epoch checkpoint to {path}")
            self.save(trainer, epoch, path)

        logger.info(f"Saving latest EMA checkpoint to {self.paths.ema_checkpoint_path}")
        self.save(trainer, epoch, self.paths.ema_checkpoint_path, for_inference=True)

    def _keep_if_best(
        self, trainer: "Trainer", score: float, epoch: int, *, mid_epoch: bool = False
    ) -> None:
        """Save the trainer as the best checkpoint if ``score`` is."""
        if not (
            math.isfinite(score)
            and rank_score(score, self.mode) <= rank_score(self.best_score, self.mode)
        ):
            return
        logger.info(
            f"Validation checkpoint score ({score:.3f}) is no worse than the "
            f"previous best score ({self.best_score:.3f})."
        )
        logger.info(
            "Saving best validation checkpoint to "
            f"{self.paths.best_validation_checkpoint_path}"
        )
        self.best_score = score
        with trainer.eval_weights():
            self.save(
                trainer,
                epoch,
                self.paths.best_validation_checkpoint_path,
                mid_epoch=mid_epoch,
            )

    def save(
        self,
        trainer: "Trainer",
        epoch: int,
        path: Path,
        *,
        for_inference: bool = False,
        mid_epoch: bool = False,
    ) -> None:
        """Atomically write a checkpoint of ``trainer`` after ``epoch``.

        ``for_inference`` saves the EMA weights as the model's, without the
        EMA's separate copy. ``mid_epoch`` marks a checkpoint saved partway
        through the epoch after ``epoch``, which can be evaluated or
        fine-tuned from but not resumed.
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
                **trainer.state_dict(include_ema_params=not for_inference),
                "epoch": epoch,
                **self.extra,
                "best_validation_score": self.best_score,
                "validation_checkpoint_identity": self.identity,
            }
            if mid_epoch:
                checkpoint["mid_epoch"] = True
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
            else worst_score(self.mode)
        )


class WandBLogging(Callback):
    """Logs each batch's and each epoch's metrics to Weights & Biases.

    It also logs each curriculum stage's batch settings when training enters
    the stage. Validation's image aggregators make their images through the
    same logger.
    """

    def __init__(self, logger: WandBLogger) -> None:
        self.logger = logger
        self._stage: TrainStage | None = None

    def on_fit_start(self, trainer: "Trainer") -> None:
        self.logger.watch(trainer.model, log="all")

    def on_epoch_start(self, trainer: "Trainer", epoch: int) -> None:
        if (stage := trainer.stage) is None or stage == self._stage:
            return
        self._stage = stage
        if not (self.logger.enabled and is_main_process()):
            return
        local_effective = stage.batch_size * stage.gradient_accumulation_steps
        global_effective = local_effective * trainer.world_size
        # Same keys as before stages could change the batch, so runs compare.
        self.logger.log(
            {
                "config/curriculum_stage": stage.index,
                "config/rollout_length": stage.length,
                "config/effective_batch_size": global_effective,
                "config/local_batch_size": stage.batch_size,
                "config/local_effective_batch_size": local_effective,
                "config/world_size": trainer.world_size,
                "config/global_microbatch_size": stage.batch_size * trainer.world_size,
                "config/global_effective_batch_size": global_effective,
            },
            step=trainer.num_batches_seen,
        )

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
        *,
        wandb_id: str | None = None,
        wandb_name: str | None = None,
    ) -> None:
        self.output_dir = output_dir
        self.search_run = search_run
        # The search ranks runs by the checkpoint's best score.
        self.checkpoint = checkpoint
        self.wandb_id = wandb_id
        self.wandb_name = wandb_name

    def on_batch_end(self, trainer: "Trainer", end: BatchEnd) -> None:
        if not is_main_process():
            return
        status = {
            "batches_seen": trainer.num_batches_seen,
            "optimizer_steps": trainer.train_progress.optimizer_steps,
            "loss": float(end.logs["train/batch/loss"]),
            # None for a batch that doesn't know its load time.
            "data_load_seconds": end.logs.get("train/batch/data_load_time"),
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
            "wandb_id": self.wandb_id,
            "wandb_name": self.wandb_name,
            "hostname": socket.gethostname(),
            "torch_version": torch.__version__,
            "device": str(trainer.device),
            "cuda_device_name": (
                torch.cuda.get_device_name(trainer.device)
                if trainer.device.type == "cuda"
                else None
            ),
            "world_size": trainer.world_size,
            "completed_at": datetime.datetime.now(datetime.UTC).isoformat(),
            **self.search_run.model_dump(),
        }
