# SPDX-FileCopyrightText: 2026 Samudra Authors
#
# SPDX-License-Identifier: Apache-2.0

import contextlib
import dataclasses
import datetime
import gc
import logging
import math
import os
import time
import warnings
from collections import OrderedDict
from collections.abc import Callable, Iterable, Iterator, Sequence
from functools import partial
from typing import TYPE_CHECKING, Any, Literal

import dask
import torch
import torch.nn as nn

from samudra.backend import init_train_backend
from samudra.callbacks import (
    BatchEnd,
    Callback,
    Checkpoint,
    EpochEnd,
    PerChannelLoss,
    RolloutValidation,
    SearchStatus,
    Validation,
    WandBLogging,
)
from samudra.config import TrainConfig, checkpoint_monitor
from samudra.curriculum import Curriculum, TrainStage
from samudra.data import OceanData, StageLoaders, TrainerData
from samudra.datasets import ModelBatch, TrainBatch, TrainBatchLoader
from samudra.emulator import Emulator
from samudra.objective import (
    Objective,
    ObjectiveLoss,
    ObjectiveSpec,
    TrainBatchOutput,
    Validates,
    Window,
    reports_loss_per_channel,
)
from samudra.utils.distributed import (
    all_reduce_mean,
    all_reduce_sum,
    get_world_size,
    is_main_process,
    require_same_on_every_rank,
    set_seed,
)
from samudra.utils.ema import EMA, EMATracker
from samudra.utils.logging import (
    MetricLogger,
    SmoothedValue,
    get_model_summary,
    handle_logging,
    handle_warnings,
)
from samudra.utils.metrics import DeclaredMetrics, declare
from samudra.utils.train import CheckpointPaths
from samudra.utils.train_progress import TrainProgress
from samudra.utils.wandb import WandBLogger

if TYPE_CHECKING:
    from samudra.config import DistributedConfig

logger = logging.getLogger(__name__)

# A debug run trains on this many batches per epoch.
DEBUG_TRAIN_BATCHES = 4


def _backward_and_sync(
    module: nn.parallel.DistributedDataParallel, loss: torch.Tensor
) -> None:
    """Only step on accumulated gradients after DDP has reduced them."""

    def trainable() -> Iterator[nn.Parameter]:
        for name, parameter in module.module.named_parameters():
            if parameter.requires_grad and name not in module.parameters_to_ignore:
                yield parameter

    # Default DDP requires every parameter, so watching one is enough. With
    # unused-parameter detection any trainable subset may participate.
    watched = (
        tuple(trainable()) if module.find_unused_parameters else (next(trainable()),)
    )
    reached = False

    def mark_reached(grad: torch.Tensor) -> None:
        nonlocal reached
        reached = True

    with torch.autograd.graph.register_multi_grad_hook(
        watched, mark_reached, mode="any"
    ):
        loss.backward()

    # The reducer detects unfinished buckets, but a disconnected loss starts
    # no reduction at all. Earlier microbatches can still have local gradients.
    module._check_reducer_finalized()
    if not reached and any(p.grad is not None for p in trainable()):
        raise RuntimeError(
            "The final backward did not reach any trained parameter. "
            "DDP did not synchronize the accumulated gradients."
        )


@contextlib.contextmanager
def _no_sync(module: nn.parallel.DistributedDataParallel) -> Iterator[None]:
    # no_sync also skips buffer broadcasts on the next forward. Keep those
    # broadcasts for models and objectives that update buffers between batches.
    forward_sync = module.require_forward_param_sync
    with module.no_sync():
        try:
            yield
        finally:
            module.require_forward_param_sync = forward_sync


OptimizerFactory = Callable[[Iterable[nn.Parameter]], torch.optim.Optimizer]
ScheduleFactory = Callable[
    [torch.optim.Optimizer], torch.optim.lr_scheduler.LRScheduler
]


def _training_window(
    objective: Objective, emulator: Emulator, stage: TrainStage
) -> Window:
    """The window training reads in ``stage``: the objective's, with the
    inputs the emulator's steps and start need.
    """
    window = objective.window(stage)
    return dataclasses.replace(
        window,
        inputs=tuple(dict.fromkeys(window.inputs + emulator.inputs)),
        start_inputs=tuple(dict.fromkeys(window.start_inputs + emulator.start_inputs)),
    )


_PLAIN_SCALARS = (bool, int, float, str, bytes, type(None))


def _require_plain_state(state: Any, owner: str, path: str = "state") -> None:
    """Fail unless ``state`` is tensors and plain values, which a checkpoint
    loads without unpickling code (``torch.load``'s ``weights_only``).

    Checked when a checkpoint is saved, so a run that couldn't resume fails
    at its first save, not when it resumes.
    """
    if isinstance(state, (torch.Tensor, *_PLAIN_SCALARS)):
        return
    if isinstance(state, dict):
        for key, value in state.items():
            if not isinstance(key, _PLAIN_SCALARS):
                raise TypeError(
                    f"{owner}.state_dict() has a key of type {type(key).__name__} "
                    f"in {path}; keys must be strings, numbers or None"
                )
            _require_plain_state(value, owner, f"{path}[{key!r}]")
        return
    if isinstance(state, list | tuple):
        for index, value in enumerate(state):
            _require_plain_state(value, owner, f"{path}[{index}]")
        return
    raise TypeError(
        f"{owner}.state_dict() holds a {type(state).__name__} at {path}. An "
        "objective's state must be tensors and plain values (dicts, lists, "
        "tuples, strings, numbers, booleans, None), so that checkpoints load "
        "without unpickling code: convert it, e.g. a dataclass with "
        "dataclasses.asdict, and rebuild it in load_state_dict"
    )


def optimizer_updates(
    data: OceanData,
    objective: Objective,
    emulator: Emulator,
    curriculum: Curriculum,
    epochs: int,
    *,
    seed: int = 0,
    distributed: "DistributedConfig | None" = None,
    max_train_batches: int | None = None,
) -> int:
    """How many optimizer updates training from epoch 1 through ``epochs``
    makes, by the curriculum's batch settings in each epoch.

    An epoch steps after every ``gradient_accumulation_steps`` batches, and
    after its last batch. A schedule that steps per update spans this many.
    """
    per_stage: dict[TrainStage, int] = {}
    total = 0
    for epoch in range(1, epochs + 1):
        stage = curriculum.stage_at(epoch)
        if stage not in per_stage:
            batches = data.train_batches(
                _training_window(objective, emulator, stage),
                batch_size=stage.batch_size,
                seed=seed,
                distributed=distributed,
            )
            if max_train_batches is not None:
                batches = min(batches, max_train_batches)
            per_stage[stage] = math.ceil(batches / stage.gradient_accumulation_steps)
        total += per_stage[stage]
    return total


class Trainer[B: TrainBatch]:
    """Trains an emulator on an objective: the loop, and the state that is part
    of the math.

    That state is the optimizer, the learning-rate schedule, the exponential
    moving average (EMA) of the weights, gradient clipping, and the curriculum,
    which sets the rollout length, batch size and gradient accumulation by
    epoch. Everything else (validation, checkpoints, logging) is a callback,
    run in list order on every rank; see ``samudra.callbacks``.

    ``optimizer`` and ``schedule`` are functions that build them, from the
    parameters to train (the emulator's, then any of the objective's) and from
    the optimizer. Validation and checkpoints use the EMA weights when
    ``eval_with_ema`` is set (see ``eval_weights``).
    The schedule steps after each epoch, or with ``schedule_interval="step"``
    after each optimizer update.
    ``val_batch_size`` defaults to the first stage's batch size, and
    ``max_train_batches`` caps each epoch, for debugging. With ``distributed``,
    training runs under distributed data parallel (DDP) on ``device``;
    ``find_unused_parameters`` lets some parameters get no gradient on a step
    (drop-path, idle experts), at the cost of a pass over the graph.

    ``B`` is the type of the batches the data's loaders yield and the objective
    reads: a ``ModelBatch`` for the library's data and objectives, or a
    loader's own ``TrainBatch``. When the objective's ``loss`` and the loaders'
    ``__iter__`` are annotated, a type checker accepts the trainer only if they
    agree on it. An unannotated method or a bare ``Objective`` reads as
    ``Any`` and isn't checked. Likewise, when the objective's ``loss``
    annotates its emulator with a class of its own (``Objective``'s ``E``), a
    type checker accepts only an emulator of that class. ``Validation`` reads ``ModelBatch``es from its
    own ``OceanData``, and refuses to start a fit whose trainer trains on other
    data.
    """

    model: Emulator

    def __init__[E: Emulator](
        self,
        emulator: E,
        objective: Objective[B, E],
        data: TrainerData[B],
        *,
        curriculum: Curriculum,
        optimizer: OptimizerFactory = torch.optim.Adam,
        schedule: ScheduleFactory | None = None,
        schedule_interval: Literal["epoch", "step"] = "epoch",
        ema: EMA = EMA(),
        eval_with_ema: bool = True,
        grad_clip: float = 1.0,
        callbacks: Sequence[Callback] = (),
        val_batch_size: int | None = None,
        device: torch.device | str = "cpu",
        distributed: "DistributedConfig | None" = None,
        find_unused_parameters: bool = False,
        seed: int = 0,
        max_train_batches: int | None = None,
    ) -> None:
        if grad_clip <= 0:
            raise ValueError(f"grad_clip must be positive, got {grad_clip}")
        if schedule_interval not in ("epoch", "step"):
            raise ValueError(
                f"schedule_interval must be 'epoch' or 'step', got {schedule_interval!r}"
            )
        self.device = torch.device(device)
        self.distributed = distributed
        self.world_size = get_world_size()
        self.seed = seed

        self.data = data
        self.model = emulator.to(self.device)
        # The emulator's type was checked against the objective's above; the
        # trainer itself only needs an Emulator.
        self.objective: Objective[B, Any] = objective
        # Checked once, so a bad declaration fails here rather than mid-run.
        # None means the objective reports no metrics, and so no collective.
        self.metrics: DeclaredMetrics | None = declare(objective)
        # Whether each batch's per-channel loss is averaged over ranks, which
        # is one more collective a batch.
        self.reports_loss_per_channel = reports_loss_per_channel(objective)
        # The declarations decide which collectives a batch runs, so ranks
        # that disagree would hang; they fail here instead.
        require_same_on_every_rank(
            {
                "the objective's reports_loss_per_channel": int(
                    self.reports_loss_per_channel
                ),
                "the number of the objective's metric_names": (
                    0 if self.metrics is None else len(self.metrics.names)
                ),
            },
            self.device,
        )
        self.validates: Validates[Any, Any] | None = (
            objective if isinstance(objective, Validates) else None
        )
        if self.validates is not None and self.metrics is None:
            raise ValueError(
                f"{type(objective).__name__} defines validate but declares no "
                "metric_names; declare the names validate returns"
            )
        self.curriculum = curriculum
        self.callbacks: list[Callback] = list(callbacks)

        # Training calls the objective's loss through this module, so that DDP,
        # which synchronizes gradients only for work inside its own forward,
        # sees the whole rollout. self.model stays the bare emulator. An
        # objective that is a module (with learned loss weights, say) is trained
        # along with the emulator: its parameters follow the emulator's, so the
        # optimizer state of an emulator-only run keeps its positions.
        # (emulator is self.model: moving a module to a device moves it in place.)
        self._trained = ObjectiveLoss(emulator, objective).to(self.device)
        self.optimizer = optimizer(self._trained.parameters())
        self.scheduler = schedule(self.optimizer) if schedule is not None else None
        self._schedule_interval = schedule_interval
        # Whether the schedule steps after each optimizer update, not each epoch.
        self._schedule_per_update = (
            self.scheduler is not None and schedule_interval == "step"
        )
        self.grad_clip = grad_clip
        self.ema = ema
        self.eval_with_ema = eval_with_ema

        self._objective_loss: nn.Module = self._trained
        if distributed is not None:
            self._objective_loss = nn.parallel.DistributedDataParallel(
                nn.SyncBatchNorm.convert_sync_batchnorm(self._objective_loss),
                device_ids=[distributed.gpu],
                find_unused_parameters=find_unused_parameters,
            )
        self._ema: EMATracker = ema.build(self.model)

        self.start_epoch = 1
        # The last epoch to train, which `fit()` uses when given no count. A
        # config's builder sets it to the config's `epochs`.
        self.epochs = 0
        self.num_batches_seen = 0
        self.train_progress = TrainProgress()
        self.max_train_batches = max_train_batches
        # Validation always runs one step, so it keeps one batch size for every
        # curriculum stage; its mean loss stays comparable across stages.
        self.val_batch_size = (
            val_batch_size
            if val_batch_size is not None
            else curriculum.stage_at(1).batch_size
        )

        # The curriculum stage the data loaders were built for, and its loaders;
        # see init_data_loaders.
        self.stage: TrainStage | None = None
        self.loaders: StageLoaders[B] | None = None
        self.train_loader: TrainBatchLoader[B]
        self.val_loader: TrainBatchLoader[B]

    @staticmethod
    def from_config(cfg: TrainConfig) -> "Trainer[ModelBatch]":
        """The trainer a training config describes; see ``build_trainer``.

        It is set up to run as ``samudra train`` does, including resuming or
        fine-tuning from the config's checkpoint. ``trainer.fit()`` trains for
        the config's ``epochs``.
        """
        return build_trainer(cfg)

    @staticmethod
    def from_yaml(
        path: str | os.PathLike, overrides: Sequence[str] = ()
    ) -> "Trainer[ModelBatch]":
        """The trainer a YAML training config describes; see ``from_config``.

        ``path`` is a YAML file or the name of a packaged preset, such as
        ``samudra_om4/train.yaml``. ``overrides`` change fields in the CLI's
        syntax, for example ``["--epochs", "3", "--batch_size", "4"]``.

        Like ``samudra train``, building it writes the run's output directory
        and ``config.yaml``, sets the seeds, starts a W&B run if the config
        enables one, and resumes or fine-tunes from the config's checkpoint.
        ``trainer.fit()`` trains for the config's ``epochs``.
        """
        return build_trainer(TrainConfig.from_yaml_and_cli([str(path), *overrides]))

    def fit(self, epochs: int | None = None) -> None:
        """Train through epoch ``epochs`` (1-based), from ``start_epoch``.

        Without ``epochs``, it trains through the configured last epoch: the
        config's ``epochs`` for a trainer built from a config. A resumed run
        continues from the epoch after its checkpoint's, and a second ``fit``
        from the epoch after the last one trained. The loaders are closed
        afterwards, whether training succeeds or fails.
        """
        if epochs is None:
            epochs = self.epochs
        if epochs < 1:
            raise ValueError(
                f"Got epochs={epochs}: pass fit(epochs=...), since this trainer "
                "has no configured number of epochs"
            )
        self.epochs = epochs
        try:
            self._fit()
        finally:
            self._close_loaders()

    def _close_loaders(self) -> None:
        # The next epoch builds its stage's loaders again.
        if self.loaders is not None:
            self.loaders.close()
        self.loaders = None
        self.stage = None

    def _fit(self) -> None:
        logger.info(f"Starting training")

        for callback in self.callbacks:
            callback.on_fit_start(self)

        start_time = time.perf_counter()
        for epoch in range(self.start_epoch, self.epochs + 1):
            # The stage depends only on the epoch, so a resumed run enters the same
            # stage as an unbroken one.
            if (stage := self.curriculum.stage_at(epoch)) != self.stage:
                self.init_data_loaders(stage)

            assert self.loaders is not None
            self.loaders.set_epoch(epoch)
            for callback in self.callbacks:
                callback.on_epoch_start(self, epoch)

            start_epoch_train_time = time.perf_counter()
            train_stats = self.train_one_epoch(epoch)
            train_seconds = time.perf_counter() - start_epoch_train_time
            logger.info(f"Achieved Train Loss = {train_stats['train/mean/loss']:.3f}")

            logs = {
                **train_stats,
                "epoch": epoch,
                "epoch_train_seconds": train_seconds,
                # Validation callbacks add the seconds they take.
                "epoch_total_seconds": train_seconds,
                **self.train_progress.to_metrics(),
            }
            # The epoch is trained, so its state resumes at the next one, even
            # when read from an epoch-end callback.
            self.start_epoch = epoch + 1
            epoch_end = EpochEnd(epoch, train_stats, logs)
            for callback in self.callbacks:
                callback.on_epoch_end(self, epoch_end)

        total_time = time.perf_counter() - start_time
        total_time_str = str(datetime.timedelta(seconds=int(total_time)))
        logger.info(f"Training time {total_time_str}")
        for callback in self.callbacks:
            callback.on_fit_end(self)

    def probe_optimizer_step(self) -> None:
        """Exercise the real loader and training path through one optimizer update."""
        logger.info("Starting optimizer-step probe")
        try:
            self.init_data_loaders(self.curriculum.stage_at(self.start_epoch))
            assert self.loaders is not None
            self.loaders.set_epoch(self.start_epoch)
            starting_steps = self.train_progress.optimizer_steps
            self.train_one_epoch(
                self.start_epoch,
                max_optimizer_steps=starting_steps + 1,
            )
        finally:
            self._close_loaders()
        if self.train_progress.optimizer_steps <= starting_steps:
            raise RuntimeError("Probe completed without an optimizer update")
        logger.info("Optimizer-step probe completed")

    def train_one_epoch(self, epoch, *, max_optimizer_steps: int | None = None):
        self.model.train(True)
        # The loss summed over this rank's batches, for the epoch's mean.
        epoch_loss = torch.tensor(torch.nan)
        metric_logger = MetricLogger(delimiter="  ")
        metric_logger.add_meter("lr", SmoothedValue(window_size=1, fmt="{value:.6f}"))
        header = f"Training Epoch: [{epoch}]"

        total_batches = len(self.train_loader)
        if self.max_train_batches is not None:
            # Cap the epoch, and let the final-cycle handling below scale the loss
            # and step the optimizer on the capped epoch's last batch.
            total_batches = min(total_batches, self.max_train_batches)
        assert self.stage is not None, "init_data_loaders enters a stage first"
        accumulation = self.stage.gradient_accumulation_steps

        # Ensure gradients are zeroed at the start of the epoch so we don't
        # accidentally accumulate leftovers from checkpoint/loading.
        self.optimizer.zero_grad()

        # The objective's metrics, summed over ranks and batches, with the
        # number of batches that reported each (DeclaredMetrics.stack).
        declared = self.metrics
        epoch_metrics = torch.zeros(
            2, len(declared.names) if declared else 0, device=self.device
        )
        epoch_batches = 0

        # Calculate how many batches will be in the final incomplete accumulation cycle (if any)
        remaining_batches = total_batches % accumulation
        final_cycle_start = (
            total_batches - remaining_batches
            if remaining_batches > 0
            else total_batches
        )

        ddp = (
            self._objective_loss
            if accumulation > 1
            and isinstance(self._objective_loss, nn.parallel.DistributedDataParallel)
            else None
        )
        for batch_index, batch in enumerate(
            metric_logger.log_every(self.train_loader, 1, header)
        ):
            if batch_index == total_batches:
                break

            in_final_cycle = (
                batch_index + 1 > final_cycle_start
            ) and remaining_batches > 0

            # Determine the actual number of microbatches in this accumulation cycle
            if in_final_cycle:
                r = remaining_batches
            else:
                r = accumulation

            if self.num_batches_seen == 0:
                get_model_summary(
                    self.model,
                    # Only a ModelBatch is known to fit emulator.step.
                    batch if isinstance(batch, ModelBatch) else None,
                    debug=logger.isEnabledFor(logging.DEBUG),
                )

            with self.train_progress.batch(
                batch, epoch=epoch, world_size=self.world_size, device=self.device
            ) as batch_progress:
                is_last = batch_index + 1 == total_batches
                should_step = (batch_index + 1) % accumulation == 0 or is_last
                # DDP decides during forward whether to reduce gradients on backward.
                with (
                    _no_sync(ddp)
                    if ddp is not None and not should_step
                    else contextlib.nullcontext()
                ):
                    batch_output: TrainBatchOutput = self._objective_loss(batch)
                    scaled_loss = batch_output.loss / r
                    if ddp is not None and should_step:
                        _backward_and_sync(ddp, scaled_loss)
                    else:
                        scaled_loss.backward()

                self._check_loss_per_channel(batch_output)
                epoch_loss = (
                    batch_output.loss.detach().clone()
                    if epoch_batches == 0
                    else epoch_loss + batch_output.loss.detach()
                )
                epoch_batches += 1

                self.num_batches_seen += 1

                batch_progress.optimizer_stepped = should_step
                if should_step:
                    torch.nn.utils.clip_grad_norm_(
                        self._trained.parameters(),
                        self.grad_clip,
                        error_if_nonfinite=True,
                    )
                    self.optimizer.step()
                    self.optimizer.zero_grad()
                    self._ema(model=self.model)
                    if self._schedule_per_update:
                        self.scheduler.step()  # type: ignore[union-attr]

            lr = (
                self.optimizer.param_groups[-1]["lr"]
                if self.scheduler is None
                else self.scheduler.get_last_lr()[0]
            )

            with torch.no_grad():
                # Reduce losses
                loss_value_reduce = all_reduce_mean(batch_output.loss.detach())
                if self.reports_loss_per_channel:
                    # In place, so callbacks and after_batch read the mean over
                    # ranks.
                    assert batch_output.loss_per_channel is not None
                    all_reduce_mean(batch_output.loss_per_channel.detach())
                metrics = {
                    "train/batch/loss": loss_value_reduce,
                    "train/batch/lr": lr,
                    "train/batch/ema_cur_decay": self._ema.cur_decay.item(),
                    **batch_progress.to_metrics(),
                    **self.train_progress.to_metrics(),
                    **batch_progress.to_throughput_metrics(),
                    "train/batch/data_wait_time": metric_logger.meters[
                        "data_wait_time"
                    ].value,
                }
                # A batch that doesn't know its load time logs none, rather
                # than repeating an earlier batch's.
                if (load_stats := batch.load_stats) is not None:
                    metrics["train/batch/data_load_time"] = load_stats.load_time_seconds

            if (it_time := metric_logger.meters["iter_time"]).count > 0:
                metrics["train/batch/iter_time"] = it_time.value

            # The default objective declares none, so its loop adds no collective.
            if declared is not None:
                batch_metrics = all_reduce_sum(
                    declared.stack(batch_output.metrics, self.device)
                )
                epoch_metrics += batch_metrics
                declared.log(metrics, "train/batch", batch_metrics)
            elif batch_output.metrics:
                raise ValueError(
                    f"{type(self.objective).__name__} reported metrics "
                    f"{sorted(batch_output.metrics)} but declares no metric_names"
                )

            batch_end = BatchEnd(batch, batch_output, batch_progress, metrics)
            for callback in self.callbacks:
                callback.on_batch_end(self, batch_end)
            # Don't keep this batch on the device through the next one's forward pass.
            del batch_end

            metric_logger.update(loss=loss_value_reduce.item())
            metric_logger.update(lr=lr)

            if (
                after_batch := getattr(self.objective, "after_batch", None)
            ) is not None:
                after_batch(self.model, batch, batch_output, batch_progress)

            if (
                max_optimizer_steps is not None
                and self.train_progress.optimizer_steps >= max_optimizer_steps
            ):
                break

        if self.scheduler is not None and not self._schedule_per_update:
            self.scheduler.step()

        logger.info(f"Aggregating train logs")
        mean_loss = all_reduce_mean(epoch_loss / epoch_batches)
        logs: dict[str, Any] = {"train/mean/loss": float(mean_loss.cpu().numpy())}
        if declared is not None:
            declared.log(logs, "train/mean", epoch_metrics)
        return logs

    def _check_loss_per_channel(self, output: TrainBatchOutput) -> None:
        """Raise if ``output`` disagrees with the objective's
        ``reports_loss_per_channel``.
        """
        name = type(self.objective).__name__
        if self.reports_loss_per_channel and output.loss_per_channel is None:
            raise ValueError(
                f"{name} sets reports_loss_per_channel but returned no loss_per_channel"
            )
        if not self.reports_loss_per_channel and output.loss_per_channel is not None:
            raise ValueError(
                f"{name} returned a loss_per_channel but doesn't set "
                "reports_loss_per_channel = True, so nothing would read it"
            )

    def init_data_loaders(self, stage: TrainStage) -> None:
        """Enter a curriculum stage: build the data loaders for the objective's
        window at its rollout length, and its batch size. Training then uses its
        gradient accumulation.
        """
        self.stage = stage
        window = _training_window(self.objective, self.model, stage)
        local_effective = stage.batch_size * stage.gradient_accumulation_steps
        global_effective = local_effective * self.world_size
        logger.info(
            f"Curriculum stage {stage.index}: {stage.length} steps, effective batch "
            f"size {global_effective} (batch_size={stage.batch_size} × "
            f"gradient_accumulation_steps={stage.gradient_accumulation_steps} × "
            f"world_size={self.world_size})"
        )
        if self.loaders is not None:
            self.loaders.close()
        self.loaders = self.data.loaders(
            window,
            stage=stage,
            val_batch_size=self.val_batch_size,
            device=self.device,
            seed=self.seed,
            distributed=self.distributed,
        )
        self.train_loader = self.loaders.train
        self.val_loader = self.loaders.val

    def state_dict(self, *, include_ema_params: bool = True) -> dict[str, Any]:
        """The state a resumed run needs: weights, optimizer, EMA, progress,
        and the last epoch trained, which ``load_state_dict`` resumes after.

        The tensors alias the live model, so serialize them before changing it.
        ``include_ema_params=False`` leaves out the EMA's copy of the weights,
        for a checkpoint whose model weights are already the EMA's.
        """
        state: dict[str, Any] = {
            "epoch": self.start_epoch - 1,
            "model": self.model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "ema": self._ema.get_state(include_ema_params=include_ema_params),
            "num_batches_seen": self.num_batches_seen,
            "train_progress": self.train_progress.state_dict(),
        }
        objective_state_dict = getattr(self.objective, "state_dict", None)
        if objective_state_dict is not None and (
            (objective_state := objective_state_dict()) is not None
        ):
            _require_plain_state(objective_state, type(self.objective).__name__)
            state["loss_fn_state"] = objective_state
        if self.scheduler:
            state["scheduler"] = self.scheduler.state_dict()
            state["scheduler_interval"] = self._schedule_interval
        return state

    def load_state_dict(self, checkpoint: dict[str, Any], *, finetune: bool = False):
        """Restore a saved state.

        A fine-tune takes only the weights, and starts a fresh EMA of them with
        this trainer's settings, rather than the base run's decay and update
        count.
        """

        # Remove module prefix from state dict
        def remove_module_prefix(state_dict, prefix="module."):
            new_state_dict = OrderedDict()
            for k, v in state_dict.items():
                name = k.removeprefix(prefix)
                new_state_dict[name] = v
            return new_state_dict

        # Load model state
        model_state_dict = checkpoint["model"]
        new_state_dict = remove_module_prefix(model_state_dict)
        self.model.load_state_dict(new_state_dict)

        if finetune:
            self._ema = self.ema.build(self.model)
            return
        if checkpoint.get("mid_epoch"):
            raise ValueError(
                "This checkpoint was saved partway through an epoch, as the best "
                "of validation every so many updates: evaluate or fine-tune from "
                "it, or resume from the latest checkpoint"
            )

        # Load EMA state
        model_ema_state_dict = checkpoint["ema"]
        new_ema_state_dict = remove_module_prefix(model_ema_state_dict)
        if "ema_params" in new_ema_state_dict:
            new_ema_state_dict["ema_params"] = remove_module_prefix(
                new_ema_state_dict["ema_params"], prefix="module"
            )
        self._ema = EMATracker.from_state(new_ema_state_dict, self.model)

        self.optimizer.load_state_dict(checkpoint["optimizer"])
        if self.scheduler and "scheduler" in checkpoint:
            # Checkpoints from before schedules could step per update stepped
            # per epoch.
            saved_interval = checkpoint.get("scheduler_interval", "epoch")
            if saved_interval != self._schedule_interval:
                raise ValueError(
                    f"This checkpoint's schedule stepped per {saved_interval}, but "
                    f"this run's steps per {self._schedule_interval}: resume with "
                    f"scheduler.interval: {saved_interval}, or fine-tune instead"
                )
            self.scheduler.load_state_dict(checkpoint["scheduler"])
        objective_state = checkpoint.get("loss_fn_state")
        if (load := getattr(self.objective, "load_state_dict", None)) is not None:
            load(objective_state)
        elif objective_state is not None:
            raise ValueError(
                "This checkpoint saved its objective's state, but this trainer's "
                f"objective ({type(self.objective).__name__}) keeps no state: "
                "resume it with the objective it was trained with"
            )

        self.start_epoch = checkpoint["epoch"] + 1
        self.num_batches_seen = checkpoint.get("num_batches_seen", 0)
        self.train_progress = TrainProgress.from_state_dict(
            checkpoint.get("train_progress")
        )

        logger.info(f"Start Epoch: {self.start_epoch}")
        logger.info(f"Optimizer LR: {self.optimizer.param_groups[-1]['lr']}")

    @contextlib.contextmanager
    def eval_weights(self):
        """The weights validation and inference use: the EMA's, if configured.

        Inside this context the model holds the EMA weights when
        ``eval_with_ema`` is set, and its own weights otherwise.
        """
        if self.eval_with_ema:
            with self.ema_weights():
                yield
        else:
            yield

    @contextlib.contextmanager
    def ema_weights(self):
        """A context in which the model holds the EMA weights."""
        self._ema.store(parameters=self.model.parameters())
        self._ema.copy_to(model=self.model)
        try:
            yield
        finally:
            self._ema.restore(parameters=self.model.parameters())


def _sync_flag_from_main(
    flag: bool, device: torch.device, distributed: "DistributedConfig | None"
) -> bool:
    """Broadcast a boolean decision from rank 0 to every process."""
    if distributed is None:
        return flag

    synced = torch.tensor([int(flag)], device=device)
    torch.distributed.broadcast(synced, src=0)
    return bool(synced.item())


def build_trainer(cfg: TrainConfig) -> Trainer[ModelBatch]:
    """The trainer a config describes, set up to run as ``samudra train`` does.

    Besides building the emulator, objective, data and callbacks, this does what
    a run needs outside the training loop. It writes the output directories and
    ``config.yaml``, sets up the backend and seeds, picks up a preempted run's
    latest checkpoint, starts or resumes the W&B run, and resumes or fine-tunes
    from ``resume_ckpt_path``. ``trainer.fit()`` trains for ``cfg.epochs``.
    """
    cfg.prepare_output_dirs()
    cfg.save_yaml(cfg.experiment.output_dir / "config.yaml")
    device, distributed = init_train_backend(cfg.backend)
    dask.config.set(scheduler="synchronous")
    set_seed(cfg.experiment.rand_seed)

    data = cfg.data.build(cfg.experiment.resolved_data_root, include_inference=False)
    bundle = data.bundle
    layout = data.layout
    input_steps, output_steps = cfg.data.input_steps, cfg.data.output_steps
    num_prog_in = input_steps * len(layout.prognostic_var_names)
    num_boundary_in = input_steps * len(layout.boundary_var_names)
    num_out = output_steps * len(layout.prognostic_var_names)
    logger.info(f"Prognostic variables: {', '.join(layout.prognostic_var_names)}")
    logger.info(f"Boundary variables: {', '.join(layout.boundary_var_names)}")
    logger.info(f"Levels: {layout.num_prognostic_depth_levels}")
    logger.info(
        f"Number of inputs (prognostic + boundary): {num_prog_in + num_boundary_in}"
    )
    logger.info(f"Number of outputs (prognostic): {num_out}")

    emulator = cfg.model.build(data)
    loss_fn = cfg.loss.build(data, cfg.model, device)
    curriculum = cfg.curriculum()
    objective = cfg.objective.build(
        loss_fn,
        data,
        ObjectiveSpec(curriculum=curriculum, seed=cfg.experiment.rand_seed),
    )

    wandb_logger = WandBLogger.init_instance()
    wandb_logger.configure(cfg.experiment.wandb.mode == "online", is_main_process())
    ckpt_paths = CheckpointPaths(cfg.experiment.nets_dir)
    if cfg.finetune and cfg.resume_ckpt_path is None:
        raise ValueError(
            "finetune: true needs resume_ckpt_path, the checkpoint to fine-tune"
        )
    # What a fine-tune starts from; its checkpoints record it.
    finetuned_from = cfg.resume_ckpt_path if cfg.finetune else None
    finetune = cfg.finetune
    # Kept out of cfg, so the config can build again unchanged.
    resume_path = cfg.resume_ckpt_path
    if cfg.preemptible and os.path.isfile(ckpt_paths.latest_checkpoint_path):
        # A requeued run resumes from its own latest checkpoint. For a
        # fine-tune that is a resume, not a second fine-tune from the base.
        resume_path = str(ckpt_paths.latest_checkpoint_path)
        finetune = False
    saved = Checkpoint.read(resume_path, device) if resume_path is not None else None
    if cfg.finetune and not finetune:
        assert saved is not None
        if saved.get("finetuned_from") != finetuned_from:
            # The run directory holds another run's checkpoint: the base's,
            # if the fine-tune kept its name, or an older run's.
            raise ValueError(
                f"{ckpt_paths.latest_checkpoint_path} isn't a checkpoint of this "
                f"fine-tune from {finetuned_from}, so it can't resume from it. "
                "Give the fine-tune its own experiment.name, or move the old "
                "run's directory away."
            )
    wandb_id, wandb_name = wandb_logger.setup_run(
        resume_path, cfg, data_bundle=bundle, finetune=finetune
    )
    if saved is not None and not finetune:
        # A resumed run keeps writing its checkpoint's W&B run, even with W&B off.
        wandb_id, wandb_name = saved.get("wandb_id"), saved.get("wandb_name")
        logger.info(f"Wandb id: {wandb_id}")
        logger.info(f"Wandb name: {wandb_name}")
        if not wandb_logger.enabled and is_main_process():
            warnings.warn(
                "This checkpoint had wandb enabled, but wandb is not enabled now!"
            )
    if wandb_logger.enabled and is_main_process() and cfg.experiment.search is not None:
        wandb_logger.log(
            {
                "search/rung": cfg.experiment.search.rung,
                "search/target_epochs": cfg.experiment.search.target_epochs,
            },
            step=0,
        )

    # Run in list order, on every rank. Validation and the config's callbacks
    # add metrics, which the checkpoint can monitor, and the loggers report
    # what the others added.
    monitor = checkpoint_monitor(
        cfg.validation_score, cfg.rollout_validation, cfg.validation_every
    )
    checkpoint = Checkpoint(
        ckpt_paths,
        monitor=monitor.metric,
        identity=monitor.identity,
        monitor_every=monitor.every,
        mode=monitor.mode,
        save_every=cfg.save_freq,
        extra={
            "wandb_id": wandb_id,
            "wandb_name": wandb_name,
            **({"finetuned_from": finetuned_from} if cfg.finetune else {}),
        },
    )
    # The per-channel loss logs come first, so the loss's own callbacks, the
    # checkpoint and the loggers see them.
    callbacks: list[Callback] = (
        [PerChannelLoss(layout)] if reports_loss_per_channel(objective) else []
    )
    callbacks += cfg.loss.callbacks(loss_fn, data)
    callbacks.append(
        Validation(
            data,
            loss_fn,
            # Image logging is decided on rank 0; every rank must agree.
            log_images=_sync_flag_from_main(wandb_logger.enabled, device, distributed),
            image_every=cfg.validation_image_log_freq,
            max_batches=4 if cfg.debug else None,
            every_epochs=cfg.validation_every.epochs,
            every_updates=cfg.validation_every.updates,
        )
    )
    if (rollout := cfg.rollout_validation) is not None:
        callbacks.append(
            RolloutValidation(
                data,
                every=rollout.frequency,
                model_steps=rollout.model_steps,
                days=rollout.days,
                steps_forward=rollout.steps_forward,
            )
        )
    callbacks += [c.build(data, cfg.experiment.output_dir) for c in cfg.callbacks]
    callbacks.append(checkpoint)
    if cfg.experiment.search is not None:
        callbacks.append(
            SearchStatus(
                cfg.experiment.output_dir,
                cfg.experiment.search,
                checkpoint,
                wandb_id=wandb_id,
                wandb_name=wandb_name,
            )
        )
    callbacks += [
        WandBLogging(wandb_logger),
        cfg.profiler.build(cfg.experiment.output_dir, device),
    ]

    max_train_batches = DEBUG_TRAIN_BATCHES if cfg.debug else None
    schedule: ScheduleFactory | None = None
    if (scheduler := cfg.scheduler) is not None:
        length = scheduler.length(
            cfg.epochs,
            partial(
                optimizer_updates,
                data,
                objective,
                emulator,
                curriculum,
                seed=cfg.experiment.rand_seed,
                distributed=distributed,
                max_train_batches=max_train_batches,
            ),
        )

        def schedule(
            optimizer: torch.optim.Optimizer,
        ) -> torch.optim.lr_scheduler.LRScheduler:
            assert scheduler is not None
            return scheduler.build(optimizer, length)

    trainer = Trainer(
        emulator,
        objective,
        data,
        curriculum=curriculum,
        optimizer=cfg.optimizer.build(cfg.learning_rate),
        schedule=schedule,
        schedule_interval=cfg.scheduler.interval if cfg.scheduler else "epoch",
        ema=EMA(decay=cfg.ema_decay, faster_decay_at_start=cfg.faster_decay_at_start),
        eval_with_ema=cfg.test_using_ema,
        grad_clip=cfg.grad_clip,
        callbacks=callbacks,
        val_batch_size=cfg.batch_size,
        device=device,
        distributed=distributed,
        find_unused_parameters=cfg.ddp.find_unused_parameters,
        seed=cfg.experiment.rand_seed,
        max_train_batches=max_train_batches,
    )
    trainer.epochs = cfg.epochs
    if saved is not None:
        trainer.load_state_dict(saved, finetune=finetune)
        if not finetune:
            checkpoint.restore(saved)
    return trainer


def run_training(cfg: TrainConfig) -> None:
    post_train_sweep = (
        cfg.post_train_eval.build(
            nets_dir=cfg.experiment.nets_dir,
            output_dir=cfg.experiment.output_dir,
            data_root=cfg.experiment.resolved_data_root,
        )
        if cfg.post_train_eval is not None
        else None
    )
    trainer = build_trainer(cfg)
    trainer.fit(cfg.epochs)

    # Keep only the lightweight orchestration state, then drop the whole trainer
    # so future GPU-owning fields do not need to be added to a cleanup list.
    main_process = is_main_process()
    distributed = trainer.distributed is not None
    if not main_process:
        post_train_sweep = None
    del trainer
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    if distributed:
        # Every rank releases its training state before rank 0 claims the GPUs for
        # the post-training sweep.
        torch.distributed.barrier()
        torch.distributed.destroy_process_group()

    if post_train_sweep is not None:
        post_train_sweep.run()


def main():
    # Load config from YAML
    cfg = TrainConfig.from_yaml_and_cli()
    cfg.prepare_output_dirs()  # we do this first so logging can use them

    handle_logging(cfg.debug, cfg.experiment.output_dir)
    handle_warnings()

    try:
        run_training(cfg)
    except Exception as e:
        logger.exception("Training failed with an exception")
        raise e


if __name__ == "__main__":
    main()
