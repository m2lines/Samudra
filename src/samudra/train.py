# SPDX-FileCopyrightText: 2026 Samudra Authors
#
# SPDX-License-Identifier: Apache-2.0

import contextlib
import dataclasses
import datetime
import gc
import logging
import os
import time
import warnings
from collections import OrderedDict
from collections.abc import Callable, Iterable, Sequence
from functools import partial
from typing import TYPE_CHECKING, Any, TypedDict, Unpack, cast

import dask
import torch
import torch.nn as nn

from samudra.aggregator import Aggregator
from samudra.aggregator.loss import (
    get_channel_loss_dict,
    get_depth_loss_dict,
    get_variable_loss_dict,
)
from samudra.backend import init_train_backend
from samudra.callbacks import (
    BatchEnd,
    Callback,
    Checkpoint,
    EpochEnd,
    LossScales,
    RolloutValidation,
    SearchStatus,
    Validation,
    WandBLogging,
)
from samudra.config import RolloutValidationConfig, TrainConfig, build_loss_fn
from samudra.curriculum import Curriculum, TrainStage
from samudra.data import Loaders, OceanData
from samudra.datasets import TrainBatchLoader
from samudra.emulator import (
    Emulator,
    emulator_kind,
    migrate_checkpoint,
    require_saved_by,
)
from samudra.objective import Objective, ObjectiveLoss, Rollout, TrainBatchOutput
from samudra.utils.distributed import (
    all_reduce_mean,
    get_world_size,
    is_main_process,
    set_seed,
)
from samudra.utils.ema import EMA, EMATracker, ema_parameter_name
from samudra.utils.logging import (
    MetricLogger,
    SmoothedValue,
    get_model_summary,
    handle_logging,
    handle_warnings,
)
from samudra.utils.loss import DynamicLoss
from samudra.utils.train import CheckpointPaths
from samudra.utils.train_progress import TrainProgress
from samudra.utils.wandb import WandBLogger

if TYPE_CHECKING:
    from samudra.config import DistributedConfig

logger = logging.getLogger(__name__)

# A debug run trains on this many batches per epoch.
DEBUG_TRAIN_BATCHES = 4


def checkpoint_monitor(
    validation_score: str, rollout_validation: RolloutValidationConfig | None
) -> tuple[str, int, dict[str, Any]]:
    """What a checkpoint monitors for ``validation_score``.

    Returns the log key of the score, how often (in epochs) it is computed, and
    the identity that a resumed run compares to keep its best score.
    """
    identity: dict[str, Any] = {"metric": validation_score}
    match validation_score, rollout_validation:
        case "validation_loss", _:
            return "val/mean/loss", 1, identity
        case "one_step_rmse", _:
            return "val/reduced/normalized_rmse/channel_mean", 1, identity
        case "rollout_rmse", None:
            raise ValueError(
                "rollout_rmse checkpoint selection requires rollout_validation"
            )
        case "rollout_rmse", RolloutValidationConfig(days=days) if days:
            label = f"rollout_val/{max(days)}d"
            # "origin" separates these scores from ones saved when day horizons were
            # measured from the oldest input state and so covered fewer leads.
            identity["horizon"] = {"days": max(days), "origin": "newest_input"}
        case "rollout_rmse", RolloutValidationConfig(model_steps=model_steps):
            label = "rollout_val"
            identity["horizon"] = {"model_steps": model_steps}
        case _:
            raise ValueError(f"Unknown validation_score {validation_score!r}")
    return (
        f"{label}/normalized_rmse/channel_mean",
        rollout_validation.frequency,
        identity,
    )


OptimizerFactory = Callable[[Iterable[nn.Parameter]], torch.optim.Optimizer]
#: Builds the emulator to train from the one a config describes and the data;
#: see ``build_trainer``.
EmulatorFactory = Callable[[Emulator, OceanData], Emulator]
#: Builds the objective to train from the one a config describes (a ``Rollout``
#: of the config's loss); see ``build_trainer``.
ObjectiveFactory = Callable[[Rollout], Objective]

ScheduleFactory = Callable[
    [torch.optim.Optimizer], torch.optim.lr_scheduler.LRScheduler
]


class Replacements(TypedDict, total=False):
    """Functions that replace parts of a config-built trainer with code.

    Each is called with the part the config describes and returns the part to
    use instead; see ``build_trainer``. Leave a part out to keep the config's.
    """

    #: The data, before anything is built from it.
    data: Callable[[OceanData], OceanData]
    #: The emulator, from the configured one and the data.
    emulator: EmulatorFactory
    #: The objective, from the configured ``Rollout``.
    objective: ObjectiveFactory
    #: The callbacks, from the configured list (validation, checkpointing,
    #: logging), in the order they run.
    callbacks: Callable[[list[Callback]], Sequence[Callback]]
    #: The function that builds the optimizer from the parameters.
    optimizer: Callable[[OptimizerFactory], OptimizerFactory]
    #: The function that builds the schedule from the optimizer, if any.
    schedule: Callable[[ScheduleFactory | None], ScheduleFactory | None]
    #: The curriculum of rollout stages.
    curriculum: Callable[[Curriculum], Curriculum]
    #: The exponential moving average of the weights.
    ema: Callable[[EMA], EMA]


class Trainer:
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
    ``val_batch_size`` defaults to the first stage's batch size, and
    ``max_train_batches`` caps each epoch, for debugging. With ``distributed``,
    training runs under distributed data parallel (DDP) on ``device``.
    """

    model: Emulator

    def __init__(
        self,
        emulator: Emulator,
        objective: Objective,
        data: OceanData,
        *,
        curriculum: Curriculum,
        optimizer: OptimizerFactory = torch.optim.Adam,
        schedule: ScheduleFactory | None = None,
        ema: EMA = EMA(),
        eval_with_ema: bool = True,
        grad_clip: float = 1.0,
        callbacks: Sequence[Callback] = (),
        val_batch_size: int | None = None,
        device: torch.device | str = "cpu",
        distributed: "DistributedConfig | None" = None,
        seed: int = 0,
        max_train_batches: int | None = None,
    ) -> None:
        if grad_clip <= 0:
            raise ValueError(f"grad_clip must be positive, got {grad_clip}")
        self.device = torch.device(device)
        self.distributed = distributed
        self.world_size = get_world_size()
        self.seed = seed

        self.data = data
        self.data_layout = data.layout.to(self.device)
        self.model = emulator.to(self.device)
        self.objective = objective
        self.curriculum = curriculum
        self.callbacks: list[Callback] = list(callbacks)

        # Training calls the objective's loss through this module, so that DDP,
        # which synchronizes gradients only for work inside its own forward,
        # sees the whole rollout. self.model stays the bare emulator. An
        # objective that is a module (with learned loss weights, say) is trained
        # along with the emulator: its parameters follow the emulator's, so the
        # optimizer state of an emulator-only run keeps its positions.
        self._trained = ObjectiveLoss(self.model, self.objective).to(self.device)
        self.optimizer = optimizer(self._trained.parameters())
        self.scheduler = schedule(self.optimizer) if schedule is not None else None
        self.grad_clip = grad_clip
        self.ema = ema
        self.eval_with_ema = eval_with_ema

        self._objective_loss: nn.Module = self._trained
        if distributed is not None:
            self._objective_loss = nn.parallel.DistributedDataParallel(
                nn.SyncBatchNorm.convert_sync_batchnorm(self._objective_loss),
                device_ids=[distributed.gpu],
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
        self.loaders: Loaders | None = None
        self.train_loader: TrainBatchLoader
        self.val_loader: TrainBatchLoader

    @staticmethod
    def from_config(cfg: TrainConfig, **replace: Unpack["Replacements"]) -> "Trainer":
        """The trainer a training config describes; see ``build_trainer``.

        It is set up to run as ``samudra train`` does, including resuming or
        fine-tuning from the config's checkpoint. ``trainer.fit()`` trains for
        the config's ``epochs``. Keyword arguments replace parts the config
        describes with parts built in code, such as ``emulator=`` or
        ``objective=``; see ``Replacements`` and ``build_trainer``.
        """
        return build_trainer(cfg, **replace)

    @staticmethod
    def from_yaml(
        path: str | os.PathLike,
        overrides: Sequence[str] = (),
        **replace: Unpack["Replacements"],
    ) -> "Trainer":
        """The trainer a YAML training config describes; see ``from_config``.

        ``path`` is a YAML file or the name of a packaged preset, such as
        ``samudra_om4/train.yaml``. ``overrides`` change fields in the CLI's
        syntax, for example ``["--epochs", "3", "--batch_size", "4"]``.

        Like ``samudra train``, building it writes the run's output directory
        and ``config.yaml``, sets the seeds, starts a W&B run if the config
        enables one, and resumes or fine-tunes from the config's checkpoint.
        ``trainer.fit()`` trains for the config's ``epochs``. Keyword
        arguments replace parts, as in ``from_config``.
        """
        return build_trainer(
            TrainConfig.from_yaml_and_cli([str(path), *overrides]), **replace
        )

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
        train_aggregator = Aggregator.get_train_aggregator(self.data_layout)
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

        # Calculate how many batches will be in the final incomplete accumulation cycle (if any)
        remaining_batches = total_batches % accumulation
        final_cycle_start = (
            total_batches - remaining_batches
            if remaining_batches > 0
            else total_batches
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
                    self.model, batch, debug=logger.isEnabledFor(logging.DEBUG)
                )

            with self.train_progress.batch(
                batch, world_size=self.world_size, device=self.device
            ) as batch_progress:
                batch_output: TrainBatchOutput = self._objective_loss(batch)

                # Scale loss by this accumulation cycle's actual microbatch count.
                scaled_loss = batch_output.loss / r
                scaled_loss.backward()

                train_aggregator.record_batch(batch_output)

                self.num_batches_seen += 1

                is_last = batch_index + 1 == total_batches
                should_step = (batch_index + 1) % accumulation == 0
                optimizer_stepped = should_step or is_last
                batch_progress.optimizer_stepped = optimizer_stepped
                # Step optimizer after accumulating enough batches or at the end
                if optimizer_stepped:
                    torch.nn.utils.clip_grad_norm_(
                        self._trained.parameters(),
                        self.grad_clip,
                        error_if_nonfinite=True,
                    )
                    self.optimizer.step()
                    self.optimizer.zero_grad()
                    self._ema(model=self.model)

            lr = (
                self.optimizer.param_groups[-1]["lr"]
                if self.scheduler is None
                else self.scheduler.get_last_lr()[0]
            )

            with torch.no_grad():
                # Reduce losses
                loss_value_reduce = all_reduce_mean(batch_output.loss.detach())
                loss_per_channel_reduce = all_reduce_mean(
                    batch_output.loss_per_channel.detach()
                )
                metrics = {
                    "train/batch/loss": loss_value_reduce,
                    "train/batch/lr": lr,
                    "train/batch/ema_cur_decay": self._ema.cur_decay.item(),
                    **batch_progress.to_metrics(),
                    **self.train_progress.to_metrics(),
                    **batch_progress.to_throughput_metrics(),
                    **get_channel_loss_dict(
                        label="train",
                        loss_per_channel=loss_per_channel_reduce,
                        data_layout=self.data_layout,
                    ),
                    **get_depth_loss_dict(
                        label="train",
                        loss_per_channel=loss_per_channel_reduce,
                        data_layout=self.data_layout,
                    ),
                    **get_variable_loss_dict(
                        label="train",
                        loss_per_channel=loss_per_channel_reduce,
                        data_layout=self.data_layout,
                    ),
                    "train/batch/data_load_time": metric_logger.meters[
                        "data_load_time"
                    ].value,
                    "train/batch/data_wait_time": metric_logger.meters[
                        "data_wait_time"
                    ].value,
                }

            if (it_time := metric_logger.meters["iter_time"]).count > 0:
                metrics["train/batch/iter_time"] = it_time.value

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
                after_batch(self.model, batch, batch_output)

            if (
                max_optimizer_steps is not None
                and self.train_progress.optimizer_steps >= max_optimizer_steps
            ):
                break

        if self.scheduler is not None:
            self.scheduler.step()

        logger.info(f"Aggregating train logs")
        return train_aggregator.get_logs()

    def init_data_loaders(self, stage: TrainStage) -> None:
        """Enter a curriculum stage: build the data loaders for the objective's
        window at its rollout length, and its batch size. Training then uses its
        gradient accumulation.
        """
        self.stage = stage
        window = self.objective.window(stage)
        window = dataclasses.replace(
            window, inputs=tuple(dict.fromkeys(window.inputs + self.model.inputs))
        )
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
            batch_size=stage.batch_size,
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
            "emulator": emulator_kind(self.model),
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
            state["loss_fn_state"] = objective_state
        if self.scheduler:
            state["scheduler"] = self.scheduler.state_dict()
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
        require_saved_by(checkpoint, self.model)
        model_state_dict = checkpoint["model"]
        new_state_dict = remove_module_prefix(model_state_dict)
        self.model.load_state_dict(new_state_dict)

        if finetune:
            self._ema = self.ema.build(self.model)
            return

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


def build_data(cfg: TrainConfig, *, include_inference: bool = False) -> OceanData:
    """The data a training config describes.

    ``include_inference`` adds the primary source's held-out inference window
    (``inference_time``), for ``Emulator.forecast(..., split="inference")``.
    """
    bundle = cfg.data.build(
        data_root=cfg.experiment.resolved_data_root,
        include_inference=include_inference,
    )
    assert isinstance(cfg.data_stride, list)
    return OceanData(
        bundle,
        cfg.data.loading,
        input_steps=cfg.data.input_steps,
        output_steps=cfg.data.output_steps,
        strides=cfg.data_stride,
        normalize_before_mask=cfg.data.normalize_before_mask,
        masked_fill_value=cfg.data.masked_fill_value,
    )


def build_emulator(
    cfg: TrainConfig, data: OceanData, *, emulator: "EmulatorFactory | None" = None
) -> Emulator:
    """The emulator a config's ``model`` describes for ``data``, with fresh weights.

    ``emulator``, when given, replaces it, as in ``build_trainer``.
    """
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

    configured = cfg.model.build(
        prog_channels=num_prog_in,
        boundary_channels=num_boundary_in,
        out_channels=num_out,
        input_steps=input_steps,
        grid_sizes=[source.grid_size for source in data.train_sources],
        statistics=data.primary_source.statistics(layout.prognostic_var_names),
    )
    model = configured if emulator is None else emulator(configured, data)
    if not isinstance(model, Emulator):
        raise TypeError(
            f"The emulator function {emulator!r} returned "
            f"{type(model).__name__}, not an Emulator"
        )
    return model


def load_emulator(
    cfg: TrainConfig,
    data: OceanData,
    checkpoint: str | os.PathLike,
    *,
    emulator: "EmulatorFactory | None" = None,
    ema: bool = False,
) -> Emulator:
    """The emulator a config describes, with a checkpoint's weights, on the CPU.

    ``emulator`` is the function the checkpoint's run was trained with, if
    any; a checkpoint saved from another kind of emulator is refused.
    ``ema`` takes the trained parameters from the EMA that a training
    checkpoint (``ckpt_N.pt``, ``ckpt.pt``) carries, as ``ema_ckpt.pt`` holds
    them; buffers and parameters the emulator function freezes stay the
    model's. A forecast from the result::

        data = build_data(cfg, include_inference=True)
        model = load_emulator(cfg, data, "RUN/saved_nets/ema_ckpt.pt")
        rollout = model.to("cuda").forecast(data, steps, split="inference")
    """
    model = build_emulator(cfg, data, emulator=emulator)
    saved = migrate_checkpoint(torch.load(checkpoint, map_location="cpu"))
    require_saved_by(saved, model)
    weights = dict(saved["model"])
    if ema:
        averaged = (saved.get("ema") or {}).get("ema_params")
        if not averaged:
            raise ValueError(
                f"{checkpoint} carries no EMA weights; only training checkpoints do"
            )
        # The EMA averages only trained parameters, so frozen ones keep the
        # checkpoint's values, as EMATracker.copy_to leaves them.
        names = {
            ema_parameter_name(key): key
            for key, parameter in model.named_parameters()
            if parameter.requires_grad
        }
        if missing := set(names) - set(averaged):
            raise ValueError(f"{checkpoint}'s EMA lacks {sorted(missing)}")
        for name, key in names.items():
            weights[key] = averaged[name]
    model.load_state_dict(weights)
    return model


def build_trainer(cfg: TrainConfig, **replace: Unpack[Replacements]) -> Trainer:
    """The trainer a config describes, set up to run as ``samudra train`` does.

    Besides building the emulator, objective, data and callbacks, this does what
    a run needs outside the training loop. It writes the output directories and
    ``config.yaml``, sets up the backend and seeds, picks up a preempted run's
    latest checkpoint, starts or resumes the W&B run, and resumes or fine-tunes
    from ``resume_ckpt_path``. ``trainer.fit()`` trains for ``cfg.epochs``.

    Keyword arguments (``Replacements``) replace parts the config describes
    with parts built in code. Each is a function called with the configured
    part, which returns the part to use: the same part, changed, or a new one
    that reuses what it needs of it. The rest still comes from the config.
    ``data`` is replaced first, so everything else is built from its
    replacement.

    ``emulator`` is called with the emulator the config's
    ``model`` describes and the data, and returns the emulator to train: a
    network of your own, say, or a subclass that carries memory, which can
    reuse the built emulator's network and target. Everything else still
    comes from the config. Checkpoints save the returned emulator and record
    its class, so they resume or fine-tune only into the same kind of
    emulator, built by the same function; ``samudra eval`` and the
    ``samudra train`` CLI refuse them. To start from another emulator's
    weights (a stock Samudra checkpoint, say), load them in the function.

    ``objective`` is called with the objective the config describes, a
    ``Rollout`` of its loss, and returns the objective to train (see
    ``samudra.objective.Objective``): a rollout with an extra loss term, say,
    which can reuse the configured one's loss function. Checkpoints save the
    returned objective's state, so a run resumes with the same function.
    """
    if unknown := set(replace) - set(Replacements.__annotations__):
        raise TypeError(
            f"build_trainer can't replace {sorted(unknown)}; it replaces "
            f"{sorted(Replacements.__annotations__)}"
        )
    cfg.prepare_output_dirs()
    cfg.save_yaml(cfg.experiment.output_dir / "config.yaml")
    device, distributed = init_train_backend(cfg.backend)
    dask.config.set(scheduler="synchronous")
    set_seed(cfg.experiment.rand_seed)

    data = build_data(cfg)
    if (replace_data := replace.get("data")) is not None:
        data = replace_data(data)
        if not isinstance(data, OceanData):
            raise TypeError(
                f"The data function {replace_data!r} returned "
                f"{type(data).__name__}, not OceanData"
            )
    layout = data.layout
    model = build_emulator(cfg, data, emulator=replace.get("emulator"))
    loss_fn = build_loss_fn(
        cfg.loss,
        device=device,
        num_channels=len(layout.prognostic_var_names),
        pad_mode=cfg.model.pad,
    )
    configured_objective = Rollout(
        loss_fn,
        detach_every=cfg.model.gradient_detach_interval,
        delayed_loss_estimate=cfg.delayed_loss_estimate,
    )
    objective = replace.get("objective")
    trained_objective = (
        configured_objective if objective is None else objective(configured_objective)
    )

    wandb_logger = WandBLogger.init_instance()
    wandb_logger.configure(cfg.experiment.wandb.mode == "online", is_main_process())
    ckpt_paths = CheckpointPaths(cfg.experiment.nets_dir)
    if cfg.preemptible:
        assert not cfg.finetune, "Finetune is not supported with preemptible"
        if os.path.isfile(ckpt_paths.latest_checkpoint_path):
            cfg.resume_ckpt_path = str(ckpt_paths.latest_checkpoint_path)
    wandb_id, wandb_name = wandb_logger.setup_run(
        cfg.resume_ckpt_path, cfg, data_bundle=data.bundle, finetune=cfg.finetune
    )
    saved = (
        Checkpoint.read(cfg.resume_ckpt_path, device)
        if cfg.resume_ckpt_path is not None
        else None
    )
    if saved is not None and not cfg.finetune:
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

    # Run in list order, on every rank. Validation adds the metrics the
    # checkpoint monitors, and the loggers report what the others added.
    monitor, monitor_every, identity = checkpoint_monitor(
        cfg.validation_score, cfg.rollout_validation
    )
    checkpoint = Checkpoint(
        ckpt_paths,
        monitor=monitor,
        identity=identity,
        monitor_every=monitor_every,
        save_every=cfg.save_freq,
        extra={"wandb_id": wandb_id, "wandb_name": wandb_name},
    )
    callbacks: list[Callback] = []
    if isinstance(loss_fn, DynamicLoss):
        callbacks.append(LossScales(loss_fn))
    callbacks.append(
        Validation(
            data,
            loss_fn,
            # Image logging is decided on rank 0; every rank must agree.
            log_images=_sync_flag_from_main(wandb_logger.enabled, device, distributed),
            image_every=cfg.validation_image_log_freq,
            max_batches=4 if cfg.debug else None,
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

    def part(name: str, configured: Any) -> Any:
        fn = cast(Any, replace).get(name)
        return configured if fn is None else fn(configured)

    trainer = Trainer(
        model,
        trained_objective,
        data,
        curriculum=part("curriculum", cfg.curriculum()),
        optimizer=part("optimizer", cfg.optimizer.build(cfg.learning_rate)),
        schedule=part(
            "schedule",
            partial(cfg.scheduler.build, epochs=cfg.epochs)
            if cfg.scheduler is not None
            else None,
        ),
        ema=part(
            "ema",
            EMA(decay=cfg.ema_decay, faster_decay_at_start=cfg.faster_decay_at_start),
        ),
        eval_with_ema=cfg.test_using_ema,
        grad_clip=cfg.grad_clip,
        callbacks=part("callbacks", callbacks),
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
