# SPDX-FileCopyrightText: 2026 Samudra Authors
#
# SPDX-License-Identifier: Apache-2.0

import contextlib
import datetime
import gc
import logging
import math
import os
import socket
import tempfile
import time
import warnings
from collections import OrderedDict
from pathlib import Path
from typing import Any

import dask
import torch
import torch.nn as nn

from samudra.aggregator import Aggregator
from samudra.aggregator.loss import (
    get_channel_loss_dict,
    get_channel_loss_scale_dict,
    get_depth_loss_dict,
    get_variable_loss_dict,
)
from samudra.aggregator.validate.rollout import RolloutValidationAggregator
from samudra.backend import init_train_backend
from samudra.config import TrainConfig, build_loss_fn
from samudra.conservation import HeatBudgetClosure
from samudra.constants import (
    MAX_TRAIN_MODEL_STEPS_FORWARD,
    BoundaryVarNames,
    PrognosticVarNames,
)
from samudra.datasets import (
    InferenceDataset,
    ModelBatch,
    TorchTrainDataset,
    TrainBatchLoader,
    TrainingWindows,
)
from samudra.models.base import BaseModel
from samudra.post_train_eval import CheckpointSweep
from samudra.stepper import (
    TrainBatchOutput,
    ValBatchOutput,
    loss_coordinates,
    train_batch,
    validate_batch,
    validate_rollout,
)
from samudra.utils.data import BatchPreprocessor
from samudra.utils.device import using_gpu
from samudra.utils.distributed import (
    all_reduce_mean,
    get_world_size,
    is_main_process,
    set_seed,
)
from samudra.utils.ema import EMATracker
from samudra.utils.logging import (
    MetricLogger,
    SmoothedValue,
    get_model_summary,
    handle_logging,
    handle_warnings,
)
from samudra.utils.loss import BandBiasPenalty, DynamicLoss, LossFnWithContext
from samudra.utils.rollout_validation import (
    RolloutValidationSpec,
    should_log_validation_images,
    should_run_on_epoch_freq,
)
from samudra.utils.samplers import (
    DistributedEquivalenceGroupBatchSampler,
    EquivalenceGroupBatchSampler,
)
from samudra.utils.train import CheckpointPaths
from samudra.utils.train_progress import TrainProgress
from samudra.utils.training_summary import (
    write_search_metrics,
    write_search_worker_status,
    write_training_summary,
)
from samudra.utils.wandb import WandBLogger

logger = logging.getLogger(__name__)


class Trainer:
    """Orchestrates the full model training loop.

    Handles initialization, distributed setup, checkpointing, learning rate
    scheduling, EMA, and Weights & Biases logging.
    """

    model: BaseModel | nn.parallel.DistributedDataParallel

    def __init__(self, cfg: TrainConfig) -> None:
        cfg.prepare_output_dirs()
        cfg.save_yaml(cfg.experiment.output_dir / "config.yaml")
        self.post_train_sweep: CheckpointSweep | None = (
            cfg.post_train_eval.build(
                nets_dir=cfg.experiment.nets_dir,
                output_dir=cfg.experiment.output_dir,
                data_root=cfg.experiment.resolved_data_root,
            )
            if cfg.post_train_eval is not None
            else None
        )
        # Backend
        self.device, self.distributed = init_train_backend(cfg.backend)

        # Distributed mode
        dask.config.set(scheduler="synchronous")

        # Set seeds
        self.rand_seed = cfg.experiment.rand_seed
        set_seed(self.rand_seed)

        self.data_bundle = cfg.data.build(
            data_root=cfg.experiment.resolved_data_root,
            include_inference=False,
        )

        # Getting prognostic and boundary variables
        self.data_layout = self.data_bundle.data_layout
        self.prognostic_var_names: PrognosticVarNames = (
            self.data_layout.prognostic_var_names
        )
        self.boundary_var_names: BoundaryVarNames = self.data_layout.boundary_var_names
        self.levels = self.data_layout.num_prognostic_depth_levels

        str_prognostics = ", ".join([i for i in self.prognostic_var_names])
        str_boundaries = ", ".join([i for i in self.boundary_var_names])

        logger.info(f"Prognostic variables: {str_prognostics}")
        logger.info(f"Boundary variables: {str_boundaries}")
        logger.info(f"Levels: {self.levels}")

        self.N_bound = len(self.boundary_var_names)
        self.N_prog = len(self.prognostic_var_names)

        self.data_loading = cfg.data.loading

        self.input_steps = cfg.data.input_steps
        self.output_steps = cfg.data.output_steps
        self.num_prog_in = self.input_steps * self.N_prog
        self.num_boundary_in = self.input_steps * self.N_bound
        self.num_in = self.num_prog_in + self.num_boundary_in
        self.num_out = self.output_steps * self.N_prog

        self.data_layout = self.data_layout.to(self.device)

        logger.info(f"Number of inputs (prognostic + boundary): {self.num_in}")
        logger.info(f"Number of outputs (prognostic): {self.num_out}")

        assert isinstance(cfg.data_stride, list)
        assert isinstance(cfg.steps, list)
        assert isinstance(cfg.step_transition, list)
        assert len(cfg.step_transition) == len(cfg.steps) - 1
        max_steps = str(cfg.steps[-1])
        self.str_video = "steps_" + max_steps + "_" + "_Lateral_Data_025_no_smooth"

        # Dataloaders
        logger.info(f"Loading data")

        self.primary_source = self.data_bundle.train_sources[0]

        self.loader_version = self.data_bundle.loader_version

        # Aggregation still works on the primary source only.
        self.preprocessor = BatchPreprocessor(
            self.primary_source,
            prognostic_var_names=self.prognostic_var_names,
            boundary_var_names=self.boundary_var_names,
        )

        prognostic_statistics = self.primary_source.statistics(
            self.prognostic_var_names
        )
        self.model = cfg.model.build(
            prog_channels=self.num_prog_in,
            boundary_channels=self.num_boundary_in,
            out_channels=self.num_out,
            input_steps=self.input_steps,
            grid_sizes=[source.grid_size for source in self.data_bundle.train_sources],
            statistics=prognostic_statistics,
        )
        if (closure_cfg := cfg.model.heat_budget_closure) is not None:
            if len(self.data_bundle.train_sources) > 1:
                raise ValueError(
                    "heat_budget_closure supports one training source: it counts heat "
                    "on the primary source's grid"
                )
            self.model.set_heat_budget_closure(
                closure_cfg.build(
                    source=self.primary_source,
                    prognostic_var_names=self.prognostic_var_names,
                    boundary_var_names=self.boundary_var_names,
                    input_steps=self.input_steps,
                    data_root=cfg.experiment.resolved_data_root,
                )
            )
        self.model = self.model.to(self.device)

        self.nets_dir = cfg.experiment.nets_dir
        self.network = self.model.__class__.__name__

        # Loss function
        self.rollout_label = cfg.rollout_label
        self.rollout_lambda = cfg.rollout_lambda
        self.loss_fn: LossFnWithContext = build_loss_fn(
            cfg.loss,
            device=self.device,
            num_channels=self.N_prog,
            pad_mode=cfg.model.pad,
        )

        self.rollout_penalty: BandBiasPenalty | None = None
        self.grad_norm_probe_batches = 0
        if (penalty_cfg := cfg.band_bias_penalty) is not None:
            if len(self.data_bundle.train_sources) > 1:
                raise ValueError(
                    "band_bias_penalty supports one training source: it converts "
                    "errors to physical units with the primary source's std"
                )
            if penalty_cfg.grad_norm_probe_batches and self.distributed is not None:
                raise ValueError(
                    "band_bias_penalty.grad_norm_probe_batches needs a single "
                    "process (backend cuda or cpu, without torchrun)"
                )
            self.rollout_penalty = penalty_cfg.build(
                self.data_layout, prognostic_statistics.std.tolist()
            )
            self.grad_norm_probe_batches = penalty_cfg.grad_norm_probe_batches

        # Optimizer
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=cfg.learning_rate)

        # Scheduler
        self.scheduler = None
        if cfg.scheduler:
            self.scheduler = cfg.scheduler.build(self.optimizer, cfg.epochs)

        # Initialize WandB
        self.wandb_logger = WandBLogger.init_instance()
        self.wandb_logger.configure(
            cfg.experiment.wandb.mode == "online", is_main_process()
        )

        self.ckpt_paths = CheckpointPaths(self.nets_dir)

        # Check for preemption
        if cfg.preemptible:
            assert not cfg.finetune, "Finetune is not supported with preemptible"
            preempted = os.path.isfile(self.ckpt_paths.latest_checkpoint_path)
            if preempted:
                cfg.resume_ckpt_path = str(self.ckpt_paths.latest_checkpoint_path)

        # Set up wandb run
        self.wandb_id, self.wandb_name = self.wandb_logger.setup_run(
            cfg.resume_ckpt_path,
            cfg,
            data_bundle=self.data_bundle,
            finetune=cfg.finetune,
        )

        # Log local and global batch sizes for cross-run comparisons.
        self.world_size = get_world_size()
        local_effective_batch_size = cfg.batch_size * cfg.gradient_accumulation_steps
        global_microbatch_size = cfg.batch_size * self.world_size
        global_effective_batch_size = local_effective_batch_size * self.world_size
        logger.info(
            f"Effective batch size: {global_effective_batch_size} "
            f"(batch_size={cfg.batch_size} × "
            f"gradient_accumulation_steps={cfg.gradient_accumulation_steps} × "
            f"world_size={self.world_size})"
        )
        if self.is_wandb_enabled():
            initial_metrics: dict[str, int] = {
                "config/effective_batch_size": global_effective_batch_size,
                "config/local_batch_size": cfg.batch_size,
                "config/local_effective_batch_size": local_effective_batch_size,
                "config/world_size": self.world_size,
                "config/global_microbatch_size": global_microbatch_size,
                "config/global_effective_batch_size": global_effective_batch_size,
            }
            if cfg.experiment.search is not None:
                initial_metrics["search/rung"] = cfg.experiment.search.rung
                initial_metrics["search/target_epochs"] = (
                    cfg.experiment.search.target_epochs
                )
            self.wandb_logger.log(initial_metrics, step=0)

        self.num_batches_seen = 0
        self.validation_score = cfg.validation_score
        self.rollout_validation = cfg.rollout_validation
        self.best_validation_score = float("inf")
        self.train_progress = TrainProgress()
        loaded_checkpoint = False
        if cfg.resume_ckpt_path is not None:
            if cfg.finetune:
                self.load_checkpoint(cfg.resume_ckpt_path, finetune=True)
                self.start_epoch = 1
            else:
                self.load_checkpoint(cfg.resume_ckpt_path)
                if not self.wandb_logger.enabled and is_main_process():
                    warnings.warn(
                        "This checkpoint had wandb enabled, \
                            but wandb is not enabled now!"
                    )
            loaded_checkpoint = True
        else:
            self.start_epoch = 1

        # Modify DDP setup based on device
        if self.distributed is not None:
            self.model = nn.parallel.DistributedDataParallel(
                nn.SyncBatchNorm.convert_sync_batchnorm(self.model),
                device_ids=[self.distributed.gpu],
            )

        # EMA (must come after DDP setup so parameter names match final self.model).
        # A fine-tune starts a fresh average of the loaded weights with this
        # config's decay, rather than the base run's decay and update count.
        if not loaded_checkpoint or cfg.finetune:
            self._ema = EMATracker(
                self.model,
                decay=cfg.ema_decay,
                faster_decay_at_start=cfg.faster_decay_at_start,
            )

        # Training
        self.epochs = cfg.epochs
        self.test_using_ema = cfg.test_using_ema
        self.steps = cfg.steps
        self.step_transition = cfg.step_transition
        self.save_freq = cfg.save_freq
        self.validation_image_log_freq = cfg.validation_image_log_freq
        self._rollout_validation_pg: torch.distributed.ProcessGroup | None = None
        self.output_dir = cfg.experiment.output_dir
        self.search_run = cfg.experiment.search
        self.debug = cfg.debug
        self.data_stride: list[int] = cfg.data_stride
        self.batch_size: int = cfg.batch_size
        self.gradient_accumulation_steps: int = cfg.gradient_accumulation_steps
        self.max_train_model_steps_forward = (
            MAX_TRAIN_MODEL_STEPS_FORWARD // self.output_steps
        )
        self.normalize_before_mask: bool = cfg.data.normalize_before_mask
        self.masked_fill_value: float = cfg.data.masked_fill_value
        self.delayed_loss_estimate: bool = cfg.delayed_loss_estimate

        self.profiler = cfg.profiler.build(self.output_dir, self.device)
        self.validation_images_enabled = self._sync_flag_from_main(
            self.wandb_logger.enabled
        )

        assert self.data_layout is not None

        # Add type annotations for samplers
        self.train_sampler: (
            EquivalenceGroupBatchSampler | DistributedEquivalenceGroupBatchSampler
        )
        self.val_sampler: (
            EquivalenceGroupBatchSampler | DistributedEquivalenceGroupBatchSampler
        )

        # Add type annotations for loaders
        self.train_loader: TrainBatchLoader
        self.val_loader: TrainBatchLoader

    def run(self) -> None:
        """Run training and deterministically release loader-owned resources."""
        try:
            self._run()
        finally:
            if hasattr(self, "train_loader"):
                self.train_loader.close()
                self.val_loader.close()

    def _run(self) -> None:
        logger.info(f"Starting training")

        self.wandb_logger.watch(self.model, log="all")

        self.profiler.start()

        start_time = time.perf_counter()
        for epoch in range(self.start_epoch, self.epochs + 1):
            # Iterative step training
            if epoch == self.start_epoch or epoch in self.step_transition:
                cur_step = self.get_current_step(epoch)
                self.init_data_loaders(cur_step)

            if hasattr(self.train_sampler, "set_epoch"):
                self.train_sampler.set_epoch(epoch)
            if hasattr(self.val_sampler, "set_epoch"):
                self.val_sampler.set_epoch(epoch)

            start_epoch_train_time = time.perf_counter()
            train_stats = self.train_one_epoch(epoch)
            end_epoch_train_time = time.perf_counter()
            val_stats = self.validate_one_epoch(epoch)
            end_epoch_val_time = time.perf_counter()

            if self.rollout_validation is not None and should_run_on_epoch_freq(
                epoch,
                self.rollout_validation.frequency,
            ):
                rollout_val_stats = self.validate_rollout_one_epoch(epoch)
                end_epoch_rollout_val_time = time.perf_counter()
            else:
                rollout_val_stats = {}
                end_epoch_rollout_val_time = None

            train_loss = train_stats["train/mean/loss"]
            v_loss = val_stats["val/mean/loss"]

            logger.info(f"Achieved Train Loss = {train_loss:.3f}")
            logger.info(f"Achieved Validation Loss = {v_loss:.3f}")
            time_elapsed = time.perf_counter() - start_epoch_train_time
            if is_main_process():
                checkpoint_score = self.validation_checkpoint_score(
                    epoch, val_stats, rollout_val_stats
                )
                self.save_all_checkpoints(epoch, checkpoint_score)
                if self.search_run is not None:
                    write_training_summary(
                        self.output_dir,
                        self._search_summary(
                            epoch,
                            train_loss=float(train_loss),
                            validation_loss=float(v_loss),
                            train_seconds=end_epoch_train_time - start_epoch_train_time,
                            validation_seconds=end_epoch_val_time
                            - end_epoch_train_time,
                            total_seconds=time_elapsed,
                            diagnostics={**train_stats, **val_stats},
                        ),
                    )

            log_stats = {
                **train_stats,
                **val_stats,
                **rollout_val_stats,
                "epoch": epoch,
                "epoch_train_seconds": end_epoch_train_time - start_epoch_train_time,
                "epoch_validation_seconds": end_epoch_val_time - end_epoch_train_time,
                "epoch_total_seconds": time_elapsed,
                **self.train_progress.to_metrics(),
            }

            if end_epoch_rollout_val_time is not None:
                log_stats["epoch_rollout_validation_seconds"] = (
                    end_epoch_rollout_val_time - end_epoch_val_time
                )

            if is_main_process():
                if self.search_run is not None:
                    write_search_metrics(
                        self.output_dir,
                        {
                            **self.search_run.model_dump(),
                            "train_loss": float(train_loss),
                            "validation_loss": float(v_loss),
                            **log_stats,
                        },
                    )
                self.wandb_logger.log(log_stats, step=self.num_batches_seen)

        total_time = time.perf_counter() - start_time
        total_time_str = str(datetime.timedelta(seconds=int(total_time)))
        logger.info(f"Training time {total_time_str}")
        self.wandb_logger.finish()

    def probe_optimizer_step(self) -> None:
        """Exercise the real loader and training path through one optimizer update."""
        logger.info("Starting optimizer-step probe")
        current_step = self.get_current_step(self.start_epoch)
        self.init_data_loaders(current_step)
        if hasattr(self.train_sampler, "set_epoch"):
            self.train_sampler.set_epoch(self.start_epoch)
        starting_steps = self.train_progress.optimizer_steps
        self.train_one_epoch(
            self.start_epoch,
            max_optimizer_steps=starting_steps + 1,
        )
        if self.train_progress.optimizer_steps <= starting_steps:
            raise RuntimeError("Probe completed without an optimizer update")
        logger.info("Optimizer-step probe completed")
        self.finish()

    def _search_summary(
        self,
        epoch: int,
        *,
        train_loss: float,
        validation_loss: float,
        train_seconds: float,
        validation_seconds: float,
        total_seconds: float,
        diagnostics: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Build the small local result consumed by an active search."""
        assert self.search_run is not None
        scalar_diagnostics: dict[str, int | float] = {}
        for name, value in (diagnostics or {}).items():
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
            "epoch": epoch,
            "complete": epoch == self.epochs,
            "train_loss": train_loss,
            "validation_loss": validation_loss,
            "best_validation_score": float(self.best_validation_score),
            "validation_checkpoint_identity": self.validation_checkpoint_identity(),
            "epoch_train_seconds": train_seconds,
            "epoch_validation_seconds": validation_seconds,
            "epoch_total_seconds": total_seconds,
            "optimizer_steps": self.train_progress.optimizer_steps,
            "wandb_id": self.wandb_id,
            "wandb_name": self.wandb_name,
            "hostname": socket.gethostname(),
            "torch_version": torch.__version__,
            "device": str(self.device),
            "cuda_device_name": (
                torch.cuda.get_device_name(self.device) if using_gpu() else None
            ),
            "world_size": self.world_size,
            "completed_at": datetime.datetime.now(datetime.UTC).isoformat(),
            **self.search_run.model_dump(),
        }

    def train_one_epoch(self, epoch, *, max_optimizer_steps: int | None = None):
        self.model.train(True)
        train_aggregator = Aggregator.get_train_aggregator(self.data_layout)
        metric_logger = MetricLogger(delimiter="  ")
        metric_logger.add_meter("lr", SmoothedValue(window_size=1, fmt="{value:.6f}"))
        header = f"Training Epoch: [{epoch}]"

        total_batches = len(self.train_loader)

        # Ensure gradients are zeroed at the start of the epoch so we don't
        # accidentally accumulate leftovers from checkpoint/loading.
        self.optimizer.zero_grad()

        # Calculate how many batches will be in the final incomplete accumulation cycle (if any)
        remaining_batches = total_batches % self.gradient_accumulation_steps
        final_cycle_start = (
            total_batches - remaining_batches
            if remaining_batches > 0
            else total_batches
        )

        for batch_index, batch in enumerate(
            metric_logger.log_every(self.train_loader, 1, header)
        ):
            if self.debug and (batch_index + 1) % 5 == 0:
                break

            in_final_cycle = (
                batch_index + 1 > final_cycle_start
            ) and remaining_batches > 0

            # Determine the actual number of microbatches in this accumulation cycle
            if in_final_cycle:
                r = remaining_batches
            else:
                r = self.gradient_accumulation_steps

            if self.num_batches_seen == 0:
                get_model_summary(self.model, batch, self.debug)

            with self.train_progress.batch(
                batch, world_size=self.world_size, device=self.device
            ) as batch_progress:
                batch_output: TrainBatchOutput = train_batch(
                    self.model,
                    batch,
                    self.loss_fn,
                    self.rollout_label,
                    self.rollout_lambda,
                    rollout_penalty=self.rollout_penalty,
                )
                if self.num_batches_seen < self.grad_norm_probe_batches:
                    probe_metrics = self._probe_grad_norms(batch_output)
                else:
                    probe_metrics = {}

                # Scale loss by this accumulation cycle's actual microbatch count.
                scaled_loss = batch_output.loss / r
                scaled_loss.backward()

                train_aggregator.record_batch(batch_output)

                self.num_batches_seen += 1

                is_last = batch_index + 1 == total_batches
                should_step = (batch_index + 1) % self.gradient_accumulation_steps == 0
                optimizer_stepped = should_step or is_last
                batch_progress.optimizer_stepped = optimizer_stepped
                # Step optimizer after accumulating enough batches or at the end
                if optimizer_stepped:
                    torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(),
                        1.0,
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
                    **probe_metrics,
                    **self._band_penalty_metrics(batch_output),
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

                if loss_scale_per_channel_fn := getattr(
                    self.loss_fn, "loss_scale_per_channel", None
                ):
                    loss_scale_per_channel = loss_scale_per_channel_fn()
                    # Reshape from time-major channels to [input_step, variable] and
                    # average along the history dimension.
                    loss_per_channel = batch_output.loss_per_channel.reshape(
                        -1, loss_scale_per_channel.shape[0]
                    ).mean(dim=0)

                    unscaled_loss_per_channel = (
                        loss_per_channel / loss_scale_per_channel
                    )
                    unscaled_loss = torch.mean(unscaled_loss_per_channel)

                    metrics.update(
                        {
                            **get_channel_loss_scale_dict(
                                label="train",
                                loss_scale_per_channel=loss_scale_per_channel,
                                data_layout=self.data_layout,
                            ),
                            **get_channel_loss_dict(
                                label="train",
                                loss_per_channel=unscaled_loss_per_channel,
                                data_layout=self.data_layout,
                                loss_name="loss_unscaled",
                            ),
                            "train/batch/loss_unscaled": unscaled_loss,
                        }
                    )

            if (it_time := metric_logger.meters["iter_time"]).count > 0:
                metrics["train/batch/iter_time"] = it_time.value

            self.wandb_logger.log(metrics, step=self.num_batches_seen)

            if self.search_run is not None and is_main_process():
                status_metrics = {
                    "batches_seen": self.num_batches_seen,
                    "optimizer_steps": self.train_progress.optimizer_steps,
                    "loss": float(loss_value_reduce),
                    "data_load_seconds": metric_logger.meters["data_load_time"].value,
                    "data_wait_seconds": metric_logger.meters["data_wait_time"].value,
                    "batch_seconds": batch_progress.batch_seconds,
                }
                if self.num_batches_seen == 1:
                    write_search_worker_status(
                        self.output_dir, "first_batch", **status_metrics
                    )
                if (
                    batch_progress.optimizer_stepped
                    and self.train_progress.optimizer_steps == 1
                ):
                    write_search_worker_status(
                        self.output_dir, "optimizer_step", **status_metrics
                    )

            metric_logger.update(loss=loss_value_reduce.item())
            metric_logger.update(lr=lr)

            self._maybe_update_loss(batch_output, batch)

            self.profiler.after_batch(self.num_batches_seen)

            if (
                max_optimizer_steps is not None
                and self.train_progress.optimizer_steps >= max_optimizer_steps
            ):
                break

        if self.scheduler is not None:
            self.scheduler.step()

        logger.info(f"Aggregating train logs")
        return train_aggregator.get_logs()

    def _band_penalty_metrics(self, output: TrainBatchOutput) -> dict[str, Any]:
        """The band penalty and its rollout-mean band errors, averaged over ranks."""
        if self.rollout_penalty is None:
            return {}
        assert output.penalty is not None and output.band_error is not None
        band_error = all_reduce_mean(output.band_error.float())
        return {
            "train/batch/band_bias_penalty": all_reduce_mean(output.penalty),
            **{
                f"train/batch/band_bias/{name}": band_error[i]
                for i, name in enumerate(self.rollout_penalty.band_names)
            },
        }

    def _probe_grad_norms(self, output: TrainBatchOutput) -> dict[str, Any]:
        """Gradient norms of the data loss and of the band penalty, separately.

        For choosing the penalty's weight. Uses autograd.grad, which leaves
        ``.grad`` alone, so the batch's own backward pass is unchanged.
        """
        params = [p for p in self.model.parameters() if p.requires_grad]
        data_loss = torch.mean(output.loss_per_channel)
        penalty = output.loss - data_loss

        def norm(loss: torch.Tensor) -> float:
            grads = torch.autograd.grad(
                loss, params, retain_graph=True, allow_unused=True
            )
            squares = [(g.double() ** 2).sum() for g in grads if g is not None]
            return float(torch.stack(squares).sum().sqrt()) if squares else 0.0

        data_norm, penalty_norm = norm(data_loss), norm(penalty)
        ratio = penalty_norm / data_norm if data_norm > 0 else float("inf")
        logger.info(
            "Gradient-norm probe, batch %d: data %.4g, band penalty %.4g "
            "(ratio %.4g); data loss %.4g, penalty %.4g, band errors %s",
            self.num_batches_seen,
            data_norm,
            penalty_norm,
            ratio,
            float(data_loss.detach()),
            float(penalty.detach()),
            [f"{float(e):.3g}" for e in output.band_error]
            if output.band_error is not None
            else None,
        )
        return {
            "train/probe/grad_norm_data": data_norm,
            "train/probe/grad_norm_band_penalty": penalty_norm,
            "train/probe/grad_norm_ratio": ratio,
        }

    def _maybe_update_loss(self, output: TrainBatchOutput, batch: ModelBatch):
        if (update := getattr(self.loss_fn, "update", None)) is None:
            return

        if self.delayed_loss_estimate:
            # Use the already-computed per-channel loss from the training
            # rollout to update DynamicLoss scales, avoiding a second forward
            # pass.  This introduces a delayed estimate but is more efficient.
            loss_per_channel = output.loss_per_channel
            # Undo the dynamic scaling to recover the raw per-channel loss.
            if get_scales := getattr(self.loss_fn, "loss_scale_per_channel", None):
                per_channel_scale = get_scales()
                raw_loss = (
                    loss_per_channel.detach().reshape(-1, per_channel_scale.shape[0])
                    / per_channel_scale
                ).reshape(-1)
            else:
                raise RuntimeError(
                    "no `loss_scale_per_channel` — cannot recover unscaled per-channel loss."
                )
            update(raw_loss)
        else:
            # Run a fresh single-step forward pass so DynamicLoss sees an
            # up-to-date, unscaled loss signal
            with torch.no_grad():
                single_step_batch = ModelBatch(batch.ctx)
                prog_input, boundary_input, label = batch[0]
                single_step_batch.append(prog_input, boundary_input, label)
                pred = self.model(single_step_batch)
                # Compute the raw (unscaled) per-channel loss via the inner
                # loss function, bypassing DynamicLoss scaling.
                if not isinstance(self.loss_fn, DynamicLoss):
                    raise TypeError(f"Expected loss_fn to be DynamicLoss")
                raw_loss = self.loss_fn.loss_fn(
                    *loss_coordinates(self.model, prog_input, pred[0], label),
                    ctx=batch.ctx,
                )
            update(raw_loss)

    def validate_one_epoch(self, epoch):
        self.model.eval()
        log_validation_images = (
            should_log_validation_images(epoch, self.validation_image_log_freq)
            and self.validation_images_enabled
        )

        val_aggregator = Aggregator.get_validation_aggregator(
            self.primary_source.metadata,
            self.input_steps,
            self.output_steps,
            self.primary_source.spherical_area_weights.to(self.device),
            self.num_out,
            self.data_layout,
            self.preprocessor,
            include_image_aggregators=log_validation_images,
        )
        metric_logger = MetricLogger(delimiter="  ")
        header = f"One-Step Validation Epoch: [{epoch}]"

        with torch.no_grad(), self._test_context():
            for batch_index, batch in enumerate(
                metric_logger.log_every(self.val_loader, 1, header)
            ):
                if self.debug and (batch_index + 1) % 5 == 0:
                    break

                validation_output: ValBatchOutput = validate_batch(
                    self.model, batch, self.loss_fn
                )
                val_aggregator.record_validation_batch(validation_output)
                metric_logger.update(loss=validation_output.loss)

        logger.info(f"Aggregating validation logs")
        return val_aggregator.get_logs(label="val")

    def _get_rollout_validation_process_group(self):
        # The rollout on rank 0 can take much longer than the default NCCL
        # collective timeout, which would abort training while the other ranks
        # wait. Waiting in a CPU (gloo) barrier with an explicit long timeout
        # keeps the NCCL watchdog out of the picture.
        if self._rollout_validation_pg is None:
            self._rollout_validation_pg = torch.distributed.new_group(
                backend="gloo", timeout=datetime.timedelta(hours=12)
            )
        return self._rollout_validation_pg

    @contextlib.contextmanager
    def _rank0_rollout_validation_context(self):
        if self.distributed is None:
            yield is_main_process()
            return
        group = self._get_rollout_validation_process_group()
        if is_main_process():
            try:
                yield True
            finally:
                torch.distributed.barrier(group=group)
        else:
            torch.distributed.barrier(group=group)
            yield False

    def validate_rollout_one_epoch(self, epoch):
        assert self.rollout_validation is not None
        if len(self.data_bundle.train_sources) > 1:
            logger.info(
                "Skipping rollout validation because it currently supports only "
                "single-source training."
            )
            return {}

        with self._rank0_rollout_validation_context() as should_validate:
            if not should_validate:
                return {}

            self.model.eval()
            rollout_src = self.data_bundle.val_sources[0]
            rollout_dataset = InferenceDataset(
                source=rollout_src,
                prognostic_var_names=self.prognostic_var_names,
                boundary_var_names=self.boundary_var_names,
                input_steps=self.input_steps,
                output_steps=self.output_steps,
                normalize_before_mask=self.normalize_before_mask,
                masked_fill_value=self.masked_fill_value,
                long_rollout=True,
            )

            available_steps = len(rollout_dataset)
            if available_steps == 0:
                logger.warning(
                    "Skipping rollout validation because val_time does not contain "
                    "enough timesteps for one autoregressive rollout step."
                )
                return {}

            if self.rollout_validation.days:
                target_times = rollout_dataset.get_target_time(
                    0, available_steps
                ).values
                specs = [
                    RolloutValidationSpec.from_day_horizon(
                        days=days,
                        start_time=rollout_src.time.values[0],
                        target_times=target_times,
                        output_steps=self.output_steps,
                    )
                    for days in self.rollout_validation.days
                ]
            else:
                if self.rollout_validation.model_steps > available_steps:
                    logger.warning(
                        f"Requested rollout_validation.model_steps="
                        f"{self.rollout_validation.model_steps}, "
                        f"but val_time only supports {available_steps} model steps. "
                        f"Using {available_steps} steps."
                    )
                specs = [
                    RolloutValidationSpec.from_model_steps(
                        requested_steps=self.rollout_validation.model_steps,
                        available_steps=available_steps,
                        output_steps=self.output_steps,
                    )
                ]
                if specs[0].model_steps == 0:
                    logger.warning(
                        "Skipping rollout validation because val_time does not contain "
                        "enough timesteps for one autoregressive rollout step."
                    )
                    return {}
            model = (
                self.model.module
                if isinstance(self.model, torch.nn.parallel.DistributedDataParallel)
                else self.model
            )
            logs: dict[str, Any] = {}
            with torch.no_grad(), self._test_context():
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
                        f"for {spec.label}."
                    )
                    rollout_aggregator = RolloutValidationAggregator(
                        output_steps=self.output_steps,
                        area_weights=self.primary_source.spherical_area_weights.to(
                            self.device
                        ),
                        preprocessor=self.preprocessor,
                        data_layout=self.data_layout,
                        prognostic_var_names=self.prognostic_var_names,
                        distributed_reduce=False,
                    )
                    aggregators_by_step[spec.model_steps] = rollout_aggregator
                    labels_by_step[spec.model_steps] = (
                        f"rollout_val/{spec.label}"
                        if self.rollout_validation.days
                        else "rollout_val"
                    )

                max_model_steps = max(aggregators_by_step)
                validate_rollout(
                    model=model,
                    dataset=rollout_dataset,
                    aggregators_by_step=aggregators_by_step,
                    epoch=epoch,
                    num_model_steps=max_model_steps,
                    # Keep validation target materialization small. A 360-day
                    # rollout with two input steps is 35 model steps; loading that full
                    # target block at once can stall on large Zarr data.
                    num_model_steps_forward=self.rollout_validation.steps_forward,
                )

                for horizon_steps, rollout_aggregator in aggregators_by_step.items():
                    label = labels_by_step[horizon_steps]
                    logs.update(rollout_aggregator.get_logs(label=label))

            logger.info("Aggregating rollout validation logs")
            return logs

    def get_current_step(self, epoch):
        """Determine the current step based on the epoch and transition points.

        Args:
            epoch (int): Current epoch number

        Returns:
            tuple: (current_step, current_step_idx)
        """
        if epoch == self.start_epoch:
            # Find initial step based on start epoch
            cur_step = None
            cur_step_idx = None
            for i, epoch_to_transition in enumerate(self.step_transition):
                if epoch <= epoch_to_transition:
                    cur_step = self.steps[i]
                    cur_step_idx = i
                    break
            if cur_step is None:
                cur_step = self.steps[-1]
                cur_step_idx = len(self.steps) - 1
            logger.info(f"Starting training at step {cur_step}")
        else:
            # Transition to next step
            cur_step_idx = next(
                i for i, e in enumerate(self.step_transition) if e == epoch
            )
            cur_step_idx += 1
            cur_step = self.steps[cur_step_idx]
            logger.info(f"Transitioning to step {cur_step}")

        return cur_step

    def init_data_loaders(self, cur_step: int) -> None:
        """Initialize training and validation data loaders.

        Args:
            cur_step: Current training step size
        """
        if hasattr(self, "train_loader"):
            self.train_loader.close()
            self.val_loader.close()

        train_windows = [
            TrainingWindows(
                input_source=source,
                label_source=None,
                prognostic_var_names=self.prognostic_var_names,
                boundary_var_names=self.boundary_var_names,
                input_steps=self.input_steps,
                steps=cur_step,
                output_steps=self.output_steps,
                normalize_before_mask=self.normalize_before_mask,
                masked_fill_value=self.masked_fill_value,
                stride=stride,
                windows_id=f"train-{shard_index}",
            )
            for shard_index, (stride, source) in enumerate(
                (stride, source)
                for stride in self.data_stride
                for source in self.data_bundle.train_sources
            )
        ]

        # Validation is always evaluated on the primary source. This keeps the
        # validation loss and physical-space metrics comparable across epochs,
        # regardless of the set of resolutions used for training.
        val_windows = [
            TrainingWindows(
                input_source=self.data_bundle.val_sources[0],
                label_source=None,
                prognostic_var_names=self.prognostic_var_names,
                boundary_var_names=self.boundary_var_names,
                input_steps=self.input_steps,
                steps=1,  # current_step set to 1 for validation
                output_steps=self.output_steps,
                normalize_before_mask=self.normalize_before_mask,
                masked_fill_value=self.masked_fill_value,
                stride=stride,
                windows_id=f"val-{shard_index}",
            )
            for shard_index, stride in enumerate(self.data_stride)
        ]

        if self.loader_version != TorchTrainDataset.FLAG:
            raise NotImplementedError(
                f"Loader version {self.loader_version} not supported."
            )

        # Create batch samplers - branch on distributed vs non-distributed.
        # Dataset compatibility keys keep every batch tied to one preparation
        # policy, which both Torch collation and the native loader require.
        if self.distributed is not None:
            # Distributed training
            assert self.distributed.world_size is not None
            assert self.distributed.rank is not None
            train_batch_sampler = DistributedEquivalenceGroupBatchSampler(
                datasets=train_windows,
                batch_size=self.batch_size,
                num_replicas=self.distributed.world_size,
                rank=self.distributed.rank,
                shuffle=True,
                drop_last=True,
                seed=self.rand_seed,
            )

            val_batch_sampler = DistributedEquivalenceGroupBatchSampler(
                datasets=val_windows,
                batch_size=self.batch_size,
                num_replicas=self.distributed.world_size,
                rank=self.distributed.rank,
                shuffle=False,
                drop_last=False,
                seed=self.rand_seed,
            )
        else:
            # Non-distributed training
            train_batch_sampler = EquivalenceGroupBatchSampler.from_datasets(  # type: ignore
                datasets=train_windows,
                batch_size=self.batch_size,
                shuffle=True,
                drop_last=True,
                seed=self.rand_seed,
            )

            val_batch_sampler = EquivalenceGroupBatchSampler.from_datasets(  # type: ignore
                datasets=val_windows,
                batch_size=self.batch_size,
                shuffle=True,
                drop_last=False,
                seed=self.rand_seed,
            )

        # Store samplers for set_epoch calls
        self.train_sampler = train_batch_sampler
        self.val_sampler = val_batch_sampler

        worker_seed = self.rand_seed
        if self.distributed is not None:
            assert self.distributed.rank is not None
            worker_seed += 2 * self.distributed.rank

        self.train_loader = self.data_loading.build_batch_loader(
            train_windows,
            train_batch_sampler,
            self.device,
            seed=worker_seed,
        )
        self.val_loader = self.data_loading.build_batch_loader(
            val_windows,
            val_batch_sampler,
            self.device,
            seed=worker_seed + 1,
        )

    def validation_checkpoint_score(
        self, epoch: int, val_stats: dict[str, Any], rollout_val_stats: dict[str, Any]
    ) -> float | None:
        if self.validation_score == "validation_loss":
            return float(val_stats["val/mean/loss"])
        if self.validation_score == "one_step_rmse":
            return float(val_stats["val/reduced/normalized_rmse/channel_mean"])
        assert self.rollout_validation is not None
        if not should_run_on_epoch_freq(epoch, self.rollout_validation.frequency):
            if self.search_run is not None and epoch == self.search_run.target_epochs:
                raise ValueError("Rollout validation must run at every rung endpoint")
            return None
        label = "rollout_val"
        if self.rollout_validation.days:
            label += f"/{max(self.rollout_validation.days)}d"
        # Fail loudly if a scheduled rollout did not produce the selected score.
        return float(rollout_val_stats[f"{label}/normalized_rmse/channel_mean"])

    def validation_checkpoint_identity(self) -> dict[str, Any]:
        identity: dict[str, Any] = {"metric": self.validation_score}
        if self.validation_score == "rollout_rmse":
            assert self.rollout_validation is not None
            identity["horizon"] = (
                {"days": max(self.rollout_validation.days)}
                if self.rollout_validation.days
                else {"model_steps": self.rollout_validation.model_steps}
            )
        return identity

    def save_all_checkpoints(self, epoch: int, v_loss: float | None):
        with self._test_context():
            is_best_validation_score = False
            if (
                v_loss is not None
                and math.isfinite(v_loss)
                and v_loss <= self.best_validation_score
            ):
                logger.info(
                    f"Epoch validation checkpoint score ({v_loss:.3f}) is lower than "
                    f"previous best score ({self.best_validation_score:.3f})."
                )
                logger.info(
                    "Saving best validation checkpoint to "
                    f"{self.ckpt_paths.best_validation_checkpoint_path}"
                )
                self.best_validation_score = v_loss
                is_best_validation_score = True
            if is_best_validation_score:
                self.save_checkpoint(
                    epoch, self.ckpt_paths.best_validation_checkpoint_path
                )

        logger.info(
            f"Saving latest checkpoint to {self.ckpt_paths.latest_checkpoint_path}"
        )
        self.save_checkpoint(epoch, self.ckpt_paths.latest_checkpoint_path)
        if epoch > 0 and epoch % self.save_freq == 0:
            path = self.ckpt_paths.latest_checkpoint_path_with_epoch(epoch)
            logger.info(f"Saving per-epoch checkpoint to {path}")
            self.save_checkpoint(epoch, path)

        logger.info(
            f"Saving latest EMA checkpoint to {self.ckpt_paths.ema_checkpoint_path}"
        )
        self.save_checkpoint(
            epoch,
            self.ckpt_paths.ema_checkpoint_path,
            for_inference=True,
        )

    def save_checkpoint(
        self,
        epoch: int,
        checkpoint_path: Path,
        for_inference: bool = False,
    ):
        # Serialize before restoring raw weights: state_dict tensors alias the
        # live model, and copying them would require another full model allocation.
        context = self._ema_context() if for_inference else contextlib.nullcontext()
        with context:
            # Create temporary file in the same directory as the target
            temp_dir = os.path.dirname(checkpoint_path)
            with tempfile.NamedTemporaryFile(dir=temp_dir, delete=False) as tmp:
                temporary_location = tmp.name
                checkpoint = {
                    "model": self.model.state_dict(),
                    "optimizer": self.optimizer.state_dict(),
                    "epoch": epoch,
                    "best_validation_score": self.best_validation_score,
                    "validation_checkpoint_identity": self.validation_checkpoint_identity(),
                    "ema": self._ema.get_state(include_ema_params=not for_inference),
                    "num_batches_seen": self.num_batches_seen,
                    "train_progress": self.train_progress.state_dict(),
                    "wandb_id": self.wandb_id,
                    "wandb_name": self.wandb_name,
                }
                loss_state: dict[str, Any] | None = None
                if state_dict_fn := getattr(self.loss_fn, "state_dict", None):
                    loss_state = state_dict_fn()

                if loss_state is not None:
                    checkpoint["loss_fn_state"] = loss_state
                if self.scheduler:
                    checkpoint["scheduler"] = self.scheduler.state_dict()

                torch.save(checkpoint, temporary_location)
                os.replace(temporary_location, checkpoint_path)

    def load_checkpoint(self, checkpoint_path, finetune=False):
        logger.info(f"Loading checkpoint from {checkpoint_path}")
        checkpoint = torch.load(checkpoint_path, map_location=torch.device(self.device))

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
        closure = getattr(self.model, "closure", None)
        fresh_closure_params: dict[str, torch.Tensor] = {}
        if finetune and isinstance(closure, HeatBudgetClosure):
            # A fine-tune may add a heat budget closure to a model trained
            # without one; its learned spread then starts from its initial value.
            for name, value in closure.state_dict(prefix="closure.").items():
                if name not in new_state_dict:
                    logger.info(f"{name} is not in the checkpoint; starting it fresh")
                    new_state_dict[name] = value
                    fresh_closure_params[name] = value
        self.model.load_state_dict(new_state_dict)

        # Load EMA state
        model_ema_state_dict = checkpoint["ema"]
        new_ema_state_dict = remove_module_prefix(model_ema_state_dict)
        if "ema_params" in new_ema_state_dict:
            new_ema_state_dict["ema_params"] = remove_module_prefix(
                new_ema_state_dict["ema_params"], prefix="module"
            )
        if fresh_closure_params and "ema_params" in new_ema_state_dict:
            # EMATracker.from_state requires every parameter. (A fine-tune then
            # starts a fresh average anyway, after DDP setup.)
            for name, value in fresh_closure_params.items():
                new_ema_state_dict["ema_params"][name.replace(".", "")] = (
                    value.clone().detach()
                )
        self._ema = EMATracker.from_state(new_ema_state_dict, self.model)

        if not finetune:
            self.optimizer.load_state_dict(checkpoint["optimizer"])
            if self.scheduler and "scheduler" in checkpoint:
                self.scheduler.load_state_dict(checkpoint["scheduler"])

            if load_state_dict_fn := getattr(self.loss_fn, "load_state_dict", None):
                assert "loss_fn_state" in checkpoint, (
                    f"Expected to load loss state for {self.loss_fn} but "
                    "no state found in checkpoint"
                )
                load_state_dict_fn(checkpoint["loss_fn_state"])

            self.start_epoch = checkpoint["epoch"] + 1
            self.wandb_id = checkpoint.get("wandb_id")
            self.wandb_name = checkpoint.get("wandb_name")
            self.num_batches_seen = checkpoint.get("num_batches_seen", 0)
            self.train_progress = TrainProgress.from_state_dict(
                checkpoint.get("train_progress")
            )

            logger.info(f"Start Epoch: {self.start_epoch}")
            logger.info(f"Wandb id: {self.wandb_id}")
            logger.info(f"Wandb name: {self.wandb_name}")
            logger.info(f"Optimizer LR: {self.optimizer.param_groups[-1]['lr']}")

            saved_identity = checkpoint.get(
                "validation_checkpoint_identity", {"metric": "validation_loss"}
            )
            self.best_validation_score = (
                checkpoint["best_validation_score"]
                if saved_identity == self.validation_checkpoint_identity()
                else float("inf")
            )

    def is_wandb_enabled(self):
        return self.wandb_logger.enabled and is_main_process()

    def _sync_flag_from_main(self, flag: bool) -> bool:
        """Broadcast a boolean decision from rank 0 to every process."""
        if self.distributed is None:
            return flag

        synced = torch.tensor([int(flag)], device=self.device)
        torch.distributed.broadcast(synced, src=0)
        return bool(synced.item())

    @contextlib.contextmanager
    def _test_context(self):
        """
        The context for running validation/inference.
        In this context, the stepper uses the EMA model if
        `self.test_using_ema` is True.
        """
        if self.test_using_ema:
            with self._ema_context():
                yield
        else:
            yield

    @contextlib.contextmanager
    def _ema_context(self):
        """
        A context where the stepper uses the EMA model.
        """
        self._ema.store(parameters=self.model.parameters())
        self._ema.copy_to(model=self.model)
        try:
            yield
        finally:
            self._ema.restore(parameters=self.model.parameters())

    def finish(self):
        self.wandb_logger.finish()


def run_training(cfg: TrainConfig) -> None:
    trainer = Trainer(cfg)
    trainer.run()

    # Keep only the lightweight orchestration state, then drop the whole trainer
    # so future GPU-owning fields do not need to be added to a cleanup list.
    main_process = is_main_process()
    distributed = trainer.distributed is not None
    post_train_sweep = trainer.post_train_sweep if main_process else None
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
