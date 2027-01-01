# SPDX-FileCopyrightText: 2026 Samudra Authors
#
# SPDX-License-Identifier: Apache-2.0

import contextlib
import dataclasses
import time
from collections.abc import Iterator
from typing import TYPE_CHECKING, Any

import torch

if TYPE_CHECKING:
    # Only for annotations: samudra.datasets imports TrainBatchProgress.
    from samudra.datasets import TrainBatch


@dataclasses.dataclass(frozen=True)
class BatchCounts:
    """How much data one training batch holds, summed over every rank.

    A batch reports these itself (``TrainBatch.counts``), and they become the
    ``progress/*`` metrics. Being global across distributed workers, they can be
    used as W&B x-axes when comparing runs with different batch sizes, GPU
    counts, gradient accumulation, or grid resolutions.

    A sample window is one dataset item from the train loader. A model example
    is one supervised autoregressive training step within that window, so a
    multi-step rollout contributes multiple model examples per sample window.
    Output grid cells are the grid cells predicted, summed over model examples,
    and target values are those cells times the channels predicted at each.

    ``input_grid`` and ``output_grid`` are the ``(lat, lon)`` sizes of the grid
    the model reads and the grid it predicts, logged as
    ``progress/input_grid_lat`` and so on, for a batch that has one of each. A
    batch over several grids leaves them out.
    """

    sample_windows: int
    model_examples: int
    output_grid_cells: int
    target_values: int
    input_grid: tuple[int, int] | None = None
    output_grid: tuple[int, int] | None = None

    def to_metrics(self) -> dict[str, int]:
        metrics = {
            "progress/batch_sample_windows": self.sample_windows,
            "progress/batch_model_examples": self.model_examples,
            "progress/batch_output_grid_cells": self.output_grid_cells,
            "progress/batch_target_values": self.target_values,
        }
        for name, grid in (("input", self.input_grid), ("output", self.output_grid)):
            if grid is not None:
                metrics[f"progress/{name}_grid_lat"] = grid[0]
                metrics[f"progress/{name}_grid_lon"] = grid[1]
        return metrics


@dataclasses.dataclass
class TrainBatchProgress:
    """One global train-loader batch's counts, its epoch, its timing, and
    whether the optimizer stepped after it.

    The counts come from the batch, and the trainer fills in the rest.
    ``epoch`` counts from 1, as ``Trainer.fit`` and ``Callback.on_epoch_start``
    do. ``TrainProgress`` accumulates the counts across batches and workers.
    CUDA training synchronizes before reading batch wall time so
    ``progress/gpu_seconds`` and throughput metrics include queued GPU work.
    Callbacks and the objective's ``after_batch`` share one instance per
    batch: read it, don't change it.
    """

    counts: BatchCounts
    epoch: int
    optimizer_stepped: bool = False
    batch_seconds: float = 0.0

    def to_metrics(self) -> dict[str, int]:
        return self.counts.to_metrics()

    def to_throughput_metrics(self) -> dict[str, float]:
        """Compute global per-batch throughput metrics when timing is available."""
        if self.batch_seconds <= 0:
            return {}
        return {
            "throughput/model_examples_per_second": (
                self.counts.model_examples / self.batch_seconds
            ),
            "throughput/output_grid_cells_per_second": (
                self.counts.output_grid_cells / self.batch_seconds
            ),
        }


@dataclasses.dataclass
class TrainProgress:
    """Cumulative training progress counters saved in checkpoints."""

    sample_windows_seen: int = 0
    model_examples_seen: int = 0
    output_grid_cells_seen: int = 0
    target_values_seen: int = 0
    optimizer_steps: int = 0
    gpu_seconds: float = 0.0

    @contextlib.contextmanager
    def batch(
        self,
        batch: "TrainBatch",
        *,
        epoch: int,
        world_size: int,
        device: torch.device,
    ) -> Iterator[TrainBatchProgress]:
        batch_progress = TrainBatchProgress(batch.counts(world_size), epoch)
        _synchronize_cuda_if_needed(device)
        batch_start_time = time.perf_counter()

        yield batch_progress

        _synchronize_cuda_if_needed(device)
        batch_progress.batch_seconds = time.perf_counter() - batch_start_time
        self.update(batch_progress, world_size=world_size)

    def update(self, batch: TrainBatchProgress, *, world_size: int) -> None:
        counts = batch.counts
        self.sample_windows_seen += counts.sample_windows
        self.model_examples_seen += counts.model_examples
        self.output_grid_cells_seen += counts.output_grid_cells
        self.target_values_seen += counts.target_values
        if batch.optimizer_stepped:
            self.optimizer_steps += 1
        self.gpu_seconds += batch.batch_seconds * world_size

    def to_metrics(self) -> dict[str, int | float]:
        return {
            "progress/sample_windows_seen": self.sample_windows_seen,
            "progress/model_examples_seen": self.model_examples_seen,
            "progress/output_grid_cells_seen": self.output_grid_cells_seen,
            "progress/target_values_seen": self.target_values_seen,
            "progress/optimizer_steps": self.optimizer_steps,
            "progress/gpu_seconds": self.gpu_seconds,
        }

    def state_dict(self) -> dict[str, int | float]:
        return dataclasses.asdict(self)

    @classmethod
    def from_state_dict(cls, state: dict[str, Any] | None) -> "TrainProgress":
        if state is None:
            return cls()
        fields = {field.name for field in dataclasses.fields(cls)}
        return cls(**{key: value for key, value in state.items() if key in fields})


def _synchronize_cuda_if_needed(device: torch.device) -> None:
    """Synchronize CUDA kernels before reading wall-clock batch timing."""
    if device.type == "cuda":
        torch.cuda.synchronize(device)
