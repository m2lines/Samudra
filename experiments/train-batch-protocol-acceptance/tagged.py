# SPDX-FileCopyrightText: 2026 Samudra Authors
#
# SPDX-License-Identifier: Apache-2.0

"""A user-defined batch type, and the loader, data and objective that use it.

#1157 lets a data loader yield a batch type of its own, paired with an
objective that reads it. This module is such a user's code, on the same data
and compute as the default path, so the acceptance test can compare the two:

- ``TaggedBatch`` wraps a ``ModelBatch`` with one extra field, its position in
  the epoch. It reports its own ``counts``, which leave out the grid sizes (as
  a batch over several grids would), and ``load_stats`` only on even
  positions, so odd batches must log no ``train/batch/data_load_time``.
- ``TaggedLoader`` wraps a stock train or validation loader and yields them.
- ``TaggedData`` wraps ``OceanData`` as a ``TrainerData[TaggedBatch]``.
- ``TaggedRollout`` runs the built-in rollout objective's loss on the wrapped
  batch: the same computation as the default path.
- ``TaggedValidation`` is the one-step validation loss for a ``TaggedData``
  run, a callback of the user's own, since the stock ``Validation`` refuses a
  trainer that trains on other data than its own.
"""

import dataclasses
from collections.abc import Iterator
from typing import Any

import torch

from samudra.callbacks import Callback, EpochEnd
from samudra.constants import DataLayout
from samudra.curriculum import TrainStage
from samudra.data import OceanData, StageLoaders
from samudra.datasets import ModelBatch, TrainBatchLoader
from samudra.emulator import Emulator
from samudra.objective import Rollout, TrainBatchOutput, Window
from samudra.stepper import validate_batch
from samudra.utils.data import LoadStats
from samudra.utils.distributed import all_reduce_mean
from samudra.utils.loss import LossFnWithContext
from samudra.utils.train_progress import BatchCounts


@dataclasses.dataclass(frozen=True)
class TaggedBatch:
    inner: ModelBatch
    position: int

    @property
    def load_stats(self) -> LoadStats | None:
        return self.inner.load_stats if self.position % 2 == 0 else None

    def counts(self, world_size: int) -> BatchCounts:
        """Computed here from the label's shape, not by ``ModelBatch.counts``."""
        local_batch_size, channels, lat, lon = self.inner.get_label(0).shape
        sample_windows = local_batch_size * world_size
        model_examples = sample_windows * len(self.inner)
        return BatchCounts(
            sample_windows=sample_windows,
            model_examples=model_examples,
            output_grid_cells=model_examples * lat * lon,
            target_values=model_examples * lat * lon * channels,
        )


class TaggedLoader:
    """A stock loader's batches, each wrapped in a ``TaggedBatch``."""

    def __init__(self, inner: TrainBatchLoader[ModelBatch]) -> None:
        self.inner = inner

    def __iter__(self) -> Iterator[TaggedBatch]:
        for position, batch in enumerate(self.inner):
            yield TaggedBatch(batch, position)

    def __len__(self) -> int:
        return len(self.inner)

    def set_epoch(self, epoch: int) -> None:
        self.inner.set_epoch(epoch)

    def close(self) -> None:
        self.inner.close()


@dataclasses.dataclass(frozen=True)
class TaggedStageLoaders:
    inner: StageLoaders[ModelBatch]

    @property
    def train(self) -> TrainBatchLoader[TaggedBatch]:
        return TaggedLoader(self.inner.train)

    @property
    def val(self) -> TrainBatchLoader[TaggedBatch]:
        return TaggedLoader(self.inner.val)

    def set_epoch(self, epoch: int) -> None:
        self.inner.set_epoch(epoch)

    def close(self) -> None:
        self.inner.close()


@dataclasses.dataclass(frozen=True)
class TaggedData:
    """``OceanData`` as a ``TrainerData[TaggedBatch]``."""

    ocean: OceanData

    @property
    def layout(self) -> DataLayout:
        return self.ocean.layout

    def loaders(
        self,
        window: Window,
        *,
        batch_size: int,
        val_batch_size: int,
        device: torch.device,
        seed: int,
        distributed: Any,
    ) -> StageLoaders[TaggedBatch]:
        return TaggedStageLoaders(
            self.ocean.loaders(
                window,
                batch_size=batch_size,
                val_batch_size=val_batch_size,
                device=device,
                seed=seed,
                distributed=distributed,
            )
        )


class TaggedRollout:
    """The rollout objective's loss, read from a ``TaggedBatch``."""

    def __init__(self, inner: Rollout) -> None:
        self.inner = inner

    def window(self, stage: TrainStage) -> Window:
        return self.inner.window(stage)

    def loss(self, emulator: Emulator, batch: TaggedBatch) -> TrainBatchOutput:
        return self.inner.loss(emulator, batch.inner)

    def after_batch(
        self, emulator: Emulator, batch: TaggedBatch, output: TrainBatchOutput
    ) -> None:
        self.inner.after_batch(emulator, batch.inner, output)

    def state_dict(self) -> dict[str, Any] | None:
        return self.inner.state_dict()

    def load_state_dict(self, state: dict[str, Any] | None) -> None:
        self.inner.load_state_dict(state)


class TaggedValidation(Callback):
    """Adds ``val/mean/loss``, the one-step loss over the trainer's validation
    batches, averaged over batches and then ranks.
    """

    def __init__(self, loss_fn: LossFnWithContext) -> None:
        self.loss_fn = loss_fn

    def on_fit_start(self, trainer: Any) -> None:
        if not isinstance(trainer.data, TaggedData):
            raise ValueError("TaggedValidation validates a TaggedData run")

    def on_epoch_end(self, trainer: Any, end: EpochEnd) -> None:
        trainer.model.eval()
        total = torch.zeros((), device=trainer.device)
        batches = 0
        with torch.no_grad(), trainer.eval_weights():
            for batch in trainer.val_loader:
                total += validate_batch(trainer.model, batch.inner, self.loss_fn).loss
                batches += 1
        end.logs["val/mean/loss"] = float(all_reduce_mean(total / batches))
