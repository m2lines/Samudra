# SPDX-FileCopyrightText: 2026 Samudra Authors
#
# SPDX-License-Identifier: Apache-2.0

"""A data loader's own batch type, paired with an objective that reads it.

The batch here holds a step over two grids, which a ``ModelBatch`` can't. mypy
checks this module (through pre-commit), so the pairing below is also a check
that the types line up without casts. ``warn_unused_ignores`` is on for this
module (see ``pyproject.toml``), so the ignore in
``_a_mismatched_objective_does_not_type_check`` fails mypy if the mismatch it
marks ever stops being a type error.
"""

import dataclasses
from collections.abc import Iterator

import pytest
import torch

from samudra import (
    Emulator,
    LoadStats,
    OceanData,
    TrainBatchOutput,
    TrainBatchProgress,
    Trainer,
)
from samudra.callbacks import Validation
from samudra.config import CpuDataLoadingConfig, DistributedConfig
from samudra.constants import DataLayout
from samudra.curriculum import Curriculum, TrainStage
from samudra.losses import mse
from samudra.objective import Rollout, Window
from samudra.utils.data import DataBundle
from tests.conftest import TEST_DATA_LAYOUT

CHANNELS = len(TEST_DATA_LAYOUT.prognostic_var_names)
FINE, COARSE = (4, 8), (2, 4)


@dataclasses.dataclass
class TwoGrids:
    """One step's fields on a fine grid and on a coarse one."""

    fine: torch.Tensor
    coarse: torch.Tensor
    load_stats: LoadStats | None = None

    def progress(self, world_size: int) -> TrainBatchProgress:
        samples = self.fine.shape[0] * world_size
        cells = samples * (self.fine[0, 0].numel() + self.coarse[0, 0].numel())
        return TrainBatchProgress(
            sample_windows=samples,
            model_examples=samples,
            output_grid_cells=cells,
            target_values=cells * CHANNELS,
            input_grid_lat=FINE[0],
            input_grid_lon=FINE[1],
            output_grid_lat=FINE[0],
            output_grid_lon=FINE[1],
        )


@dataclasses.dataclass
class TwoGridLoader:
    batches: list[TwoGrids]

    def __iter__(self) -> Iterator[TwoGrids]:
        return iter(self.batches)

    def __len__(self) -> int:
        return len(self.batches)

    def set_epoch(self, epoch: int) -> None:
        pass

    def close(self) -> None:
        pass


@dataclasses.dataclass
class TwoGridLoaders:
    train: TwoGridLoader
    val: TwoGridLoader

    def set_epoch(self, epoch: int) -> None:
        pass

    def close(self) -> None:
        pass


@dataclasses.dataclass
class TwoGridData:
    """Three batches an epoch, of random fields on both grids."""

    layout: DataLayout = TEST_DATA_LAYOUT

    def loaders(
        self,
        window: Window,
        *,
        batch_size: int,
        val_batch_size: int,
        device: torch.device,
        seed: int,
        distributed: DistributedConfig | None = None,
    ) -> TwoGridLoaders:
        generator = torch.Generator().manual_seed(seed)

        def batch() -> TwoGrids:
            fine = torch.randn(batch_size, CHANNELS, *FINE, generator=generator)
            coarse = torch.randn(batch_size, CHANNELS, *COARSE, generator=generator)
            return TwoGrids(fine, coarse, LoadStats(0.0))

        return TwoGridLoaders(
            TwoGridLoader([batch() for _ in range(3)]), TwoGridLoader([])
        )


class Scale(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.weight = torch.nn.Parameter(torch.zeros(()))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.weight * x


class DoubleOnBothGrids:
    """Teaches the network to double its input on each grid."""

    def window(self, stage: TrainStage) -> Window:
        return Window(steps=stage.length)

    def loss(self, emulator: Emulator, batch: TwoGrids) -> TrainBatchOutput:
        error = [
            torch.mean((emulator.network(x) - 2 * x) ** 2)
            for x in (batch.fine, batch.coarse)
        ]
        loss = error[0] + error[1]
        return TrainBatchOutput(loss, loss.detach().expand(CHANNELS))


def two_grid_trainer(**settings) -> Trainer[TwoGrids]:
    return Trainer(
        Emulator(Scale(), out_channels=CHANNELS, input_steps=1),
        DoubleOnBothGrids(),
        TwoGridData(),
        curriculum=Curriculum.constant(1, batch_size=2),
        optimizer=lambda params: torch.optim.SGD(params, lr=0.1),
        **settings,
    )


def test_fit_trains_on_a_loaders_own_batches():
    trainer = two_grid_trainer()
    held_out = TwoGrids(
        torch.randn(2, CHANNELS, *FINE), torch.randn(2, CHANNELS, *COARSE)
    )
    objective = trainer.objective
    before = objective.loss(trainer.model, held_out).loss.item()

    trainer.fit(1)

    assert objective.loss(trainer.model, held_out).loss.item() < before
    assert trainer.train_progress.optimizer_steps == 3
    # The trainer counts what each batch says it holds: both grids.
    cells_per_batch = 2 * (FINE[0] * FINE[1] + COARSE[0] * COARSE[1])
    assert trainer.train_progress.output_grid_cells_seen == 3 * cells_per_batch


def test_validation_of_model_batches_is_refused_when_the_trainer_is_built():
    ocean = OceanData(
        DataBundle([], [], None, TEST_DATA_LAYOUT),
        CpuDataLoadingConfig(),
        input_steps=1,
        output_steps=1,
    )
    with pytest.raises(TypeError, match="Validation scores ModelBatches"):
        two_grid_trainer(callbacks=[Validation(ocean, mse)])


def _a_mismatched_objective_does_not_type_check() -> None:
    # Never run: Rollout reads ModelBatches, which TwoGridData doesn't yield,
    # so no batch type fits both.
    Trainer(  # type: ignore[misc]
        Emulator(Scale(), out_channels=CHANNELS, input_steps=1),
        Rollout(mse),
        TwoGridData(),
        curriculum=Curriculum.constant(1, batch_size=2),
    )
