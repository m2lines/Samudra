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
from typing import Any, cast

import pytest
import torch

from samudra import (
    BatchCounts,
    Callback,
    Emulator,
    ModelBatch,
    OceanData,
    RolloutState,
    TrainBatchOutput,
    TrainBatchProgress,
    Trainer,
)
from samudra.callbacks import BatchEnd, EpochEnd, LossScales, PerChannelLoss, Validation
from samudra.config import CpuDataLoadingConfig, DistributedConfig, ObjectiveConfig
from samudra.curriculum import Curriculum, TrainStage
from samudra.losses import mse
from samudra.objective import Rollout, Window
from samudra.utils.data import DataBundle, LoadStats
from samudra.utils.loss import DynamicLoss
from tests.conftest import TEST_DATA_LAYOUT

CHANNELS = len(TEST_DATA_LAYOUT.prognostic_var_names)
FINE, COARSE = (4, 8), (2, 4)


@dataclasses.dataclass
class TwoGrids:
    """One step's fields on a fine grid and on a coarse one."""

    fine: torch.Tensor
    coarse: torch.Tensor
    load_stats: LoadStats | None = None

    def counts(self, world_size: int) -> BatchCounts:
        samples = self.fine.shape[0] * world_size
        cells = samples * (self.fine[0, 0].numel() + self.coarse[0, 0].numel())
        return BatchCounts(
            sample_windows=samples,
            model_examples=samples,
            output_grid_cells=cells,
            target_values=cells * CHANNELS,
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
    """Random fields on both grids, one batch an epoch for each of
    ``load_times``, which says how long each took to load, if known. It
    records each stage it loads for.
    """

    load_times: tuple[float | None, ...] = (0.0, 0.0, 0.0)
    stages: list[TrainStage] = dataclasses.field(default_factory=list)

    def loaders(
        self,
        window: Window,
        *,
        stage: TrainStage,
        val_batch_size: int,
        device: torch.device,
        seed: int,
        distributed: DistributedConfig | None,
    ) -> TwoGridLoaders:
        self.stages.append(stage)
        generator = torch.Generator().manual_seed(seed)
        batch_size = stage.batch_size

        def batch(seconds: float | None) -> TwoGrids:
            fine = torch.randn(batch_size, CHANNELS, *FINE, generator=generator)
            coarse = torch.randn(batch_size, CHANNELS, *COARSE, generator=generator)
            stats = None if seconds is None else LoadStats(seconds)
            return TwoGrids(fine, coarse, stats)

        return TwoGridLoaders(
            TwoGridLoader([batch(seconds) for seconds in self.load_times]),
            TwoGridLoader([]),
        )


class Scale(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.weight = torch.nn.Parameter(torch.zeros(()))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.weight * x


class DoubleOnBothGrids:
    """Teaches the network to double its input on each grid, with one loss
    over both and no breakdown by channel.
    """

    def window(self, stage: TrainStage) -> Window:
        return Window(steps=stage.length)

    def loss(self, emulator: Emulator, batch: TwoGrids) -> TrainBatchOutput:
        error = [
            torch.mean((emulator.network(x) - 2 * x) ** 2)
            for x in (batch.fine, batch.coarse)
        ]
        return TrainBatchOutput(error[0] + error[1])


def two_grid_trainer(
    data: TwoGridData = TwoGridData(),
    objective: DoubleOnBothGrids = DoubleOnBothGrids(),
    **settings,
) -> Trainer[TwoGrids]:
    return Trainer(
        Emulator(Scale(), out_channels=CHANNELS, input_steps=1, output_steps=1),
        objective,
        data,
        curriculum=Curriculum.constant(1, batch_size=2),
        optimizer=lambda params: torch.optim.SGD(params, lr=0.1),
        **settings,
    )


class Logs(Callback):
    def __init__(self) -> None:
        self.batches: list[dict[str, Any]] = []
        self.epochs: list[dict[str, Any]] = []

    def on_batch_end(self, trainer: Trainer, end: BatchEnd) -> None:
        self.batches.append(dict(end.logs))

    def on_epoch_end(self, trainer: Trainer, end: EpochEnd) -> None:
        self.epochs.append(dict(end.logs))


def test_fit_trains_on_a_loaders_own_batches():
    logs = Logs()
    trainer = two_grid_trainer(callbacks=[logs])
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
    # The loss is logged, and no breakdown by channel.
    assert all("train/batch/loss" in batch for batch in logs.batches)
    (epoch,) = logs.epochs
    assert "train/mean/loss" in epoch
    assert not [key for key in epoch if key.startswith("train/loss/")]


class CountsUpdates(DoubleOnBothGrids):
    """Records what the trainer tells ``after_batch`` about each batch."""

    def __init__(self) -> None:
        self.seen: list[tuple[int, bool]] = []
        self.weights: list[float] = []

    def after_batch(
        self,
        emulator: Emulator,
        batch: TwoGrids,
        output: TrainBatchOutput,
        progress: TrainBatchProgress,
    ) -> None:
        self.seen.append((progress.epoch, progress.optimizer_stepped))
        self.weights.append(cast(Scale, emulator.network).weight.item())


def test_after_batch_knows_the_epoch_and_which_batches_end_an_update():
    objective = CountsUpdates()
    trainer = Trainer(
        Emulator(Scale(), out_channels=CHANNELS, input_steps=1, output_steps=1),
        objective,
        TwoGridData(),
        curriculum=Curriculum.constant(1, batch_size=2, gradient_accumulation_steps=2),
        optimizer=lambda params: torch.optim.SGD(params, lr=0.1),
    )

    trainer.fit(2)

    # Three batches an epoch, accumulated in twos: the second ends an update,
    # and so does the third, the epoch's last.
    assert objective.seen == [
        (1, False),
        (1, True),
        (1, True),
        (2, False),
        (2, True),
        (2, True),
    ]
    # It sees the weights after the update: they change exactly at the
    # batches that end one.
    before = [0.0, *objective.weights[:-1]]
    changed = [after != was for was, after in zip(before, objective.weights)]
    assert changed == [stepped for _, stepped in objective.seen]
    assert trainer.train_progress.optimizer_steps == 4


def test_the_data_loads_for_the_stage_the_trainer_enters():
    data = TwoGridData()
    trainer = Trainer(
        Emulator(Scale(), out_channels=CHANNELS, input_steps=1, output_steps=1),
        DoubleOnBothGrids(),
        data,
        curriculum=Curriculum.constant(1, batch_size=2, gradient_accumulation_steps=3),
        optimizer=lambda params: torch.optim.SGD(params, lr=0.1),
    )

    trainer.fit(1)

    # The data sees where each update ends: after 3 batches of 2 on this rank.
    assert data.stages == [
        TrainStage(index=0, length=1, batch_size=2, gradient_accumulation_steps=3)
    ]


def test_a_batch_without_load_stats_logs_no_load_time():
    logs = Logs()
    trainer = two_grid_trainer(TwoGridData((None, 0.5, None)), callbacks=[logs])

    trainer.fit(1)

    # The last batch doesn't repeat the one before's.
    logged = [batch.get("train/batch/data_load_time") for batch in logs.batches]
    assert logged == [None, 0.5, None]


class ClaimsChannels(DoubleOnBothGrids):
    reports_loss_per_channel = True


class HidesChannels(DoubleOnBothGrids):
    def loss(self, emulator: Emulator, batch: TwoGrids) -> TrainBatchOutput:
        loss = super().loss(emulator, batch).loss
        return TrainBatchOutput(loss, loss_per_channel=loss.detach().expand(CHANNELS))


@pytest.mark.parametrize(
    "objective,error",
    [
        (ClaimsChannels(), "returned no loss_per_channel"),
        (HidesChannels(), "doesn't set reports_loss_per_channel"),
    ],
)
def test_a_loss_per_channel_must_match_its_declaration_before_any_update(
    objective, error
):
    trainer = two_grid_trainer(objective=objective)

    with pytest.raises(ValueError, match=error):
        trainer.fit(1)
    assert trainer.train_progress.optimizer_steps == 0


@pytest.mark.parametrize(
    "callback",
    [
        PerChannelLoss(TEST_DATA_LAYOUT),
        LossScales(
            DynamicLoss(mse, limit=None, device=torch.device("cpu"), num_channels=1),
            TEST_DATA_LAYOUT,
        ),
    ],
    ids=["PerChannelLoss", "LossScales"],
)
def test_a_per_channel_callback_stops_a_fit_without_per_channel_losses(callback):
    trainer = two_grid_trainer(callbacks=[callback])

    with pytest.raises(ValueError, match="doesn't report one"):
        trainer.fit(1)
    assert trainer.num_batches_seen == 0


def test_fields_after_the_loss_are_keyword_only():
    with pytest.raises(TypeError):
        TrainBatchOutput(torch.zeros(()), {"skill": torch.zeros(())})  # type: ignore[arg-type, misc]


def test_validation_on_other_data_stops_the_fit_before_any_training():
    ocean = OceanData(
        DataBundle([], [], None, TEST_DATA_LAYOUT),
        CpuDataLoadingConfig(),
        input_steps=1,
        output_steps=1,
    )
    trainer = two_grid_trainer(callbacks=[Validation(ocean, mse)])

    with pytest.raises(ValueError, match="Pass Validation the data object"):
        trainer.fit(1)
    assert trainer.num_batches_seen == 0


def _a_mismatched_objective_does_not_type_check() -> None:
    # Never run: Rollout reads ModelBatches, which TwoGridData doesn't yield,
    # so no batch type fits both.
    Trainer(  # type: ignore[misc]
        Emulator(Scale(), out_channels=CHANNELS, input_steps=1, output_steps=1),
        Rollout(mse),
        TwoGridData(),
        curriculum=Curriculum.constant(1, batch_size=2),
    )


@dataclasses.dataclass
class Entry:
    origin: int
    states: torch.Tensor


class KeepsState(DoubleOnBothGrids):
    """An objective whose state is ``self.state``, as given."""

    def __init__(self, state: Any) -> None:
        self.state = state

    def state_dict(self) -> Any:
        return self.state

    def load_state_dict(self, state: Any) -> None:
        self.state = state


def test_an_objective_s_plain_state_checkpoints_without_unpickling_code(tmp_path):
    state = {"updates": 3, "pools": {"obs": [{"origin": 7, "states": torch.ones(2)}]}}
    trainer = two_grid_trainer(objective=KeepsState(state))
    torch.save(trainer.state_dict(), tmp_path / "ckpt.pt")

    saved = torch.load(tmp_path / "ckpt.pt", weights_only=True)

    assert saved["loss_fn_state"]["pools"]["obs"][0]["origin"] == 7


def test_an_objective_state_a_checkpoint_could_not_load_fails_when_saved():
    state = {"pools": {"obs": [Entry(7, torch.ones(2))]}}
    trainer = two_grid_trainer(objective=KeepsState(state))

    with pytest.raises(TypeError, match=r"Entry at state\['pools'\]\['obs'\]\[0\]"):
        trainer.state_dict()


class SometimesReconstructs(DoubleOnBothGrids):
    """Reports ``reconstruction`` on its second batch of each epoch only."""

    metric_names = ("skill", "reconstruction")
    optional_metric_names = ("reconstruction",)

    def __init__(self) -> None:
        self.batches = 0

    def loss(self, emulator: Emulator, batch: TwoGrids) -> TrainBatchOutput:
        output = super().loss(emulator, batch)
        self.batches += 1
        metrics = {"skill": torch.tensor(float(self.batches))}
        if self.batches == 2:
            metrics["reconstruction"] = torch.tensor(5.0)
        return TrainBatchOutput(output.loss, metrics=metrics)


def test_a_batch_may_leave_out_an_optional_metric():
    logs = Logs()
    trainer = two_grid_trainer(objective=SometimesReconstructs(), callbacks=[logs])

    trainer.fit(1)

    assert [b.get("train/batch/reconstruction") for b in logs.batches] == [
        None,
        5.0,
        None,
    ]
    (epoch,) = logs.epochs
    # Each metric's mean is over the batches that reported it.
    assert epoch["train/mean/reconstruction"] == 5.0
    assert epoch["train/mean/skill"] == 2.0


class RecordsWindows(TwoGridData):
    """Records each window the trainer asks for."""

    def __init__(self) -> None:
        super().__init__()
        self.windows: list[Window] = []

    def loaders(self, window: Window, **settings: Any) -> TwoGridLoaders:
        self.windows.append(window)
        return super().loaders(window, **settings)


def test_the_trainer_asks_the_data_for_the_emulator_s_start_inputs():
    class StartsFromSST(Emulator):
        start_inputs = ("sst",)

        def start(self, history, ctx, **inputs):
            return RolloutState(inputs["sst"])

    data = RecordsWindows()
    trainer = Trainer(
        StartsFromSST(Scale(), out_channels=CHANNELS, input_steps=1, output_steps=1),
        DoubleOnBothGrids(),
        data,
        curriculum=Curriculum.constant(1, batch_size=2),
        optimizer=lambda params: torch.optim.SGD(params, lr=0.1),
    )

    trainer.fit(1)

    assert [window.start_inputs for window in data.windows] == [("sst",)]


class Doubler(Emulator):
    """An emulator with a method of its own, which an objective may need."""

    def twice(self, x: torch.Tensor) -> torch.Tensor:
        return 2 * self.network(x)


class NeedsDoubler:
    def window(self, stage: TrainStage) -> Window:
        return Window(steps=stage.length)

    def loss(self, emulator: Doubler, batch: TwoGrids) -> TrainBatchOutput:
        error = emulator.twice(batch.fine) - 4 * batch.fine
        return TrainBatchOutput(torch.mean(error**2))


class RolloutOfDoubler:
    def window(self, stage: TrainStage) -> Window:
        return Window(steps=stage.length)

    def loss(self, emulator: Doubler, batch: ModelBatch) -> TrainBatchOutput:
        first = batch[0]
        return TrainBatchOutput(torch.mean(emulator.twice(first.prognostic) ** 2))


class _BuildsRolloutOfDoubler(ObjectiveConfig):
    # Never built: a registered objective's config may build an objective
    # that names the emulator it needs.
    def build(self, loss: Any, data: Any, spec: Any) -> RolloutOfDoubler:
        return RolloutOfDoubler()


def _an_objective_s_emulator_type_is_checked() -> None:
    # Never run: an objective that needs a Doubler type-checks with one, and
    # not with a plain Emulator; one that reads any Emulator takes a Doubler.
    doubler = Doubler(Scale(), out_channels=CHANNELS, input_steps=1, output_steps=1)
    plain = Emulator(Scale(), out_channels=CHANNELS, input_steps=1, output_steps=1)
    curriculum = Curriculum.constant(1, batch_size=2)
    Trainer(doubler, NeedsDoubler(), TwoGridData(), curriculum=curriculum)
    Trainer(doubler, DoubleOnBothGrids(), TwoGridData(), curriculum=curriculum)
    Trainer(  # type: ignore[misc]
        plain, NeedsDoubler(), TwoGridData(), curriculum=curriculum
    )
