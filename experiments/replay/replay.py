# SPDX-FileCopyrightText: 2026 Samudra Authors
#
# SPDX-License-Identifier: Apache-2.0

"""Replay-buffer training (#1046) as a Samudra plugin.

An ordinary training rollout always starts from a true ocean state, so the
model never trains on the states it produces itself. Replay keeps a buffer of
the model's own predicted states from earlier batches and restarts later
rollouts from them, against the true forcing and labels that follow each
stored state's time. The model learns to correct its own errors without
backpropagating through a long rollout.

Each rank keeps ``buffer_size`` entries. An entry is a *cursor*, the training
window its rollout started from (its seed) and how many model steps the model
has advanced it (its lead), and, once advanced, the predicted input history at
that time. Every batch replaces a ``replay_fraction`` of its rows with entries
drawn from the buffer: the objective reads the true window at each entry's
current time, swaps its initial state for the stored one, and trains the usual
rollout. Afterwards each drawn entry stores its detached state ``advance_steps``
model steps on, or restarts from a random true window when its lead would reach
the cap. Entries at lead 0 store nothing: their initial state is the true one.

Importing this module registers ``objective: replay`` (``plugins: [replay]``,
with this directory on ``PYTHONPATH``).

Comments marked ``Library gap`` name what Samudra should arguably provide.
"""

import dataclasses
import logging
from collections.abc import Sequence
from typing import ClassVar

import torch
from pydantic import Field, model_validator

import samudra as sam
from samudra import ModelBatch, TrainBatchOutput, TrainStage
from samudra.config import RolloutObjectiveConfig

# Library gap: no public way to read a chosen training window (see read).
from samudra.datasets import TorchTrainDataset
from samudra.objective import Window
from samudra.utils.distributed import get_rank
from samudra.utils.loss import LossFnWithContext
from samudra.utils.train import collate_host_batches

logger = logging.getLogger(__name__)


@dataclasses.dataclass(frozen=True)
class Cursor:
    """Where a buffer entry is in time."""

    seed: int
    """Index of the training window the entry's rollout started from."""
    lead: int
    """Model steps the entry has been advanced from its seed."""


class ReplayBuffer:
    """One rank's entries: their cursors, their stored states and the RNG that
    draws them. It reads no data and runs no model.

    States live on the CPU, so the buffer doesn't compete with the model for
    accelerator memory: at 1° with two input states of 77 channels, an entry
    is 40 MB, and 32 entries are 1.3 GB of host memory per rank.
    """

    def __init__(self, size: int, *, seed: int) -> None:
        if size < 1:
            raise ValueError(f"buffer size must be at least 1, got {size}")
        self.size = size
        self.generator = torch.Generator().manual_seed(seed)
        self.cursors: list[Cursor] = []
        self.states: list[torch.Tensor | None] = []
        self.batches = 0

    def _fresh(self, num_seeds: int) -> Cursor:
        seed = torch.randint(num_seeds, (), generator=self.generator)
        return Cursor(int(seed), 0)

    def _restart(self, slot: int, num_seeds: int) -> None:
        self.cursors[slot] = self._fresh(num_seeds)
        self.states[slot] = None

    def draw(self, n: int, *, num_seeds: int) -> list[int]:
        """``n`` distinct slots to train, filling an empty buffer with seeds
        drawn from windows ``[0, num_seeds)`` first.
        """
        if not 1 <= n <= self.size:
            raise ValueError(f"can't draw {n} of {self.size} entries")
        if not self.cursors:
            self.cursors = [self._fresh(num_seeds) for _ in range(self.size)]
            self.states = [None] * self.size
        slots = torch.randperm(self.size, generator=self.generator)[:n]
        return [int(slot) for slot in slots]

    def restart_invalid(self, *, num_seeds: int, cap: int) -> int:
        """Restart every entry outside the seeds or lead cap now in force (after
        a curriculum stage changes them); returns how many.
        """
        invalid = [
            slot
            for slot, cursor in enumerate(self.cursors)
            if cursor.seed >= num_seeds or cursor.lead >= cap
        ]
        for slot in invalid:
            self._restart(slot, num_seeds)
        return len(invalid)

    def commit(
        self,
        slots: Sequence[int],
        states: torch.Tensor,
        *,
        advance: int,
        cap: int,
        num_seeds: int,
        refresh_every: int | None,
    ) -> None:
        """Advance each trained slot by ``advance`` model steps and store its
        state, ``states[row]`` for ``slots[row]``; a slot whose lead would reach
        ``cap`` restarts from a fresh seed instead. Every ``refresh_every``
        batches, as many other slots as were trained also restart.
        """
        if len(slots) != len(states):
            raise ValueError(f"{len(slots)} slots but {len(states)} states")
        states = states.detach().cpu()
        for row, slot in enumerate(slots):
            cursor = self.cursors[slot]
            if (lead := cursor.lead + advance) < cap:
                self.cursors[slot] = Cursor(cursor.seed, lead)
                self.states[slot] = states[row].clone()
            else:
                self._restart(slot, num_seeds)
        self.batches += 1
        if refresh_every is not None and self.batches % refresh_every == 0:
            order = torch.randperm(self.size, generator=self.generator).tolist()
            others = [slot for slot in order if slot not in slots]
            for slot in others[: len(slots)]:
                self._restart(slot, num_seeds)

    def mean_lead(self) -> float:
        return sum(c.lead for c in self.cursors) / max(len(self.cursors), 1)

    def lead_after(self, slots: Sequence[int], *, advance: int, cap: int) -> float:
        """The mean lead once ``commit`` advances ``slots`` (before any refresh,
        which restarts others at lead 0).
        """
        leads = [c.lead for c in self.cursors]
        for slot in slots:
            lead = leads[slot] + advance
            leads[slot] = lead if lead < cap else 0
        return sum(leads) / len(leads)


class Replay(sam.Rollout):
    """The rollout objective, with a fraction of every batch's rows restarted
    from the model's own earlier predictions.

    ``max_lead_steps`` holds one lead cap per curriculum stage, or one for
    every stage. A ``replay_fraction`` of 0 is exactly ``Rollout``. Each
    replaying batch reports ``mean_lead``, the buffer's mean lead in model
    steps after the batch's states are stored.
    """

    metric_names: ClassVar[tuple[str, ...]] = ("mean_lead",)

    def __init__(
        self,
        loss_fn: LossFnWithContext,
        data: sam.OceanData,
        *,
        buffer_size: int,
        replay_fraction: float,
        max_lead_steps: Sequence[int],
        advance_steps: int = 1,
        refresh_every: int | None = None,
        seed: int = 0,
        detach_every: int = 0,
        delayed_loss_estimate: bool = False,
    ) -> None:
        super().__init__(
            loss_fn,
            detach_every=detach_every,
            delayed_loss_estimate=delayed_loss_estimate,
        )
        if not 0 <= replay_fraction <= 1:
            raise ValueError(
                f"replay_fraction must be in [0, 1], got {replay_fraction}"
            )
        if not max_lead_steps or min(max_lead_steps) <= advance_steps:
            raise ValueError(
                f"every lead cap must exceed advance_steps={advance_steps}, or no "
                f"entry is ever stored; got max_lead_steps={list(max_lead_steps)}"
            )
        self.data = data
        self.buffer = ReplayBuffer(buffer_size, seed=seed)
        self.replay_fraction = replay_fraction
        self.max_lead_steps = tuple(max_lead_steps)
        self.advance_steps = advance_steps
        self.refresh_every = refresh_every
        self._stage: TrainStage | None = None
        # What the current stage's reads need; see _prepare.
        self._prepared: tuple[int, tuple[str, ...]] | None = None
        self._dataset: TorchTrainDataset
        self._window_step = 1
        self._cap = 0
        self._num_seeds = 0
        # The slots trained in the last loss and their states, for after_batch.
        self._pending: tuple[list[int], torch.Tensor] | None = None

    def window(self, stage: TrainStage) -> Window:
        # The lead-cap schedule rides on curriculum stages (of equal rollout
        # length, in configs/replay.yaml), which the objective learns here.
        # Library gap: it can't check its settings against the curriculum when
        # the config loads, only now.
        self._stage = stage
        return super().window(stage)

    def cap_for(self, stage: TrainStage) -> int:
        """The lead cap in force during ``stage``."""
        if len(self.max_lead_steps) == 1:
            return self.max_lead_steps[0]
        if stage.index >= len(self.max_lead_steps):
            raise ValueError(
                f"curriculum stage {stage.index} has no lead cap: max_lead_steps "
                f"{list(self.max_lead_steps)} needs one per stage, or a single one"
            )
        return self.max_lead_steps[stage.index]

    def _prepare(self, inputs: tuple[str, ...]) -> None:
        """Set up reads of the current stage's windows, carrying ``inputs``."""
        if self._stage is None:
            raise RuntimeError("the trainer calls window(stage) before loss()")
        if self._prepared == (self._stage.index, inputs):
            return
        stage = self._stage
        if self.advance_steps > stage.length:
            raise ValueError(
                f"advance_steps={self.advance_steps} is longer than stage "
                f"{stage.index}'s {stage.length}-step rollout"
            )
        # Library gap: no public way to read a chosen training window. The
        # objective rebuilds what the loader builds: the windows, the PyTorch
        # adapter that reads one, the collation and the normalization. And a
        # batch doesn't say which windows it came from, so replay supports one
        # source at one stride, where every batch comes from the same windows.
        windows = self.data.training_windows(Window(steps=stage.length, inputs=inputs))
        if len(windows) != 1:
            raise ValueError(
                f"replay reads from one training source at one stride; this data "
                f"has {len(windows)} source-stride pairs"
            )
        (training,) = windows
        self._window_step = training.output_steps * training.stride
        self._cap = self.cap_for(stage)
        # Every lead an entry can reach must leave a whole window of truth.
        self._num_seeds = len(training) - (self._cap - 1) * self._window_step
        if self._num_seeds < 1:
            raise ValueError(
                f"the training period has {len(training)} windows of "
                f"{stage.length} steps, too few for a lead cap of {self._cap}"
            )
        self._dataset = TorchTrainDataset(training, concurrent_compute_=True)
        if self.buffer.cursors:
            restarted = self.buffer.restart_invalid(
                num_seeds=self._num_seeds, cap=self._cap
            )
            logger.info(
                f"Replay: {restarted} entries restarted for stage {stage.index}"
            )
        logger.info(
            f"Replay stage {stage.index}: lead cap {self._cap}, seeds from "
            f"{self._num_seeds} of {len(training)} windows"
        )
        self._prepared = (stage.index, inputs)

    def window_index(self, cursor: Cursor) -> int:
        """The training window whose truth starts at ``cursor``'s time."""
        return cursor.seed + cursor.lead * self._window_step

    def read(self, indices: Sequence[int], device: torch.device) -> ModelBatch:
        """The training windows ``indices`` of the current stage, as the loader
        would deliver them: normalized, masked and on ``device``.
        """
        # Library gap: these reads run in the training step, on the critical
        # path, outside the loader's worker processes and prefetching.
        host = collate_host_batches([self._dataset[index] for index in indices])
        return self._dataset.to_model_batch(host, device)

    def replay_batch(
        self, emulator: sam.Emulator, batch: ModelBatch
    ) -> tuple[ModelBatch, list[int]]:
        """``batch`` with its first rows replaced by drawn buffer entries, and
        the slots drawn, in row order.

        Each replaced row is the true window at its entry's time, with the
        stored state as its initial state (or the true one, at lead 0).
        """
        self._prepare(emulator.inputs)
        rows = batch[0].prognostic.shape[0]
        n = round(self.replay_fraction * rows)
        if n == 0:
            raise ValueError(
                f"replay_fraction={self.replay_fraction} of a batch of {rows} "
                "replays no rows"
            )
        if n > self.buffer.size:
            raise ValueError(
                f"replaying {n} rows a batch needs buffer_size >= {n}, got "
                f"{self.buffer.size}"
            )
        slots = self.buffer.draw(n, num_seeds=self._num_seeds)
        indices = [self.window_index(self.buffer.cursors[s]) for s in slots]
        # Library gap: the loader can't be told which windows to read, so it has
        # already read the rows replay replaces; at replay_fraction 1 that whole
        # read is wasted (#1046 instead plans the epoch and drives the sampler,
        # which a plugin can't replace).
        truth = self.read(indices, batch[0].prognostic.device)
        if len(truth) != len(batch):
            raise RuntimeError("replayed windows and the batch differ in length")
        initial = torch.stack(
            [
                row if state is None else state.to(row)
                for row, state in zip(
                    truth[0].prognostic,
                    [self.buffer.states[s] for s in slots],
                    strict=True,
                )
            ]
        )

        def join(replayed: torch.Tensor, loaded: torch.Tensor) -> torch.Tensor:
            return torch.cat((replayed, loaded[n:]))

        mixed = ModelBatch(batch.ctx)
        for k, (replayed, loaded) in enumerate(zip(truth, batch, strict=True)):
            mixed.append(
                join(initial if k == 0 else replayed.prognostic, loaded.prognostic),
                join(replayed.forcing, loaded.forcing),
                join(replayed.label, loaded.label),
                {
                    name: join(replayed.inputs[name], value)
                    for name, value in loaded.inputs.items()
                },
            )
        mixed.load_stats = batch.load_stats
        return mixed, slots

    def loss(self, emulator: sam.Emulator, batch: ModelBatch) -> TrainBatchOutput:
        if self.replay_fraction == 0:
            output = super().loss(emulator, batch)
            # Nothing is drawn, so the lead stays where it is: 0.
            return dataclasses.replace(
                output, metrics={"mean_lead": torch.tensor(self.buffer.mean_lead())}
            )
        batch, slots = self.replay_batch(emulator, batch)
        # The recipe (docs/concepts/rollout-recipe.md), starting from the mixed
        # batch (whose replayed rows hold stored histories) and keeping the
        # state advance_steps in. A history is the whole state of an emulator
        # without memory; replay refuses the others.
        state = emulator.start(batch[0].prognostic, batch.ctx, **batch.start_inputs)
        if state.memory is not None:
            raise NotImplementedError(
                "replay stores input histories only, not an emulator's memory"
            )
        loss_per_channel = torch.zeros(())
        kept: torch.Tensor | None = None
        for index, step in enumerate(batch.steps):
            if index > 0 and self.detach_every > 0 and index % self.detach_every == 0:
                state = state.detach()
            prediction, next_state = emulator.step(
                state, step.forcing, batch.ctx, **step.inputs
            )
            loss_per_channel = loss_per_channel + self.loss_fn(
                *emulator.loss_coordinates(state, prediction, step.label, batch.ctx)
            )
            state = next_state
            if index + 1 == self.advance_steps:
                # The history the model itself would feed its next step.
                kept = state.history[: len(slots)].detach()
        assert kept is not None
        self._pending = (slots, kept)
        # The lead after after_batch stores this batch's states: reported here,
        # since metrics come with the loss.
        lead = self.buffer.lead_after(slots, advance=self.advance_steps, cap=self._cap)
        return TrainBatchOutput(
            loss_per_channel.mean(),
            loss_per_channel=loss_per_channel,
            metrics={"mean_lead": torch.tensor(lead)},
        )

    def after_batch(
        self,
        emulator: sam.Emulator,
        batch: ModelBatch,
        output: TrainBatchOutput,
        progress: sam.TrainBatchProgress,
    ) -> None:
        # Runs after every micro-batch, so with gradient accumulation each one's
        # states are stored before the next micro-batch draws.
        if self._pending is not None:
            slots, states = self._pending
            self._pending = None
            self.buffer.commit(
                slots,
                states,
                advance=self.advance_steps,
                cap=self._cap,
                num_seeds=self._num_seeds,
                refresh_every=self.refresh_every,
            )
        super().after_batch(emulator, batch, output, progress)

    # Library gap: an objective's state is checkpointed from rank 0 only, so
    # there is no place for each rank's buffer. state_dict stays Rollout's (the
    # loss's state); a resumed run starts with an empty buffer, which refills
    # within a few lead caps' worth of draws.


@sam.register_objective("replay")
class ReplayObjectiveConfig(RolloutObjectiveConfig):
    """The loss summed over a rollout, with a fraction of every batch's rows
    restarted from the model's own earlier predictions (replay, #1046).
    """

    buffer_size: int = Field(default=32, ge=1, description="Entries per rank.")
    replay_fraction: float = Field(
        default=1.0,
        ge=0,
        le=1,
        description="Fraction of each batch's rows drawn from the buffer; 0 is the "
        "plain rollout, 1 is #1046.",
    )
    max_lead_steps: list[int] = Field(
        default=[3, 5, 7],
        min_length=1,
        description="Lead cap, in model steps, of each curriculum stage, or one for "
        "all. An entry restarts from truth when its lead would reach it, so "
        "initial states are at most cap - 1 steps old.",
    )
    advance_steps: int = Field(
        default=1,
        ge=1,
        description="Model steps an entry advances each time it trains.",
    )
    refresh_every: int | None = Field(
        default=16,
        ge=1,
        description="Every this many batches, restart as many other entries as "
        "were trained; null never does.",
    )
    seed: int = Field(
        default=0,
        description="Seed of the buffer's draws; each rank adds its rank.",
    )

    @model_validator(mode="after")
    def _caps_exceed_advance(self) -> "ReplayObjectiveConfig":
        if min(self.max_lead_steps) <= self.advance_steps:
            raise ValueError(
                f"every lead cap must exceed advance_steps={self.advance_steps}; "
                f"got max_lead_steps={self.max_lead_steps}"
            )
        return self

    def build(self, loss: LossFnWithContext, data: sam.OceanData) -> Replay:
        return Replay(
            loss,
            data,
            buffer_size=self.buffer_size,
            replay_fraction=self.replay_fraction,
            max_lead_steps=self.max_lead_steps,
            advance_steps=self.advance_steps,
            refresh_every=self.refresh_every,
            # Library gap: an objective config's build gets neither the run's
            # seed nor the rank, so the buffer keeps a seed of its own.
            seed=self.seed + get_rank(),
            detach_every=self.detach_every,
            delayed_loss_estimate=self.delayed_loss_estimate,
        )
