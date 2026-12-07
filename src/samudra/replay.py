# SPDX-FileCopyrightText: 2026 Samudra Authors
#
# SPDX-License-Identifier: Apache-2.0

"""Replay-buffer training: start rollouts from the model's own predictions.

Each rank keeps ``buffer_size`` entries. An entry is a cursor into the training
windows (a truth seed plus how many model steps the model has advanced it) and,
once advanced, the model-predicted prognostic state at that time. Every training
batch draws entries, runs the ordinary ``steps``-step rollout from their stored
states against the time-aligned truth labels and boundary forcing, and writes the
detached first prediction back, one step older. Entries restart from a fresh
truth seed when they would reach ``max_lead_steps``, and a few random entries are
restarted every ``refresh_every_n_batches`` batches.

Cursor bookkeeping does not depend on model outputs, so a whole epoch of batches
is planned up front and drives the ordinary training data loader. Entries at
lead 0 store no state: their initial state is the truth input that the loader
already reads.
"""

import dataclasses
import logging
import os
import tempfile
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path
from typing import Any

import torch

from samudra.config import ReplayConfig
from samudra.constants import Prognostic
from samudra.datasets import ModelBatch, TrainingWindows
from samudra.utils.output import TrainBatchOutput

logger = logging.getLogger(__name__)


@dataclasses.dataclass(frozen=True)
class ReplayCursor:
    """Where a replay entry is in time."""

    seed: int
    """Training-window index of the truth state the entry started from."""
    lead: int
    """Model steps the entry has been advanced from its seed."""


@dataclasses.dataclass(frozen=True)
class ReplayBatchPlan:
    """One planned training batch and the cursor changes it causes."""

    slots: tuple[int, ...]
    """Buffer entries trained in this batch, in batch order."""
    cursors: tuple[ReplayCursor, ...]
    """Cursor of each trained entry when the batch starts."""
    window_indices: tuple[int, ...]
    """Training window whose truth matches each entry's current time."""
    updates: dict[int, ReplayCursor]
    """Cursor of every entry this batch changes, after the batch."""


def window_identity(windows: TrainingWindows) -> dict[str, Any]:
    """What gives a replay cursor and its stored state their meaning.

    A cursor is an index into ``windows`` and a state is a prognostic input at
    that window's time, so both are only valid for these times, this stride and
    this state layout.
    """
    return {
        "times": [str(time) for time in windows.input_source.time.values],
        "stride": windows.stride,
        "input_steps": windows.input_steps,
        "output_steps": windows.output_steps,
        "prognostic_var_names": list(windows.prognostic_var_names),
    }


class ReplayBuffer:
    """Rank-local replay entries: cursors, predicted states and sampling RNG.

    States are kept on the CPU and moved to the batch's device when used, so
    the buffer does not compete with the model for accelerator memory.
    """

    def __init__(self, buffer_size: int, seed: int) -> None:
        self.buffer_size = buffer_size
        self.generator = torch.Generator().manual_seed(seed)
        self.cursors: list[ReplayCursor] = []
        self.states: list[Prognostic | None] = []
        self.batches_trained = 0
        self.windows: dict[str, Any] | None = None

    def bind_windows(self, identity: dict[str, Any]) -> None:
        """Tie the buffer to the training windows its cursors index.

        Raises if the buffer was restored from a run with other windows: its
        states would be paired with forcing and labels from different times.
        """
        if self.windows is not None and self.windows != identity:
            changed = [
                key for key in identity if self.windows.get(key) != identity[key]
            ]
            raise ValueError(
                "Replay buffer was saved for different training windows "
                f"({', '.join(changed)} changed). Resume with the original training "
                "data settings, or remove the buffer file to restart from truth."
            )
        self.windows = identity

    def plan(
        self,
        *,
        num_batches: int,
        batch_size: int,
        num_seeds: int,
        window_step: int,
        max_lead_steps: int,
        refresh_every_n_batches: int,
    ) -> list[ReplayBatchPlan]:
        """Plan the next ``num_batches`` batches.

        Planning draws from the buffer's RNG and, on first use, fills the buffer
        with truth seeds. It never advances an entry: ``commit`` does that, one
        trained batch at a time.

        Args:
            num_batches: Batches to plan.
            batch_size: Entries trained per batch.
            num_seeds: Seeds are drawn from training windows ``[0, num_seeds)``.
            window_step: Training-window index offset of one model step.
            max_lead_steps: Entries restart from truth on reaching this lead.
            refresh_every_n_batches: Period of the random truth restarts.
        """

        def fresh() -> ReplayCursor:
            seed = torch.randint(num_seeds, (), generator=self.generator)
            return ReplayCursor(seed=int(seed), lead=0)

        if not self.cursors:
            self.cursors = [fresh() for _ in range(self.buffer_size)]
            self.states = [None] * self.buffer_size
        for cursor in self.cursors:
            if cursor.seed >= num_seeds or cursor.lead >= max_lead_steps:
                raise ValueError(
                    f"Replay cursor {cursor} is outside num_seeds={num_seeds} or "
                    f"max_lead_steps={max_lead_steps}; the training data or replay "
                    "curriculum changed since this buffer was saved."
                )

        cursors = list(self.cursors)
        plans = []
        for batch in range(self.batches_trained, self.batches_trained + num_batches):
            slots = torch.randperm(self.buffer_size, generator=self.generator)
            trained = [int(slot) for slot in slots[:batch_size]]
            updates = {}
            for slot in trained:
                lead = cursors[slot].lead + 1
                updates[slot] = (
                    ReplayCursor(cursors[slot].seed, lead)
                    if lead < max_lead_steps
                    else fresh()
                )
            if (batch + 1) % refresh_every_n_batches == 0:
                for slot in slots[batch_size : 2 * batch_size]:
                    updates[int(slot)] = fresh()
            plans.append(
                ReplayBatchPlan(
                    slots=tuple(trained),
                    cursors=tuple(cursors[slot] for slot in trained),
                    window_indices=tuple(
                        cursors[slot].seed + cursors[slot].lead * window_step
                        for slot in trained
                    ),
                    updates=updates,
                )
            )
            for slot, cursor in updates.items():
                cursors[slot] = cursor
        return plans

    def initial_batch(self, plan: ReplayBatchPlan, batch: ModelBatch) -> ModelBatch:
        """Replace the truth initial state of ``batch`` with the stored states."""
        if [self.cursors[slot] for slot in plan.slots] != list(plan.cursors):
            raise RuntimeError("Replay batches must be trained in planned order")
        truth, boundary, label = batch[0]
        if len(truth) != len(plan.slots):
            raise ValueError("Replay plan and batch sizes differ")
        states = [self.states[slot] for slot in plan.slots]
        prognostic = torch.stack(
            [
                row if state is None else state.to(row, non_blocking=True)
                for row, state in zip(truth, states, strict=True)
            ]
        )
        replay_batch = ModelBatch(batch.ctx)
        replay_batch.append(prognostic, boundary, label)
        for step in batch.steps[1:]:
            replay_batch.append(*step)
        replay_batch.load_stats = batch.load_stats
        return replay_batch

    def commit(self, plan: ReplayBatchPlan, next_states: Prognostic) -> None:
        """Store each trained entry's next state and apply the plan's cursors."""
        next_states = next_states.detach().cpu()
        for slot, cursor in plan.updates.items():
            self.cursors[slot] = cursor
            self.states[slot] = None
        for row, slot in enumerate(plan.slots):
            if plan.updates[slot].lead > 0:
                self.states[slot] = next_states[row].clone()
        self.batches_trained += 1

    def state_dict(self) -> dict[str, Any]:
        return {
            "buffer_size": self.buffer_size,
            "generator": self.generator.get_state(),
            "cursors": [dataclasses.astuple(cursor) for cursor in self.cursors],
            "states": self.states,
            "batches_trained": self.batches_trained,
            "windows": self.windows,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        if state["buffer_size"] != self.buffer_size:
            raise ValueError(
                f"Replay buffer_size changed from {state['buffer_size']} to "
                f"{self.buffer_size}"
            )
        self.generator.set_state(state["generator"])
        self.cursors = [ReplayCursor(*cursor) for cursor in state["cursors"]]
        self.states = list(state["states"])
        self.batches_trained = state["batches_trained"]
        self.windows = state["windows"]


def replay_buffer_path(directory: Path, rank: int) -> Path:
    """File holding one rank's replay buffer next to a run's checkpoints."""
    return directory / f"replay_buffer_rank{rank}.pt"


def save_replay_buffer(buffer: ReplayBuffer, path: Path, *, epoch: int) -> None:
    """Atomically write ``buffer`` as it is after training ``epoch``."""
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        torch.save({"epoch": epoch, "buffer": buffer.state_dict()}, tmp)
    os.replace(tmp.name, path)


def load_replay_buffer(buffer: ReplayBuffer, path: Path, *, epoch: int) -> bool:
    """Restore ``buffer`` from ``path`` if it was saved after ``epoch``.

    Returns whether the buffer was restored. A missing file or a file from
    another epoch leaves the buffer empty, so its entries start from truth.
    That costs a few batches of replay depth rather than training progress,
    because entries live for fewer than ``max_lead_steps`` batches anyway.
    """
    if path.exists():
        saved = torch.load(path, map_location="cpu")
        if saved["epoch"] == epoch:
            buffer.load_state_dict(saved["buffer"])
            return True
    logger.warning(
        f"No replay buffer saved at {path} for epoch {epoch}; "
        "starting from fresh truth states."
    )
    return False


class ReplayBatchSampler:
    """Training batch sampler that plans one epoch of replay batches.

    ``set_epoch`` must be called before iterating. ``plans[i]`` describes the
    i-th batch the loader yields.
    """

    def __init__(
        self,
        buffer: ReplayBuffer,
        cfg: ReplayConfig,
        *,
        num_batches: int,
        batch_size: int,
        windows: TrainingWindows,
    ) -> None:
        buffer.bind_windows(window_identity(windows))
        self.buffer = buffer
        self.cfg = cfg
        self.num_batches = num_batches
        self.batch_size = batch_size
        self.window_step = windows.output_steps * windows.stride
        # Every lead an entry can reach must still leave a full rollout window.
        self.num_seeds = len(windows) - (max(cfg.max_lead_steps) - 1) * self.window_step
        if self.num_seeds < 1:
            raise ValueError(
                f"Training period has {len(windows)} rollout windows, too few for "
                f"replay max_lead_steps={max(cfg.max_lead_steps)}"
            )
        self.plans: list[ReplayBatchPlan] = []

    def max_lead_steps(self, epoch: int) -> int:
        """Lead cap in force during ``epoch`` (epochs count from 1)."""
        stage = sum(epoch >= transition for transition in self.cfg.max_lead_transition)
        return self.cfg.max_lead_steps[stage]

    def set_epoch(self, epoch: int) -> None:
        max_lead_steps = self.max_lead_steps(epoch)
        logger.info(f"Replay epoch {epoch}: max_lead_steps={max_lead_steps}")
        self.plans = self.buffer.plan(
            num_batches=self.num_batches,
            batch_size=self.batch_size,
            num_seeds=self.num_seeds,
            window_step=self.window_step,
            max_lead_steps=max_lead_steps,
            refresh_every_n_batches=self.cfg.refresh_every_n_batches,
        )

    def __iter__(self) -> Iterator[list[int]]:
        return (list(plan.window_indices) for plan in self.plans)

    def __len__(self) -> int:
        return self.num_batches


def train_replay_batch(
    model: torch.nn.Module,
    batch: ModelBatch,
    buffer: ReplayBuffer,
    plan: ReplayBatchPlan,
    loss_fn: Callable,
) -> TrainBatchOutput:
    """Train one connected rollout from replay states and update the buffer.

    The loss is the same per-step sum as ``stepper.train_batch``; gradients flow
    through every step unless the model's ``gradient_detach_interval`` cuts them.
    """
    replay_batch = buffer.initial_batch(plan, batch)
    outputs: Sequence[Prognostic] = model(replay_batch)
    loss_per_channel = loss_fn(outputs[0], replay_batch.get_label(0), ctx=batch.ctx)
    for step in range(1, len(outputs)):
        loss_per_channel = loss_per_channel + loss_fn(
            outputs[step], replay_batch.get_label(step), ctx=batch.ctx
        )
    prognostic, _ = replay_batch.get_initial_input()
    num_out = outputs[0].shape[1]
    # The state the model itself would feed its next step during a rollout.
    buffer.commit(plan, torch.cat((prognostic[:, num_out:], outputs[0]), dim=1))
    return TrainBatchOutput(torch.mean(loss_per_channel), loss_per_channel)
