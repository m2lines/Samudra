# SPDX-FileCopyrightText: 2026 Samudra Authors
#
# SPDX-License-Identifier: Apache-2.0

"""Objectives: what training minimizes, given an emulator and a batch."""

import dataclasses
from typing import Any, Protocol

import torch

from samudra.datasets import ModelBatch
from samudra.emulator import Emulator
from samudra.utils.loss import DynamicLoss, LossFnWithContext


@dataclasses.dataclass(frozen=True)
class TrainBatchOutput:
    """What an objective's ``loss`` returns for one batch.

    ``loss`` is the scalar the trainer backpropagates. ``loss_per_channel``
    breaks it down for logging and for the dynamic loss's weights: one value
    per channel, ``output_steps × prognostic channels``, time-major.
    """

    loss: torch.Tensor
    loss_per_channel: torch.Tensor


@dataclasses.dataclass(frozen=True)
class Window:
    """What each training sample holds: ``steps`` model calls' forcing and labels.

    The input history and the steps each call predicts are the emulator's, so
    they aren't part of the window.
    """

    steps: int

    def __post_init__(self) -> None:
        if self.steps < 1:
            raise ValueError(f"a window needs at least one step, got {self.steps}")


class Objective(Protocol):
    """Turns an emulator and a batch into a loss to minimize.

    ``window`` tells the data side what each sample must hold when the
    curriculum asks for rollouts of ``length``; the trainer rebuilds its data
    loaders when the stage changes. The trainer calls ``loss`` inside DDP's
    forward, so gradients synchronize across ranks however the objective calls
    the emulator. ``after_batch`` runs after every micro-batch's backward pass,
    to update the objective's own state, which checkpoints save through
    ``state_dict`` and restore through ``load_state_dict``.
    """

    def window(self, length: int) -> Window: ...

    def loss(self, emulator: Emulator, batch: ModelBatch) -> TrainBatchOutput: ...

    def after_batch(
        self, emulator: Emulator, batch: ModelBatch, output: TrainBatchOutput
    ) -> None: ...

    def state_dict(self) -> dict[str, Any] | None:
        """The state a resumed run needs, or None if the objective has none."""
        ...

    def load_state_dict(self, state: dict[str, Any] | None) -> None:
        """Restore what ``state_dict`` returned; None if a checkpoint had none."""
        ...


class Rollout:
    """Roll the emulator out over the batch, summing the per-step losses.

    Each step's prediction becomes the next step's input. ``detach_every``
    cuts the gradient through the input every that many steps (0 never does).
    Losses compare ``emulator.loss_coordinates``, so with a residual head they
    compare increments.

    A ``DynamicLoss`` re-estimates its channel weights after every batch: from
    this batch's loss when ``delayed_loss_estimate`` is set, and otherwise from
    a fresh one-step prediction.
    """

    def __init__(
        self,
        loss_fn: LossFnWithContext,
        *,
        detach_every: int = 0,
        delayed_loss_estimate: bool = False,
    ) -> None:
        if detach_every < 0:
            raise ValueError(f"detach_every must be >= 0, got {detach_every}")
        self.loss_fn = loss_fn
        self.detach_every = detach_every
        self.delayed_loss_estimate = delayed_loss_estimate

    def window(self, length: int) -> Window:
        """A rollout of ``length`` needs that many steps of forcing and labels."""
        return Window(steps=length)

    def loss(self, emulator: Emulator, batch: ModelBatch) -> TrainBatchOutput:
        loss_per_channel = torch.tensor(torch.nan)
        prog_tensor, _ = batch.get_initial_input()
        for step in range(len(batch)):
            _, boundary_tensor = batch.get_input(step)
            if step > 0:
                if self.detach_every > 0 and step % self.detach_every == 0:
                    prog_tensor = prog_tensor.detach()

            pred = emulator.step(prog_tensor, boundary_tensor, batch.ctx)

            step_loss = self.loss_fn(
                *emulator.loss_coordinates(prog_tensor, pred, batch.get_label(step)),
                ctx=batch.ctx,
            )
            loss_per_channel = step_loss if step == 0 else loss_per_channel + step_loss

            prog_tensor = emulator.advance_history(prog_tensor, pred)

        return TrainBatchOutput(torch.mean(loss_per_channel), loss_per_channel)

    def after_batch(
        self, emulator: Emulator, batch: ModelBatch, output: TrainBatchOutput
    ) -> None:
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
                prog_input, boundary_input, label = batch[0]
                pred = emulator.step(prog_input, boundary_input, batch.ctx)
                # Compute the raw (unscaled) per-channel loss via the inner
                # loss function, bypassing DynamicLoss scaling.
                if not isinstance(self.loss_fn, DynamicLoss):
                    raise TypeError(f"Expected loss_fn to be DynamicLoss")
                raw_loss = self.loss_fn.loss_fn(
                    *emulator.loss_coordinates(prog_input, pred, label),
                    ctx=batch.ctx,
                )
            update(raw_loss)

    def state_dict(self) -> dict[str, Any] | None:
        """The loss's state, such as a ``DynamicLoss``'s channel weights."""
        if (state_dict := getattr(self.loss_fn, "state_dict", None)) is None:
            return None
        return state_dict()

    def load_state_dict(self, state: dict[str, Any] | None) -> None:
        if (load_state_dict := getattr(self.loss_fn, "load_state_dict", None)) is None:
            return
        if state is None:
            raise ValueError(
                f"Expected to load loss state for {self.loss_fn} but no state "
                "found in checkpoint"
            )
        load_state_dict(state)


class ObjectiveLoss(torch.nn.Module):
    """An objective's loss as a module's forward, for DDP to wrap.

    DDP synchronizes gradients only for work done inside its own forward, so
    the trainer gives it this module rather than the emulator.
    """

    def __init__(self, emulator: Emulator, objective: Objective) -> None:
        super().__init__()
        self.emulator = emulator
        self.objective = objective

    def forward(self, batch: ModelBatch) -> TrainBatchOutput:
        return self.objective.loss(self.emulator, batch)
