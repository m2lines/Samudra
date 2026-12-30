# SPDX-FileCopyrightText: 2026 Samudra Authors
#
# SPDX-License-Identifier: Apache-2.0

"""Objectives: what training minimizes, given an emulator and a batch."""

import dataclasses
from collections.abc import Mapping, Sequence
from typing import Any, ClassVar, Protocol

import torch

from samudra.curriculum import TrainStage
from samudra.datasets import ModelBatch
from samudra.emulator import Emulator
from samudra.utils.loss import DynamicLoss, LossFnWithContext


@dataclasses.dataclass(frozen=True)
class TrainBatchOutput:
    """What an objective's ``loss`` returns for one batch.

    ``loss`` is the scalar the trainer backpropagates. ``loss_per_channel``
    breaks it down for logging and for the dynamic loss's weights: one value
    per channel, ``output_steps × prognostic channels``, time-major.
    ``metrics`` holds other named scalars to log, such as each term of the
    loss: one 0-d tensor for each of the objective's ``metric_names``.
    """

    loss: torch.Tensor
    loss_per_channel: torch.Tensor
    metrics: dict[str, torch.Tensor] = dataclasses.field(default_factory=dict)


@dataclasses.dataclass(frozen=True)
class Window:
    """What each training sample holds: ``steps`` model calls' forcing, labels
    and other inputs.

    The input history and the steps each call predicts are the emulator's, so
    they aren't part of the window.
    """

    steps: int
    #: The inputs, beyond history and forcing, each step needs, by name; the
    #: trainer adds the emulator's (``Emulator.inputs``).
    inputs: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.steps < 1:
            raise ValueError(f"a window needs at least one step, got {self.steps}")


class Objective(Protocol):
    """Turns an emulator and a batch into a loss to minimize.

    ``window`` tells the data side what each sample must hold during a stage
    of the curriculum (a rollout ``length``, and whatever else a stage
    carries); the trainer rebuilds its data loaders when the stage changes. The trainer calls ``loss`` inside DDP's
    forward, so gradients synchronize across ranks however the objective calls
    the emulator.

    An objective with state of its own may also define
    ``after_batch(emulator, batch, output)``, which the trainer calls after
    every micro-batch's backward pass to update that state, and
    ``state_dict()`` and ``load_state_dict(state)``, through which checkpoints
    save and restore it. Objectives with no state leave all three out.

    An objective that reports metrics declares their names in
    ``metric_names``, a tuple of strings without ``/``, and ``loss`` returns
    a 0-d tensor for every one of them on every batch, in
    ``TrainBatchOutput.metrics``. It may also define ``validate(emulator,
    batch) -> dict[str, Tensor]``, which returns the same names, as 0-d
    tensors, for each validation batch; the one-step validation calls it
    under the evaluation weights and without gradients, alongside the
    one-step loss and RMSE. A missing, undeclared or non-scalar metric is an
    error. Like the loss, a metric is averaged over ranks and then over
    batches, and logged as ``train/batch/<name>``, over the epoch as
    ``train/mean/<name>``, and from ``validate`` as ``val/<name>``. Objectives
    without metrics leave out both.
    """

    def window(self, stage: TrainStage) -> Window: ...

    def loss(self, emulator: Emulator, batch: ModelBatch) -> TrainBatchOutput: ...


def declared_metric_names(objective: object) -> tuple[str, ...]:
    """The ``metric_names`` ``objective`` declares, or none, checked."""
    names = getattr(objective, "metric_names", ())
    if not isinstance(names, tuple) or not all(
        isinstance(name, str) and name and "/" not in name for name in names
    ):
        raise ValueError(
            f"{type(objective).__name__}.metric_names must be a tuple of non-empty "
            f"names without '/', got {names!r}"
        )
    if len(set(names)) != len(names):
        raise ValueError(
            f"{type(objective).__name__}.metric_names repeats a name: {names!r}"
        )
    return names


def stack_metrics(
    names: Sequence[str], metrics: Mapping[str, torch.Tensor]
) -> torch.Tensor:
    """The values of ``names`` in ``metrics``, in that order, as one tensor.

    Every rank stacks the same names in the same order, so one collective
    reduces them all. A name missing from ``metrics``, a key ``names`` doesn't
    declare, or a value that isn't a 0-d tensor is an error.
    """
    if (reported := set(metrics)) != set(names):
        raise ValueError(
            f"An objective must report exactly its metric_names {tuple(names)} "
            f"on every batch; missing {sorted(set(names) - reported)}, "
            f"undeclared {sorted(reported - set(names))}"
        )
    if shaped := {
        name: tuple(metrics[name].shape) for name in names if metrics[name].dim()
    }:
        raise ValueError(f"Metrics must be 0-d tensors, got shapes {shaped}")
    return torch.stack([metrics[name].detach().float() for name in names])


def add_metric_logs(
    logs: dict[str, Any], prefix: str, names: Sequence[str], values: torch.Tensor
) -> None:
    """Add ``values``, stacked in the order of ``names``, to ``logs`` as
    ``<prefix>/<name>``, as floats. A key already in ``logs`` is an error
    rather than overwritten.
    """
    for name, value in zip(names, values.tolist(), strict=True):
        key = f"{prefix}/{name}"
        if key in logs:
            raise ValueError(f"Metric {name!r} would overwrite the log {key!r}")
        logs[key] = value


class Rollout:
    """Roll the emulator out over the batch, summing the per-step losses.

    Each step's prediction becomes the next step's input, and each step
    passes the batch's inputs for it (``RolloutStep.inputs``) to the emulator.
    ``detach_every`` cuts the gradient through the rollout state every that
    many steps (0 never does).
    Losses compare ``emulator.loss_coordinates``, so with an ``Increments``
    target they compare increments.

    A ``DynamicLoss`` re-estimates its channel weights after every batch: from
    this batch's loss when ``delayed_loss_estimate`` is set, and otherwise from
    a fresh one-step prediction.
    """

    metric_names: ClassVar[tuple[str, ...]] = ()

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

    def window(self, stage: TrainStage) -> Window:
        """A rollout of the stage's length needs that many steps of forcing and labels."""
        return Window(steps=stage.length)

    def loss(self, emulator: Emulator, batch: ModelBatch) -> TrainBatchOutput:
        loss_per_channel = torch.tensor(torch.nan)
        state = emulator.start(batch[0].prognostic, batch.ctx)
        for index, step in enumerate(batch.steps):
            if index > 0 and self.detach_every > 0 and index % self.detach_every == 0:
                state = state.detach()

            pred, next_state = emulator.step(
                state, step.forcing, batch.ctx, **step.inputs
            )

            step_loss = self.loss_fn(
                *emulator.loss_coordinates(state.history, pred, step.label),
                batch.ctx,
            )
            loss_per_channel = step_loss if index == 0 else loss_per_channel + step_loss
            state = next_state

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
                first = batch[0]
                pred, _ = emulator.step(
                    emulator.start(first.prognostic, batch.ctx),
                    first.forcing,
                    batch.ctx,
                    **first.inputs,
                )
                # Compute the raw (unscaled) per-channel loss via the inner
                # loss function, bypassing DynamicLoss scaling.
                if not isinstance(self.loss_fn, DynamicLoss):
                    raise TypeError(f"Expected loss_fn to be DynamicLoss")
                raw_loss = self.loss_fn.loss_fn(
                    *emulator.loss_coordinates(first.prognostic, pred, first.label),
                    batch.ctx,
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
