# SPDX-FileCopyrightText: 2026 Samudra Authors
#
# SPDX-License-Identifier: Apache-2.0

"""Objectives: what training minimizes, given an emulator and a batch."""

import dataclasses
import inspect
from typing import Any, ClassVar, Protocol, runtime_checkable

import torch

from samudra.curriculum import TrainStage
from samudra.datasets import ModelBatch, TrainBatch
from samudra.emulator import Emulator
from samudra.utils.loss import DynamicLoss, LossFnWithContext
from samudra.utils.train_progress import TrainBatchProgress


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


class Objective[B: TrainBatch](Protocol):
    """Turns an emulator and a batch of type ``B`` into a loss to minimize.

    ``B`` is the batch type the objective reads: a ``ModelBatch``, as the
    library's data yields, or a data loader's own ``TrainBatch``. A type
    checker infers it from the annotation of ``loss``'s ``batch``, and accepts
    a trainer only if the objective and the data agree on it. An unannotated
    ``loss``, or a bare ``Objective``, reads as ``Any`` and pairs with any
    data unchecked.

    ``window`` tells the data side what each sample must hold during a stage
    of the curriculum (a rollout ``length``, and whatever else a stage
    carries); the trainer rebuilds its data loaders when the stage changes. The trainer calls ``loss`` inside DDP's
    forward, so gradients synchronize across ranks however the objective calls
    the emulator.

    Beyond these two methods, an objective can implement optional protocols,
    each for one more thing it does:

    - :class:`ReportsMetrics`: it reports named scalar metrics, and
      :class:`Validates`: it reports them in validation too;
    - :class:`UpdatesAfterBatch`: it updates state of its own after each
      training batch;
    - :class:`KeepsState`: checkpoints save and restore its state.

    The trainer checks which of them an objective implements once, when it is
    built, so a hook with the wrong signature fails there rather than partway
    through a run.
    """

    def window(self, stage: TrainStage) -> Window: ...

    def loss(self, emulator: Emulator, batch: B) -> TrainBatchOutput: ...


@runtime_checkable
class ReportsMetrics(Protocol):
    """An objective that reports named scalar metrics.

    ``metric_names`` is a tuple of names without ``/``, and ``loss`` returns a
    0-d tensor for every one of them on every batch, in
    ``TrainBatchOutput.metrics``. A missing, undeclared or non-scalar metric
    is an error. Like the loss, a metric is averaged over ranks and then over
    batches, and logged as ``train/batch/<name>`` and, over the epoch, as
    ``train/mean/<name>``. Declare it as a plain class attribute,
    ``metric_names = ("skill",)``: the protocol reads it as a property, so a
    type checker accepts the narrower tuple type. The trainer checks the
    declaration once, when it is built.

    Return each metric as a tensor already on the training device, built from
    tensors there (``loss.new_tensor(c)``, ``loss.detach().neg()``), or as a
    CPU tensor, which the trainer moves after the step. Building one with
    ``torch.tensor(x, device="cuda")`` inside ``loss`` copies from the host
    mid-step, which stalls the GPU's queue: on a 1° model that cost about 2 ms
    a step, 1.5%.
    """

    @property
    def metric_names(self) -> tuple[str, ...]: ...


@runtime_checkable
class Validates[B: TrainBatch](ReportsMetrics, Protocol):
    """An objective that also reports its metrics in validation.

    The one-step validation calls ``validate`` for each validation batch,
    under the evaluation weights and without gradients, alongside the one-step
    loss and RMSE. It returns the objective's ``metric_names``, each as a 0-d
    tensor, which are averaged over batches and ranks and logged as
    ``val/<name>``. It returns the names it declares as a
    :class:`ReportsMetrics`, so an objective can't validate metrics it
    doesn't declare.

    ``B`` is the batch type, as in :class:`Objective`. The library's
    ``Validation`` callback reads ``ModelBatch``es; a run on a batch type of
    its own validates with a callback of its own.
    """

    def validate(self, emulator: Emulator, batch: B) -> dict[str, torch.Tensor]: ...


@runtime_checkable
class UpdatesAfterBatch[B: TrainBatch](Protocol):
    """An objective that updates state of its own after each training batch.

    The trainer calls ``after_batch`` after every batch, on every rank: after
    the batch's backward pass, after the optimizer step if one was due, and
    after the callbacks' ``on_batch_end``. It gets the emulator, the batch
    (of type ``B``, as in :class:`Objective`), what ``loss`` returned for it,
    and the batch's :class:`~samudra.utils.train_progress.TrainBatchProgress`,
    the same one callbacks get. ``progress.optimizer_stepped`` says whether
    the optimizer stepped after this batch: with gradient accumulation it
    steps only after every few batches, so an update that should follow each
    optimizer step, such as a teacher network's moving average, checks it.

    ``Rollout`` uses it to re-estimate a dynamic loss's channel weights; a
    subclass that overrides ``after_batch`` calls ``super().after_batch``.
    """

    def after_batch(
        self,
        emulator: Emulator,
        batch: B,
        output: TrainBatchOutput,
        progress: TrainBatchProgress,
    ) -> None: ...


@runtime_checkable
class KeepsState(Protocol):
    """An objective whose state checkpoints save and restore.

    ``checkpoint_state`` returns the state, or ``None`` when there is none
    (``Rollout`` has state only when its loss does); ``load_checkpoint_state``
    restores it from what ``checkpoint_state`` returned, or from ``None`` when
    the checkpoint saved none. An objective that needs its state can raise
    there.

    The names differ from ``torch.nn.Module``'s ``state_dict``, so an
    objective that is a module doesn't keep state by accident. A module's
    trainable parameters are trained with the emulator's, so an objective
    module that has trainable parameters of its own must implement this
    protocol to save them; the trainer refuses one that doesn't when it is
    built.

    The state must be the same on every rank, as the dynamic loss's weights
    are (they are averaged over ranks): checkpoints save the main process's.
    State that differs between ranks, such as a replay buffer, would need a
    protocol of its own, saved to a file per rank; it can be added alongside
    this one.
    """

    def checkpoint_state(self) -> dict[str, Any] | None: ...

    def load_checkpoint_state(self, state: dict[str, Any] | None) -> None: ...


def _check_hook(objective: object, name: str, params: str, count: int) -> None:
    """Fail unless ``objective.name`` can be called with ``count`` positional
    arguments, described by ``params``.
    """
    hook = getattr(objective, name)
    try:
        inspect.signature(hook).bind(*([None] * count))
    except (TypeError, ValueError) as error:
        raise TypeError(
            f"{type(objective).__name__}.{name} must take ({params}): {error}"
        ) from None


def after_batch_hook[B: TrainBatch](
    objective: Objective[B],
) -> UpdatesAfterBatch[B] | None:
    """``objective``, if it updates state after each batch, checked; else ``None``."""
    if not isinstance(objective, UpdatesAfterBatch):
        return None
    _check_hook(objective, "after_batch", "emulator, batch, output, progress", 4)
    return objective


def state_hook(objective: object, emulator: torch.nn.Module) -> KeepsState | None:
    """``objective``, if it keeps state for checkpoints, checked; else ``None``.

    An objective that defines one of the two state methods but not the other,
    or that is a module with trainable parameters besides ``emulator``'s but
    keeps no state, is an error, since a checkpoint would silently leave its
    state out.
    """
    names = ("checkpoint_state", "load_checkpoint_state")
    if (defined := [n for n in names if hasattr(objective, n)]) and len(
        defined
    ) != len(names):
        raise TypeError(
            f"{type(objective).__name__} defines {defined[0]} but not the other "
            f"of {names}; a checkpoint needs both"
        )
    if isinstance(objective, KeepsState):
        _check_hook(objective, "checkpoint_state", "", 0)
        _check_hook(objective, "load_checkpoint_state", "state", 1)
        return objective
    saved = {id(p) for p in emulator.parameters()}
    if isinstance(objective, torch.nn.Module) and any(
        p.requires_grad and id(p) not in saved for p in objective.parameters()
    ):
        raise TypeError(
            f"{type(objective).__name__} is a module with trainable parameters, "
            "which training updates, but checkpoints wouldn't save them: "
            "implement KeepsState (checkpoint_state and load_checkpoint_state)"
        )
    return None


class Rollout:
    """Roll the emulator out over the batch, summing the per-step losses.

    Each step's prediction becomes the next step's input, and each step
    passes the batch's inputs for it (``RolloutStep.inputs``) to the emulator.
    ``detach_every`` cuts the gradient through the rollout state every that
    many steps (0 never does).
    Losses compare ``emulator.loss_coordinates``, so with an ``Increments``
    target they compare increments.

    A ``DynamicLoss`` re-estimates its channel weights after every batch, in
    ``after_batch``: from this batch's loss when ``delayed_loss_estimate`` is
    set, and otherwise from a fresh one-step prediction. Its weights are the
    rollout's state, which checkpoints keep. A subclass that overrides
    ``after_batch`` calls ``super().after_batch`` to keep the update.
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
        self,
        emulator: Emulator,
        batch: ModelBatch,
        output: TrainBatchOutput,
        progress: TrainBatchProgress,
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

    def checkpoint_state(self) -> dict[str, Any] | None:
        """The loss's state, such as a ``DynamicLoss``'s channel weights."""
        if (state_dict := getattr(self.loss_fn, "state_dict", None)) is None:
            return None
        return state_dict()

    def load_checkpoint_state(self, state: dict[str, Any] | None) -> None:
        if (load_state_dict := getattr(self.loss_fn, "load_state_dict", None)) is None:
            return
        if state is None:
            raise ValueError(
                f"Expected to load loss state for {self.loss_fn} but no state "
                "found in checkpoint"
            )
        load_state_dict(state)


class ObjectiveLoss[B: TrainBatch](torch.nn.Module):
    """An objective's loss as a module's forward, for DDP to wrap.

    DDP synchronizes gradients only for work done inside its own forward, so
    the trainer gives it this module rather than the emulator.
    """

    def __init__(self, emulator: Emulator, objective: Objective[B]) -> None:
        super().__init__()
        self.emulator = emulator
        self.objective = objective

    def forward(self, batch: B) -> TrainBatchOutput:
        return self.objective.loss(self.emulator, batch)
