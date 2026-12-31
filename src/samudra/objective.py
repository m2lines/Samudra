# SPDX-FileCopyrightText: 2026 Samudra Authors
#
# SPDX-License-Identifier: Apache-2.0

"""Objectives: what training minimizes, given an emulator and a batch."""

import abc
import dataclasses
from typing import Any, ClassVar, Protocol, final, runtime_checkable

import torch

from samudra.curriculum import TrainStage
from samudra.datasets import ModelBatch, TrainBatch
from samudra.emulator import Emulator
from samudra.utils.loss import DynamicLoss, LossFnWithContext
from samudra.utils.train_progress import TrainBatchProgress


@dataclasses.dataclass(frozen=True)
class TrainBatchOutput:
    """What an objective's ``loss`` returns for one batch.

    ``loss`` is the scalar the trainer backpropagates. The other fields are
    keyword-only. ``metrics`` holds other named scalars to log, such as each
    term of the loss: one 0-d tensor for each of the objective's
    ``metric_names``.

    ``loss_per_channel`` breaks the loss down by prognostic channel, for a
    loss that has channels: ``output_steps × prognostic channels`` values,
    time-major. An objective that sets ``reports_loss_per_channel = True``
    returns it on every batch, and one that doesn't leaves it ``None``, such
    as a loss in a latent space. The trainer averages it over ranks, in
    place, before callbacks and ``after_batch`` read it. See
    :func:`reports_loss_per_channel` for what it unlocks.
    """

    loss: torch.Tensor
    loss_per_channel: torch.Tensor | None = dataclasses.field(
        default=None, kw_only=True
    )
    metrics: dict[str, torch.Tensor] = dataclasses.field(
        default_factory=dict, kw_only=True
    )


def reports_loss_per_channel(objective: object) -> bool:
    """Whether ``objective`` breaks its loss down by channel.

    An objective says so with a class attribute,
    ``reports_loss_per_channel = True``, and then returns
    ``TrainBatchOutput.loss_per_channel`` on every batch; without it, it
    returns none. ``Rollout`` sets it. The trainer reads it once, when it is
    built, so every rank runs the same collectives, and raises on a batch that
    disagrees. The parts that read per-channel losses need it, and refuse to
    start a fit without it: ``PerChannelLoss``, which logs them by channel,
    depth and variable, and ``LossScales``, which logs the dynamic loss's
    channel weights.
    """
    value = getattr(objective, "reports_loss_per_channel", False)
    if not isinstance(value, bool):
        raise TypeError(
            f"{type(objective).__name__}.reports_loss_per_channel must be a bool, "
            f"got {value!r}"
        )
    return value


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

    These two methods are all an objective needs. One that reports named
    metrics declares them (:class:`ReportsMetrics`, and :class:`Validates` to
    report them in validation too), and one whose loss breaks down by channel
    sets ``reports_loss_per_channel = True`` (see
    :func:`reports_loss_per_channel`). One with state of its own, or that acts
    after each batch, subclasses :class:`ObjectiveModule`, whose hooks do
    nothing until overridden and whose state checkpoints keep.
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


@dataclasses.dataclass(frozen=True)
class BatchEnd[B: TrainBatch]:
    """A training batch, once its gradients are accumulated.

    ``batch`` is what the trainer's loader yielded: a ``ModelBatch`` with the
    library's data, or a loader's own ``TrainBatch``. ``output`` is what the
    objective's ``loss`` returned for it. ``logs`` holds the batch's metrics,
    averaged across ranks, as they are sent to W&B. ``progress`` says how much
    data the batch held, how long it took and whether the optimizer stepped
    after it. Callbacks (``Callback.on_batch_end``) and objectives
    (``ObjectiveModule.after_batch``) receive the same one; a field added later
    reaches both without changing a signature.
    """

    batch: B
    output: TrainBatchOutput
    progress: TrainBatchProgress
    logs: dict[str, Any]


class ObjectiveModule[B: TrainBatch](torch.nn.Module, abc.ABC):
    """A base for an objective with state of its own or work after each batch.

    It is an ``nn.Module``, so what it holds is saved the PyTorch way: its
    parameters and buffers (a learned loss weight, a teacher network, a
    counter kept as a buffer) are in its ``state_dict``, which checkpoints
    save and restore, and anything that isn't a tensor goes through
    ``get_extra_state`` and ``set_extra_state``. Its trainable parameters are
    trained with the emulator's. It doesn't hold the emulator: it receives it
    as an argument, and the trainer refuses one that shares the emulator's
    parameters or buffers.

    ``after_batch`` runs after every training batch, on every rank, after the
    callbacks' ``on_batch_end``, with the same :class:`BatchEnd`. It does
    nothing unless overridden. ``end.progress.optimizer_stepped`` says whether
    the optimizer stepped after the batch: with gradient accumulation it steps
    only every few batches, so an update that should follow each optimizer
    step, such as a teacher network's moving average, checks it.

    An objective that is an ``nn.Module`` must subclass this, so that its state
    is never left out of a checkpoint by accident.
    """

    metric_names: ClassVar[tuple[str, ...]] = ()
    reports_loss_per_channel: ClassVar[bool] = False

    @abc.abstractmethod
    def window(self, stage: TrainStage) -> Window: ...

    @abc.abstractmethod
    def loss(self, emulator: Emulator, batch: B) -> TrainBatchOutput: ...

    def after_batch(self, emulator: Emulator, end: BatchEnd[B]) -> None:
        """Act after a training batch; does nothing unless overridden."""


# Methods an objective defined under the contract before ObjectiveModule.
_OLD_HOOKS = ("after_batch", "state_dict", "load_state_dict")


def objective_module[B: TrainBatch](
    objective: Objective[B], emulator: torch.nn.Module
) -> ObjectiveModule[B] | None:
    """``objective`` if it is an :class:`ObjectiveModule`, checked; else ``None``.

    Raises if an objective is an ``nn.Module`` without subclassing
    ``ObjectiveModule``, since its state would be left out of checkpoints;
    if one that isn't defines ``after_batch``, ``state_dict`` or
    ``load_state_dict``, which the trainer would never call; or if an
    objective module shares a parameter or buffer with ``emulator``.
    """
    name = type(objective).__name__
    if isinstance(objective, ObjectiveModule):
        emulator_tensors = {id(t) for t in emulator.state_dict(keep_vars=True).values()}
        shared = [
            key
            for key, tensor in objective.state_dict(keep_vars=True).items()
            if id(tensor) in emulator_tensors
        ]
        if shared:
            raise TypeError(
                f"{name} holds the emulator's {shared[0]!r}: an objective receives "
                "the emulator as an argument rather than holding it, so that "
                "checkpoints save each once"
            )
        return objective
    if isinstance(objective, torch.nn.Module):
        raise TypeError(
            f"{name} is an nn.Module: subclass samudra.ObjectiveModule, so that "
            "checkpoints save its state"
        )
    if old := [hook for hook in _OLD_HOOKS if hasattr(objective, hook)]:
        raise TypeError(
            f"{name} defines {old[0]}, which the trainer doesn't call: subclass "
            "samudra.ObjectiveModule, override after_batch(emulator, end), and keep "
            "state in its parameters and buffers, or get_extra_state"
        )
    return None


class Rollout(ObjectiveModule[ModelBatch]):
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
    rollout's extra state, which checkpoints keep. ``after_batch`` is final,
    so a subclass can't drop the update; a variant that needs to act after
    each batch too is an ``ObjectiveModule`` that holds a ``Rollout`` and
    calls its ``after_batch``.
    """

    metric_names: ClassVar[tuple[str, ...]] = ()
    reports_loss_per_channel: ClassVar[bool] = True

    def __init__(
        self,
        loss_fn: LossFnWithContext,
        *,
        detach_every: int = 0,
        delayed_loss_estimate: bool = False,
    ) -> None:
        if detach_every < 0:
            raise ValueError(f"detach_every must be >= 0, got {detach_every}")
        super().__init__()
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

        return TrainBatchOutput(
            torch.mean(loss_per_channel), loss_per_channel=loss_per_channel
        )

    @final
    def after_batch(self, emulator: Emulator, end: BatchEnd[ModelBatch]) -> None:
        if not isinstance(self.loss_fn, DynamicLoss):
            return
        batch, output, update = end.batch, end.output, self.loss_fn.update

        if self.delayed_loss_estimate:
            # Use the already-computed per-channel loss from the training
            # rollout to update DynamicLoss scales, avoiding a second forward
            # pass.  This introduces a delayed estimate but is more efficient.
            loss_per_channel = output.loss_per_channel
            # The trainer checks every batch against reports_loss_per_channel.
            assert loss_per_channel is not None, "Rollout reports loss_per_channel"
            # Undo the dynamic scaling to recover the raw per-channel loss.
            per_channel_scale = self.loss_fn.loss_scale_per_channel()
            raw_loss = (
                loss_per_channel.detach().reshape(-1, per_channel_scale.shape[0])
                / per_channel_scale
            ).reshape(-1)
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
                raw_loss = self.loss_fn.loss_fn(
                    *emulator.loss_coordinates(first.prognostic, pred, first.label),
                    batch.ctx,
                )
            update(raw_loss)

    def get_extra_state(self) -> dict[str, Any] | None:
        """A ``DynamicLoss``'s channel weights, or ``None`` for another loss."""
        if isinstance(self.loss_fn, DynamicLoss):
            return self.loss_fn.state_dict()
        return None

    def set_extra_state(self, state: dict[str, Any] | None) -> None:
        if isinstance(self.loss_fn, DynamicLoss):
            if state is None:
                raise ValueError(
                    "This checkpoint holds no dynamic loss weights, but this "
                    "rollout's loss is a DynamicLoss"
                )
            self.loss_fn.load_state_dict(state)
        elif state is not None:
            raise ValueError(
                "This checkpoint holds dynamic loss weights, but this rollout's "
                f"loss is a {type(self.loss_fn).__name__}"
            )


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
