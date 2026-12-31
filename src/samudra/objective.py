# SPDX-FileCopyrightText: 2026 Samudra Authors
#
# SPDX-License-Identifier: Apache-2.0

"""Objectives: what training minimizes, given an emulator and a batch."""

import dataclasses
from typing import Any, ClassVar, Protocol, runtime_checkable

import torch

from samudra.curriculum import TrainStage
from samudra.datasets import ModelBatch, TrainBatch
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

    An objective with state of its own may also define
    ``after_batch(emulator, batch, output)``, which the trainer calls after
    every micro-batch's backward pass to update that state, and
    ``state_dict()`` and ``load_state_dict(state)``, through which checkpoints
    save and restore it. Objectives with no state leave all three out.

    An objective that reports metrics implements :class:`ReportsMetrics`, and
    one that also reports them in validation implements :class:`Validates`.
    One that decides whether to apply each optimizer update, and clips the
    gradients its own way first, implements :class:`GatesUpdates`.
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
class Validates(ReportsMetrics, Protocol):
    """An objective that also reports its metrics in validation.

    The one-step validation calls ``validate`` for each validation batch,
    under the evaluation weights and without gradients, alongside the one-step
    loss and RMSE. It returns the objective's ``metric_names``, each as a 0-d
    tensor, which are averaged over batches and ranks and logged as
    ``val/<name>``. It returns the names it declares as a
    :class:`ReportsMetrics`, so an objective can't validate metrics it
    doesn't declare.
    """

    def validate(
        self, emulator: Emulator, batch: ModelBatch
    ) -> dict[str, torch.Tensor]: ...


@runtime_checkable
class GatesUpdates(Protocol):
    """An objective that decides whether to apply each optimizer update.

    An *update* is one optimizer step: the trainer runs forward and backward
    on ``gradient_accumulation_steps`` micro-batches, summing their gradients,
    then applies them. Under DDP the last backward also averages the gradients
    across ranks. ``before_update`` runs at that point, before the trainer's
    own norm clip (``grad_clip``) and ``optimizer.step()``. It may change the
    parameters' ``.grad`` in place (to clip each parameter group to its own
    norm, say) and returns whether to apply the update, as a ``bool``.

    When it returns ``False``, the trainer drops the gradients and leaves
    the weights, the optimizer's state, the EMA and the count of updates as
    they were; the batch reports ``update == "skipped"``. A schedule that
    steps per update still steps, so the learning rate follows the data
    seen, as one that steps per epoch does. The gate runs before the norm
    clip, so it can skip gradients that aren't finite; an applied update
    with non-finite gradients stops training, with or without the clip. To
    clip only its own way, pass ``grad_clip=None`` to the trainer.

    Every rank must return the same answer. The gradients are already
    averaged, but anything else a rule reads, such as the loss, is the rank's
    own: reduce it across ranks first (``all_reduce_mean`` in
    ``samudra.utils.distributed``). On several ranks the trainer compares the
    answers, with one all-reduce per update, and raises on every rank if they
    differ or if one isn't a ``bool``.

    The loss of each micro-batch reaches the objective in its own ``loss``,
    so a rule that reads it records it there, detached. ``after_batch`` runs
    after every micro-batch, whether or not its update is applied: for the
    update's last micro-batch it runs after ``before_update``, and for the
    others before it. State it updates there, such as a dynamic loss's
    channel weights, sees a skipped spike too, unless the objective guards
    it, for example by updating it only after an applied update. Running
    statistics, such as a loss average that a spike is measured against,
    belong in the objective's ``state_dict`` and ``load_state_dict``, which
    checkpoints save and restore, so a resumed run picks up where it
    stopped.
    """

    def before_update(
        self, emulator: Emulator, optimizer: torch.optim.Optimizer
    ) -> bool: ...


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
