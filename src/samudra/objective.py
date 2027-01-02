# SPDX-FileCopyrightText: 2026 Samudra Authors
#
# SPDX-License-Identifier: Apache-2.0

"""Objectives: what training minimizes, given an emulator and a batch."""

import dataclasses
from typing import Any, ClassVar, Protocol, runtime_checkable

import torch
from typing_extensions import TypeVar

from samudra.curriculum import Curriculum, TrainStage
from samudra.datasets import ModelBatch, TrainBatch
from samudra.emulator import Emulator
from samudra.utils.loss import DynamicLoss, LossFnWithContext
from samudra.utils.train_progress import TrainBatchProgress

__all__ = [
    "Objective",
    "ObjectiveSpec",
    "reports_loss_per_channel",
    "ReportsMetrics",
    "Rollout",
    "TrainBatchOutput",
    "Validates",
    "Window",
]


@dataclasses.dataclass(frozen=True, kw_only=True)
class ObjectiveSpec:
    """What an objective is built for, besides its loss and data: the run's
    curriculum and seed.

    An objective config's ``build(loss, data, spec)`` receives one, so it can
    check its settings against every stage's rollout length
    (``spec.curriculum.stages``) before training starts, rather than at the
    first ``window(stage)`` that can't meet them, and seed randomness of its
    own from the run's ``seed``. The curriculum holds every configured stage,
    including any that start after the run's last epoch. Every rank gets the
    same spec.

    Read its fields by name. It gains fields as objectives need more of the
    run, and every field added later has a default, so code that reads the
    fields it needs, or builds a spec by hand, keeps working.
    """

    curriculum: Curriculum
    seed: int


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
    #: The inputs the rollout's start needs once per window, by name; the
    #: trainer adds the emulator's (``Emulator.start_inputs``).
    start_inputs: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.steps < 1:
            raise ValueError(f"a window needs at least one step, got {self.steps}")


# The batch an objective reads, and the emulator it needs. An objective that
# needs more of an emulator than ``Emulator`` gives (a learned initializer's
# own method, say) names its emulator type; most need only ``Emulator``.
B = TypeVar("B", bound=TrainBatch, contravariant=True)
E = TypeVar("E", bound=Emulator, default=Emulator, contravariant=True)
ValidationBatch = TypeVar(
    "ValidationBatch", bound=TrainBatch, default=ModelBatch, contravariant=True
)


class Objective(Protocol[B, E]):
    """Turns an emulator of type ``E`` and a batch of type ``B`` into a loss
    to minimize.

    ``B`` is the batch type the objective reads: a ``ModelBatch``, as the
    library's data yields, or a data loader's own ``TrainBatch``. A type
    checker infers it from the annotation of ``loss``'s ``batch``, and accepts
    a trainer only if the objective and the data agree on it. An unannotated
    ``loss``, or a bare ``Objective``, reads as ``Any`` and pairs with any
    data unchecked.

    ``E`` is the emulator type the objective needs, ``Emulator`` unless given:
    ``Objective[ModelBatch]`` reads any emulator. An objective that calls a
    method of its own emulator class annotates ``loss``'s ``emulator`` with
    that class, and a type checker then accepts a trainer only if its emulator
    is one.

    ``window`` tells the data side what each sample must hold during a stage
    of the curriculum (a rollout ``length``, and whatever else a stage
    carries); the trainer rebuilds its data loaders when the stage changes. The trainer calls ``loss`` inside DDP's
    forward, so gradients synchronize across ranks however the objective calls
    the emulator.

    An objective with state of its own may also define
    ``after_batch(emulator, batch, output, progress)``, which the trainer calls
    after every micro-batch's backward pass, and after the callbacks'
    ``on_batch_end``, to update that state; and ``state_dict()`` and
    ``load_state_dict(state)``, through which checkpoints save and restore it.
    The state must be tensors and plain values (dicts, lists, tuples, strings,
    numbers, booleans, None), because checkpoints load without unpickling
    code; the trainer checks it at each save, so a run that couldn't resume
    fails at its first checkpoint.
    Objectives with no state leave all three out. ``progress`` is the
    :class:`~samudra.utils.train_progress.TrainBatchProgress` that callbacks
    get as ``BatchEnd.progress``: its ``epoch``, and whether the optimizer
    stepped after this micro-batch (``optimizer_stepped``), so state that
    should change once per update, under gradient accumulation too, can.
    When it did, the update has already happened: the emulator holds the new
    weights (a teacher copies those), the gradients are zeroed, and a
    schedule that steps per update has stepped.

    An objective that reports metrics implements :class:`ReportsMetrics`, and
    one that also reports them in validation implements :class:`Validates`.
    One whose loss breaks down by channel sets
    ``reports_loss_per_channel = True`` (see :func:`reports_loss_per_channel`).
    """

    def window(self, stage: TrainStage) -> Window: ...

    def loss(self, emulator: E, batch: B) -> TrainBatchOutput: ...


@runtime_checkable
class ReportsMetrics(Protocol):
    """An objective that reports named scalar metrics.

    ``metric_names`` is a tuple of names without ``/``, and ``loss`` returns a
    0-d tensor for every one of them on every batch, in
    ``TrainBatchOutput.metrics``, except those also named in an optional
    ``optional_metric_names``, which a batch reports only when it has them (a
    reconstruction term that only some sources' batches have, say). A missing
    required, undeclared or non-scalar metric is an error. A metric is
    averaged over the batches, on every rank, that reported it, and logged as
    ``train/batch/<name>`` and, over the epoch, as ``train/mean/<name>``; one
    that no batch reported isn't logged. Declare it as a plain class attribute,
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
class Validates(ReportsMetrics, Protocol[ValidationBatch, E]):
    """An objective that also reports its metrics in validation.

    ``validate`` reads a validation batch of type ``ValidationBatch``
    (``ModelBatch`` unless given) and an emulator of type ``E`` (``Emulator``
    unless given), as ``Objective`` does, so a validation callback for data of
    one's own can call it too. The one-step validation calls ``validate`` for
    each validation batch,
    under the evaluation weights and without gradients, alongside the one-step
    loss and RMSE. It returns the objective's ``metric_names``, each as a 0-d
    tensor, which are averaged over batches and ranks and logged as
    ``val/<name>``. It returns the names it declares as a
    :class:`ReportsMetrics`, so an objective can't validate metrics it
    doesn't declare.
    """

    def validate(
        self, emulator: E, batch: ValidationBatch
    ) -> dict[str, torch.Tensor]: ...


class Rollout:
    """Roll the emulator out over the batch, summing the per-step losses.

    ``loss`` is the reference recipe for a training rollout, short enough to
    copy into a subclass and edit. It starts from the data's input history,
    steps the emulator under each step's forcing and inputs, compares each
    prediction with the step's label through ``emulator.loss_coordinates``
    (so with an ``Increments`` target it compares increments), feeds the
    prediction to the next step, and sums the per-channel losses over the
    steps. ``docs/concepts/rollout-recipe.md`` walks through it and shows
    variants.

    ``loss_fn(prediction, label, ctx)`` returns one loss per channel.
    ``detach_every`` cuts the gradient through the rollout state every that
    many steps (0 never does).

    A ``DynamicLoss`` re-estimates its channel weights after every batch: from
    this batch's loss when ``delayed_loss_estimate`` is set, and otherwise from
    a fresh one-step prediction.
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
        self.loss_fn = loss_fn
        self.detach_every = detach_every
        self.delayed_loss_estimate = delayed_loss_estimate

    def window(self, stage: TrainStage) -> Window:
        """A rollout of the stage's length needs that many steps of forcing and labels."""
        return Window(steps=stage.length)

    def loss(self, emulator: Emulator, batch: ModelBatch) -> TrainBatchOutput:
        state = emulator.start(  # where it starts
            batch[0].prognostic, batch.ctx, **batch.start_inputs
        )
        loss_per_channel = torch.zeros(())
        for index, step in enumerate(batch.steps):
            if index > 0 and self.detach_every > 0 and index % self.detach_every == 0:
                state = state.detach()  # where gradients flow
            prediction, next_state = emulator.step(  # what drives each step
                state, step.forcing, batch.ctx, **step.inputs
            )
            loss_per_channel = loss_per_channel + self.loss_fn(  # compared with what
                *emulator.loss_coordinates(state, prediction, step.label, batch.ctx)
            )
            state = next_state  # what the next step takes
        return TrainBatchOutput(  # combined
            loss_per_channel.mean(), loss_per_channel=loss_per_channel
        )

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
            # The trainer checks every batch against reports_loss_per_channel.
            assert loss_per_channel is not None, "Rollout reports loss_per_channel"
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
                state = emulator.start(
                    first.prognostic, batch.ctx, **batch.start_inputs
                )
                pred, _ = emulator.step(state, first.forcing, batch.ctx, **first.inputs)
                # Compute the raw (unscaled) per-channel loss via the inner
                # loss function, bypassing DynamicLoss scaling.
                if not isinstance(self.loss_fn, DynamicLoss):
                    raise TypeError(f"Expected loss_fn to be DynamicLoss")
                raw_loss = self.loss_fn.loss_fn(
                    *emulator.loss_coordinates(state, pred, first.label, batch.ctx)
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


class ObjectiveLoss[LossBatch: TrainBatch, LossEmulator: Emulator](torch.nn.Module):
    """An objective's loss as a module's forward, for DDP to wrap.

    DDP synchronizes gradients only for work done inside its own forward, so
    the trainer gives it this module rather than the emulator.
    """

    def __init__(
        self,
        emulator: LossEmulator,
        objective: Objective[LossBatch, LossEmulator],
    ) -> None:
        super().__init__()
        self.emulator = emulator
        self.objective = objective

    def forward(self, batch: LossBatch) -> TrainBatchOutput:
        return self.objective.loss(self.emulator, batch)
