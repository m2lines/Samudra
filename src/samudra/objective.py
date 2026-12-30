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

#: The metric that holds a loss broken down by channel: one value per channel,
#: ``output_steps × prognostic channels``, time-major, summed over the rollout's
#: steps. The trainer logs it by channel, depth and variable, and the dynamic
#: loss reads it.
LOSS_PER_CHANNEL = "loss_per_channel"


@dataclasses.dataclass(frozen=True)
class TrainBatchOutput:
    """What an objective's ``loss`` returns for one batch.

    ``loss`` is the scalar the trainer backpropagates. ``metrics`` holds named
    tensors to log, such as each term of the loss, and
    ``"loss_per_channel"`` (``LOSS_PER_CHANNEL``), the loss broken down by
    channel. Every key must be one of the objective's ``metric_names``; a
    declared name may be left out of a batch that has no value for it.
    """

    loss: torch.Tensor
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
    ``metric_names``, a tuple of strings without ``/``. ``loss`` puts values
    for them in ``TrainBatchOutput.metrics``. It may also define
    ``validate(emulator, batch) -> dict[str, Tensor]``, which the one-step
    validation calls on each validation batch, under the evaluation weights
    and without gradients, alongside the one-step loss and RMSE. Either may
    leave out a name it has no value for. Every rank reduces the declared names
    in the same order (see ``MetricReducer``): a value is the sum over batches
    and ranks, elementwise, divided by how many there were, and a name with no
    values is left out. The trainer logs a scalar metric as
    ``train/batch/<name>``, over the epoch as ``train/mean/<name>``, and from
    ``validate`` as ``val/<name>``; it logs ``loss_per_channel`` by channel,
    depth and variable, and other metrics with more than one value not at all.
    A metric keeps its number of values for the whole run. Objectives without
    metrics leave out both.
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


def pack_metrics(
    names: Sequence[str],
    sizes: Mapping[str, int],
    sums: Mapping[str, torch.Tensor],
    counts: Mapping[str, int],
    device: torch.device | str,
) -> torch.Tensor:
    """Metrics' sums and counts as one flat tensor, in the order of ``names``.

    The first ``len(names)`` entries are each name's count, how many values
    were summed; then come the sums of each name with a size in ``sizes``,
    flattened. A name missing from ``sums`` has a count of 0 and zero sums.
    Packed tensors with the same ``sizes`` add, across batches or (with one
    ``all_reduce``) across ranks, and ``metric_means`` turns them into means.
    A sum whose size isn't the one in ``sizes`` is an error.
    """
    values = []
    for name in names:
        value = sums.get(name)
        size = sizes.get(name)
        if value is not None and value.numel() != size:
            raise ValueError(
                f"Metric {name!r} has {value.numel()} values here and {size} on "
                "another rank or in another batch: a metric keeps its number of "
                "values for the whole run"
            )
        if size is not None:
            values.append(torch.zeros(size, device=device) if value is None else value)
    count_values = [float(counts.get(name, 0)) for name in names]
    return torch.cat([torch.tensor(count_values, device=device), *values])


def metric_means(
    names: Sequence[str], sizes: Mapping[str, int], packed: torch.Tensor
) -> dict[str, torch.Tensor]:
    """Each name's sums over its count, from ``pack_metrics``' layout, on the CPU.

    A name whose count is 0 had no values and is left out. Each mean is flat,
    with one entry per value.
    """
    packed = packed.cpu()  # one transfer from the device
    counts = packed[: len(names)]
    means = {}
    offset = len(names)
    for index, name in enumerate(names):
        if (size := sizes.get(name)) is None:
            continue
        if counts[index] > 0:
            means[name] = packed[offset : offset + size] / counts[index]
        offset += size
    return means


class MetricReducer:
    """Sums an objective's metrics over batches and ranks.

    ``add`` sums a batch's metrics on this rank. ``reduce`` sums what was added
    since the last ``reduce`` across ranks, and returns each name's mean over
    the values reported; ``means`` gives them over everything reduced so far.
    Every rank must call ``reduce`` together. Each packs every declared name,
    reported or not, so ranks whose batches differ still reduce tensors of one
    layout, in one ``all_reduce``. Until every name's size is known, ``reduce``
    first agrees on the sizes in a second, smaller one.
    """

    def __init__(self, names: Sequence[str], device: torch.device | str) -> None:
        self.names = tuple(names)
        self.device = device
        self.sizes: dict[str, int] = {}
        self._added: dict[str, torch.Tensor] = {}
        self._added_counts: dict[str, int] = {}
        self._sums: dict[str, torch.Tensor] = {}
        self._counts = torch.zeros(len(self.names), device=device)

    def add(self, metrics: Mapping[str, torch.Tensor]) -> None:
        """Sum one batch's metrics on this rank."""
        if undeclared := sorted(metrics.keys() - set(self.names)):
            raise ValueError(
                f"Metrics {undeclared} are not in the objective's metric_names "
                f"{self.names}: declare every metric the objective reports"
            )
        for name, value in metrics.items():
            value = value.detach().reshape(-1).to(self.device, torch.float32)
            if (added := self._added.get(name)) is not None:
                if added.numel() != value.numel():
                    raise ValueError(
                        f"Metric {name!r} had {added.numel()} values and now has "
                        f"{value.numel()}: a metric keeps its number of values "
                        "for the whole run"
                    )
                value = added + value
            self._added[name] = value
            self._added_counts[name] = self._added_counts.get(name, 0) + 1

    def reduce(self) -> dict[str, torch.Tensor]:
        """The means of what was added since the last ``reduce``, over all ranks."""
        if len(self.sizes) < len(self.names):
            self._agree_sizes()
        packed = pack_metrics(
            self.names, self.sizes, self._added, self._added_counts, self.device
        )
        self._added, self._added_counts = {}, {}
        if _distributed():
            torch.distributed.all_reduce(packed)
        self._counts += packed[: len(self.names)]
        offset = len(self.names)
        for name in self.names:
            if (size := self.sizes.get(name)) is None:
                continue
            self._sums[name] = self._sums[name] + packed[offset : offset + size]
            offset += size
        return metric_means(self.names, self.sizes, packed)

    def means(self) -> dict[str, torch.Tensor]:
        """Each name's mean over everything reduced so far."""
        packed = torch.cat(
            [self._counts, *(self._sums[n] for n in self.names if n in self.sizes)]
        )
        return metric_means(self.names, self.sizes, packed)

    def _agree_sizes(self) -> None:
        local = [
            self._added[name].numel() if name in self._added else 0
            for name in self.names
        ]
        agreed = torch.tensor(local, device=self.device)
        if _distributed():
            torch.distributed.all_reduce(agreed, op=torch.distributed.ReduceOp.MAX)
        for name, size in zip(self.names, agreed.tolist(), strict=True):
            # pack_metrics fails if this rank's size differs.
            if size and name not in self.sizes:
                self.sizes[name] = size
                self._sums[name] = torch.zeros(size, device=self.device)


def _distributed() -> bool:
    return (
        torch.distributed.is_available()
        and torch.distributed.is_initialized()
        and torch.distributed.get_world_size() > 1
    )


def add_metric_logs(
    logs: dict[str, Any], prefix: str, means: Mapping[str, torch.Tensor]
) -> None:
    """Add each scalar metric in ``means`` to ``logs`` as ``<prefix>/<name>``.

    Metrics with more than one value are left out. A key already in ``logs``
    is an error rather than overwritten.
    """
    for name, mean in means.items():
        if mean.numel() != 1:
            continue
        key = f"{prefix}/{name}"
        if key in logs:
            raise ValueError(f"Metric {name!r} would overwrite the log {key!r}")
        logs[key] = float(mean)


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

    metric_names: ClassVar[tuple[str, ...]] = (LOSS_PER_CHANNEL,)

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

        return TrainBatchOutput(
            torch.mean(loss_per_channel), {LOSS_PER_CHANNEL: loss_per_channel}
        )

    def after_batch(
        self, emulator: Emulator, batch: ModelBatch, output: TrainBatchOutput
    ) -> None:
        if (update := getattr(self.loss_fn, "update", None)) is None:
            return

        if self.delayed_loss_estimate:
            # Use the already-computed per-channel loss from the training
            # rollout to update DynamicLoss scales, avoiding a second forward
            # pass.  This introduces a delayed estimate but is more efficient.
            loss_per_channel = output.metrics[LOSS_PER_CHANNEL]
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
