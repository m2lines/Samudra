# SPDX-FileCopyrightText: 2026 Samudra Authors
#
# SPDX-License-Identifier: Apache-2.0

import abc
from collections.abc import Callable
from typing import Annotated, Any, Literal, Self, TypeVar

import torch
from pydantic import BaseModel, Field, model_validator

from samudra.registry import infer_from_fields, new_registry


class ScheduleConfig(BaseModel, abc.ABC):
    """A learning-rate schedule. Each registers under a name
    (``samudra.register_schedule``), which a config's ``scheduler.type`` picks.

    A schedule steps once per epoch, or with ``interval: step`` once per
    optimizer update. Every built-in schedule works with several parameter
    groups, each following the schedule from its own base learning rate.
    """

    type: str = Field(default="", description="The schedule type.")
    target_epochs: int | None = Field(
        default=None,
        ge=1,
        description=(
            "The epochs the schedule spans; the run's epochs when unset. An "
            "architecture search sets it to its longest rung, so every rung "
            "follows one schedule."
        ),
    )
    interval: Literal["epoch", "step"] = Field(
        default="epoch",
        description=(
            "When the schedule steps: after each epoch, or after each optimizer "
            "update (``step``). Its lengths, such as a warmup, count in the "
            "same unit."
        ),
    )

    def length(self, epochs: int, updates_through: Callable[[int], int]) -> int:
        """How long the schedule is, in its interval: ``target_epochs``, or a
        run of ``epochs`` epochs when that is unset, counted in epochs or, for
        ``interval: step``, in the optimizer updates ``updates_through(epochs)``
        says training through that epoch makes.
        """
        span = self.target_epochs if self.target_epochs is not None else epochs
        return span if self.interval == "epoch" else updates_through(span)

    @abc.abstractmethod
    def build(
        self, optimizer: torch.optim.Optimizer, length: int
    ) -> torch.optim.lr_scheduler.LRScheduler:
        """The schedule for ``optimizer`` over ``length`` steps of its
        interval, as ``length`` returns it.
        """


class LinearRamp(torch.optim.lr_scheduler.LRScheduler):
    """Moves each group's learning rate linearly from ``start_lr`` to
    ``end_lr`` over ``total_iters`` steps, then holds it.

    ``start_lr`` and ``end_lr`` are learning rates, the same for every group;
    ``end_lr=None`` ends at each group's own base rate. A warmup is a ramp from a
    small rate to the base rate, and a constant tail one whose ends are equal.
    """

    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        *,
        start_lr: float,
        total_iters: int,
        end_lr: float | None = None,
        last_epoch: int = -1,
    ) -> None:
        if total_iters < 0:
            raise ValueError(f"total_iters must be non-negative, got {total_iters}")
        self.start_lr = start_lr
        self.end_lr = end_lr
        self.total_iters = total_iters
        super().__init__(optimizer, last_epoch)

    def get_lr(self) -> list[float]:  # type: ignore[override]
        ends = [base if self.end_lr is None else self.end_lr for base in self.base_lrs]
        if self.last_epoch >= self.total_iters:
            return ends
        fraction = self.last_epoch / self.total_iters
        return [self.start_lr + (end - self.start_lr) * fraction for end in ends]


def _schedule_type(schedule: dict[str, Any]) -> str:
    """The type of a schedule mapping written before schedules had ``type:``,
    as the old union of the built-in schedules read it.
    """
    builtins: dict[str, type[BaseModel]] = {
        "cosine": CosineSchedulerConfig,
        "cosine_with_tail": CosineWithTailSchedulerConfig,
        "cosine_with_warmup": CosineWithWarmupConfig,
        "linear_cooldown": LinearCooldownSchedulerConfig,
    }
    return infer_from_fields(schedule, builtins, "scheduler")


SCHEDULES = new_registry(
    "schedule",
    ScheduleConfig,
    infer_type=_schedule_type,
    decorator="samudra.register_schedule",
)
S = TypeVar("S", bound=ScheduleConfig)


def register_schedule(
    name: str, *, replace: bool = False
) -> Callable[[type[S]], type[S]]:
    """Register a schedule config under ``name``, which ``scheduler.type`` then
    picks. The class subclasses ``ScheduleConfig`` and returns its schedule from
    ``build(optimizer, length)``, where ``length`` is the schedule's span in its
    ``interval``, with ``target_epochs`` already applied. See
    ``samudra.registry`` for how plugins load.
    """
    return SCHEDULES.register(name, replace=replace)


@register_schedule("cosine")
class CosineSchedulerConfig(ScheduleConfig):
    """Cosine scheduler; see pytorch CosineAnnealingLR."""

    def build(
        self, optimizer: torch.optim.Optimizer, length: int
    ) -> torch.optim.lr_scheduler.LRScheduler:
        return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=length)


@register_schedule("cosine_with_tail")
class CosineWithTailSchedulerConfig(ScheduleConfig):
    """Cosine scheduler which goes to tail_lr for the last tail_epochs."""

    tail_lr: float
    tail_epochs: int = 10

    @model_validator(mode="after")
    def _tail_in_epochs(self) -> Self:
        if self.interval != "epoch":
            raise ValueError(
                "cosine_with_tail counts its tail in epochs: use interval: epoch"
            )
        return self

    def build(
        self, optimizer: torch.optim.Optimizer, length: int
    ) -> torch.optim.lr_scheduler.LRScheduler:
        cosine = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=length - self.tail_epochs, eta_min=self.tail_lr
        )
        tail = LinearRamp(
            optimizer,
            start_lr=self.tail_lr,
            end_lr=self.tail_lr,
            total_iters=self.tail_epochs,
        )
        return torch.optim.lr_scheduler.SequentialLR(
            optimizer,
            schedulers=[cosine, tail],
            milestones=[length - self.tail_epochs],
        )


@register_schedule("cosine_with_warmup")
class CosineWithWarmupConfig(ScheduleConfig):
    """Warms each group's learning rate up linearly from warmup_lr to its base
    rate, then anneals it with a cosine.

    The warmup lasts ``warmup_epochs`` epochs, or with ``interval: step``,
    ``warmup_steps`` optimizer updates.
    """

    warmup_lr: float = 1e-6
    warmup_epochs: int | None = Field(
        default=None,
        ge=0,
        description="The warmup's epochs, for interval: epoch; 5 when unset.",
    )
    warmup_steps: int | None = Field(
        default=None,
        ge=0,
        description="The warmup's optimizer updates, for interval: step.",
    )

    @model_validator(mode="after")
    def _warmup_in_the_interval(self) -> Self:
        if self.interval == "step":
            if self.warmup_steps is None or self.warmup_epochs is not None:
                raise ValueError(
                    "cosine_with_warmup with interval: step counts its warmup "
                    "in optimizer updates: set warmup_steps, not warmup_epochs"
                )
        elif self.warmup_steps is not None:
            raise ValueError(
                "warmup_steps is for interval: step; with interval: epoch, set "
                "warmup_epochs"
            )
        return self

    @property
    def warmup(self) -> int:
        """The warmup's length, in the schedule's interval."""
        if self.interval == "step":
            assert self.warmup_steps is not None, "the validator requires it"
            return self.warmup_steps
        return 5 if self.warmup_epochs is None else self.warmup_epochs

    def build(
        self, optimizer: torch.optim.Optimizer, length: int
    ) -> torch.optim.lr_scheduler.LRScheduler:
        warmup = self.warmup
        if warmup >= length:
            raise ValueError(
                f"The warmup ({warmup} {self.interval}s) must be shorter than the "
                f"schedule ({length} {self.interval}s), which cools down after it."
            )
        ramp = LinearRamp(optimizer, start_lr=self.warmup_lr, total_iters=warmup)
        cosine = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=length - warmup
        )
        return torch.optim.lr_scheduler.SequentialLR(
            optimizer,
            schedulers=[ramp, cosine],
            milestones=[warmup],
        )


@register_schedule("linear_cooldown")
class LinearCooldownSchedulerConfig(ScheduleConfig):
    """Reduce LR to final_lr over the schedule's length, in its interval.

    The first step already decreases LR; the last step uses final_lr.
    """

    final_lr: float = Field(gt=0)

    def build(
        self, optimizer: torch.optim.Optimizer, length: int
    ) -> torch.optim.lr_scheduler.LRScheduler:
        steps = length
        if steps < 1:
            raise ValueError("Linear cooldown requires at least one step")
        initial_rates = [float(group["lr"]) for group in optimizer.param_groups]
        if any(self.final_lr > rate for rate in initial_rates):
            raise ValueError("Cooldown final_lr must not exceed the starting LR")
        # LambdaLR uses initial_lr as its base, including across a phase change.
        for group, rate in zip(optimizer.param_groups, initial_rates, strict=True):
            group["initial_lr"] = rate

        def decay(rate: float) -> Callable[[int], float]:
            def factor(step: int) -> float:
                fraction = min(step + 1, steps) / steps
                return 1 + fraction * (self.final_lr / rate - 1)

            return factor

        return torch.optim.lr_scheduler.LambdaLR(
            optimizer, lr_lambda=[decay(rate) for rate in initial_rates]
        )


# A training config's schedule: any registered type.
ScheduleSlot = Annotated[ScheduleConfig, SCHEDULES.slot]

# The built-in schedules alone, for configs that don't take plugin types.
SchedulerConfig = (
    CosineSchedulerConfig
    | CosineWithTailSchedulerConfig
    | CosineWithWarmupConfig
    | LinearCooldownSchedulerConfig
)
