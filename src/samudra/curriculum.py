# SPDX-FileCopyrightText: 2026 Samudra Authors
#
# SPDX-License-Identifier: Apache-2.0

"""The training curriculum: rollout length, batch size and accumulation by epoch."""

import bisect
import dataclasses
from collections.abc import Sequence


@dataclasses.dataclass(frozen=True)
class TrainStage:
    """One stage of a curriculum, with its batch settings resolved.

    ``length`` is the rollout length the objective trains on in this stage.
    Memory grows with length times ``batch_size``, so a long stage can shrink
    the batch and raise ``gradient_accumulation_steps`` to keep the effective
    batch.
    """

    index: int
    length: int
    batch_size: int
    gradient_accumulation_steps: int

    def __post_init__(self) -> None:
        for name in ("length", "batch_size", "gradient_accumulation_steps"):
            if (value := getattr(self, name)) < 1:
                raise ValueError(f"{name} must be at least 1, got {value}")


@dataclasses.dataclass(frozen=True)
class Curriculum:
    """Training stages over epochs (1-based).

    Stage ``i`` trains from epoch ``starts[i]`` until the next stage starts. The
    trainer rebuilds its data loaders whenever the stage changes, and a resumed
    run enters the same stage as an unbroken one, since the stage depends only
    on the epoch.
    """

    starts: tuple[int, ...]
    stages: tuple[TrainStage, ...]

    def __post_init__(self) -> None:
        if not self.stages or len(self.starts) != len(self.stages):
            raise ValueError(
                f"need one start epoch per stage, got {len(self.starts)} starts "
                f"for {len(self.stages)} stages"
            )
        if self.starts[0] != 1:
            raise ValueError(
                f"the first stage must start at epoch 1, got {self.starts[0]}"
            )
        if any(b <= a for a, b in zip(self.starts, self.starts[1:])):
            raise ValueError(
                f"stage start epochs must strictly increase, got {self.starts}"
            )
        if [stage.index for stage in self.stages] != list(range(len(self.stages))):
            raise ValueError(
                "each stage's index must be its position in the curriculum"
            )

    @classmethod
    def constant(
        cls, length: int, batch_size: int, gradient_accumulation_steps: int = 1
    ) -> "Curriculum":
        """One stage for the whole run."""
        return cls(
            starts=(1,),
            stages=(TrainStage(0, length, batch_size, gradient_accumulation_steps),),
        )

    @classmethod
    def from_stages(cls, stages: Sequence[tuple[int, int, int, int]]) -> "Curriculum":
        """From ``(from_epoch, length, batch_size, gradient_accumulation_steps)``."""
        return cls(
            starts=tuple(start for start, *_ in stages),
            stages=tuple(
                TrainStage(index, *settings)
                for index, (_, *settings) in enumerate(stages)
            ),
        )

    def stage_at(self, epoch: int) -> TrainStage:
        """The stage that trains ``epoch``."""
        if epoch < 1:
            raise ValueError(f"epochs are 1-based, got {epoch}")
        return self.stages[bisect.bisect_right(self.starts, epoch) - 1]
