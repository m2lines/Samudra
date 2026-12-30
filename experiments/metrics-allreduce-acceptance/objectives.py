# SPDX-FileCopyrightText: 2026 Samudra Authors
#
# SPDX-License-Identifier: Apache-2.0

"""Test objectives for #1151's objective metrics, registered as plugins.

``accept_metrics`` is the built-in rollout objective plus four declared
metrics, each with a known value under DDP:

- ``const``: 0.25 as a CPU tensor, so the trainer moves it to its device. The
  rank mean must log exactly 0.25.
- ``rank``: this process's rank, on the loss's device. The rank mean must log
  exactly (world_size - 1) / 2, which shows the values were averaged.
- ``skill``: minus the batch's loss, so ``train/batch/skill`` must equal
  ``-train/batch/loss``.
- ``lpc_max``: the largest per-channel loss, a cheap reduction.

Its ``validate`` reports the same names for a validation batch, with ``skill``
as minus the one-step loss; ``validation_score: {metric: val/skill, mode: max}``
selects the epoch with the lowest one-step loss.

``accept_omit`` is ``accept_metrics``, except that on rank ``omit_rank`` its
``omit_at_call``-th training batch (0-based) leaves out ``const``. The job must
then fail, not hang. It prints a line with the wall-clock time it omitted, so
the launcher can time how long the job took to exit.
"""

import sys
import time
from typing import Any, ClassVar

import torch
import torch.distributed as dist
from pydantic import Field

import samudra as sam
from samudra.config import RolloutObjectiveConfig
from samudra.datasets import ModelBatch
from samudra.emulator import Emulator
from samudra.objective import Rollout, TrainBatchOutput

CONSTANT = 0.25


def _rank() -> int:
    return dist.get_rank() if dist.is_available() and dist.is_initialized() else 0


class MetricsRollout(Rollout):
    metric_names: ClassVar[tuple[str, ...]] = ("const", "rank", "skill", "lpc_max")

    def __init__(self, *args: Any, rank_from_host: bool = True, **kw: Any) -> None:
        super().__init__(*args, **kw)
        self.rank_from_host = rank_from_host

    def _metrics(
        self, loss: torch.Tensor, loss_per_channel: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        return {
            "const": torch.tensor(CONSTANT),
            # torch.tensor(x, device=cuda) copies from host memory, which waits
            # for the stream: the forward pass must finish before the host can
            # queue the backward. new_full fills on the device instead.
            "rank": (
                torch.tensor(float(_rank()), device=loss.device)
                if self.rank_from_host
                else loss.detach().new_full((), float(_rank()))
            ),
            "skill": -loss.detach(),
            "lpc_max": loss_per_channel.detach().max(),
        }

    def loss(self, emulator: Emulator, batch: ModelBatch) -> TrainBatchOutput:
        out = super().loss(emulator, batch)
        return TrainBatchOutput(
            out.loss,
            out.loss_per_channel,
            self._metrics(out.loss, out.loss_per_channel),
        )

    def validate(
        self, emulator: Emulator, batch: ModelBatch
    ) -> dict[str, torch.Tensor]:
        """The metrics for one step from the batch's first state."""
        state = emulator.start(batch[0].prognostic, batch.ctx)
        step = batch.steps[0]
        pred, _ = emulator.step(state, step.forcing, batch.ctx, **step.inputs)
        loss_per_channel = self.loss_fn(
            *emulator.loss_coordinates(state.history, pred, step.label), batch.ctx
        )
        return self._metrics(torch.mean(loss_per_channel), loss_per_channel)


class OmitRollout(MetricsRollout):
    def __init__(self, *args: Any, omit_rank: int, omit_at_call: int, **kw: Any):
        super().__init__(*args, **kw)
        self.omit_rank = omit_rank
        self.omit_at_call = omit_at_call
        self._calls = 0

    def loss(self, emulator: Emulator, batch: ModelBatch) -> TrainBatchOutput:
        out = super().loss(emulator, batch)
        call, self._calls = self._calls, self._calls + 1
        if _rank() == self.omit_rank and call == self.omit_at_call:
            del out.metrics["const"]
            # Not print: samudra silences it on every rank but the first.
            sys.stderr.write(
                f"ACCEPT_OMIT rank={_rank()} call={call} wall={time.time():.3f}\n"
            )
            sys.stderr.flush()
        return out


@sam.register_objective("accept_metrics")
class MetricsObjectiveConfig(RolloutObjectiveConfig):
    """The rollout objective, reporting four test metrics and validating them.

    ``rank_from_host`` builds the ``rank`` metric with a host-to-device copy,
    which blocks the host mid-step; without it, the metric is filled on the
    device, so no metric waits on the GPU before the trainer's own sync.
    """

    rank_from_host: bool = True

    def build(self, loss: Any, data: Any) -> Rollout:
        return MetricsRollout(
            loss,
            detach_every=self.detach_every,
            delayed_loss_estimate=self.delayed_loss_estimate,
            rank_from_host=self.rank_from_host,
        )


@sam.register_objective("accept_omit")
class OmitObjectiveConfig(RolloutObjectiveConfig):
    """``accept_metrics``, but one rank leaves out a metric on one batch."""

    omit_rank: int = Field(default=1, ge=0)
    omit_at_call: int = Field(default=30, ge=0)

    def build(self, loss: Any, data: Any) -> Rollout:
        return OmitRollout(
            loss,
            detach_every=self.detach_every,
            delayed_loss_estimate=self.delayed_loss_estimate,
            omit_rank=self.omit_rank,
            omit_at_call=self.omit_at_call,
        )
