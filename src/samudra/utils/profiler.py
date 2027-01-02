# SPDX-FileCopyrightText: 2026 Samudra Authors
#
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path
from typing import TYPE_CHECKING

import torch

from samudra.callbacks import BatchEnd, Callback

if TYPE_CHECKING:
    from samudra.train import Trainer


class Profiler(Callback):
    """Records CUDA memory history and dumps a snapshot every few batches."""

    def __init__(
        self,
        output_dir: Path,
        cuda_snapshot_frequency: int | None,
    ) -> None:
        self.output_dir = output_dir
        self.cuda_snapshot_frequency = cuda_snapshot_frequency

    def on_fit_start(self, trainer: "Trainer") -> None:
        if self.cuda_snapshot_frequency is not None:
            torch.cuda.memory._record_memory_history()

    def on_batch_end(self, trainer: "Trainer", end: BatchEnd) -> None:
        num_batches_seen = trainer.num_batches_seen
        if self.cuda_snapshot_frequency is not None:
            if num_batches_seen % self.cuda_snapshot_frequency == 0:
                torch.cuda.memory._dump_snapshot(
                    str(
                        self.output_dir
                        / f"cuda_memory_snapshot_{num_batches_seen}.pickle"
                    )
                )
