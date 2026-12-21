# SPDX-FileCopyrightText: 2026 Samudra Authors
#
# SPDX-License-Identifier: Apache-2.0

from collections.abc import Sequence
from itertools import tee
from pathlib import Path

import torch

from samudra.datasets import HostBatch
from samudra.utils.data import LoadStats


def pairwise(iterable):
    # pairwise('ABCDEFG') --> AB BC CD DE EF FG
    a, b = tee(iterable)
    next(b, None)
    return zip(a, b)


def collate_host_batches(data: Sequence[HostBatch]) -> HostBatch:
    batched_data = HostBatch(data[0].dataset_id)
    assert all(d.dataset_id == batched_data.dataset_id for d in data), (
        "we don't support heterogenous batches yet"
    )

    steps = len(data[0].steps)
    for step in range(steps):
        samples = [d.steps[step] for d in data]
        batched_data.append(
            torch.stack([s.prognostic for s in samples]),
            torch.stack([s.forcing for s in samples]),
            torch.stack([s.label for s in samples]),
            {
                name: torch.stack([s.inputs[name] for s in samples])
                for name in samples[0].inputs
            },
        )

    stats = LoadStats.accumulated(
        [d.load_stats for d in data if d.load_stats is not None]
    )
    batched_data.load_stats = stats

    return batched_data


class CheckpointPaths:
    _PERIODIC_CHECKPOINT_PREFIX = "ckpt_"
    EMA_CHECKPOINT_NAME = "ema_ckpt.pt"

    def __init__(self, checkpoint_dir: Path):
        self.checkpoint_dir = checkpoint_dir

    @property
    def latest_checkpoint_path(self) -> Path:
        return self.checkpoint_dir / "ckpt.pt"

    def latest_checkpoint_path_with_epoch(self, epoch: int) -> Path:
        return self.checkpoint_dir / f"{self._PERIODIC_CHECKPOINT_PREFIX}{epoch}.pt"

    def periodic_checkpoint_paths(self) -> dict[int, Path]:
        """Return periodic checkpoints indexed by epoch."""
        return {
            epoch: path
            for path in self.checkpoint_dir.iterdir()
            if path.is_file()
            and (epoch := self.periodic_checkpoint_epoch(path)) is not None
        }

    @classmethod
    def periodic_checkpoint_epoch(cls, checkpoint_path: Path) -> int | None:
        if checkpoint_path.suffix != ".pt" or not checkpoint_path.stem.startswith(
            cls._PERIODIC_CHECKPOINT_PREFIX
        ):
            return None
        epoch = checkpoint_path.stem.removeprefix(cls._PERIODIC_CHECKPOINT_PREFIX)
        return int(epoch) if epoch.isdecimal() else None

    @property
    def ema_checkpoint_path(self) -> Path:
        return self.checkpoint_dir / self.EMA_CHECKPOINT_NAME

    @property
    def best_validation_checkpoint_path(self) -> Path:
        return self.checkpoint_dir / "best_validation_ckpt.pt"
