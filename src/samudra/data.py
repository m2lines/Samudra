# SPDX-FileCopyrightText: 2026 Samudra Authors
#
# SPDX-License-Identifier: Apache-2.0

"""Ocean data for training: sources, their layout, and loaders for a window."""

import dataclasses
import functools
from collections.abc import Sequence
from typing import TYPE_CHECKING, Protocol

import torch

from samudra.constants import DataLayout
from samudra.datasets import (
    InferenceDataset,
    TorchTrainDataset,
    TrainBatchLoader,
    TrainingWindows,
)
from samudra.objective import Window
from samudra.utils.data import BatchPreprocessor, CanonicalSource, DataBundle
from samudra.utils.samplers import (
    BatchSchedule,
    DistributedEquivalenceGroupBatchSampler,
    EquivalenceGroupBatchSampler,
)

if TYPE_CHECKING:
    from samudra.config import DistributedConfig


class LoaderBackend(Protocol):
    """Turns windows and a batch schedule into a loader of device batches."""

    def build_batch_loader(
        self,
        windows: list[TrainingWindows],
        batch_sampler: BatchSchedule,
        device: torch.device,
        *,
        seed: int,
    ) -> TrainBatchLoader: ...


Sampler = EquivalenceGroupBatchSampler | DistributedEquivalenceGroupBatchSampler


@dataclasses.dataclass
class Loaders:
    """The training and validation loaders for one curriculum stage."""

    train: TrainBatchLoader
    val: TrainBatchLoader
    train_sampler: Sampler
    val_sampler: Sampler

    def set_epoch(self, epoch: int) -> None:
        """Reshuffle for ``epoch``, the same way on every rank."""
        for sampler in (self.train_sampler, self.val_sampler):
            if hasattr(sampler, "set_epoch"):
                sampler.set_epoch(epoch)

    def close(self) -> None:
        self.train.close()
        self.val.close()


@dataclasses.dataclass
class OceanData:
    """Training data: one or more sources, and how to load windows of them.

    Training samples come from every source at every stride; validation
    always uses the first validation source, so its metrics stay comparable
    across epochs whatever resolutions training uses. Batches arrive
    normalized: the loaders normalize before a batch exists.

    It is a thin adapter over a ``DataBundle``, the windows, the samplers and
    a loading backend, which keep their behavior.
    """

    bundle: DataBundle
    backend: LoaderBackend
    input_steps: int
    output_steps: int
    strides: Sequence[int] = (1,)
    # The YAML default (DataConfig), so data built either way matches.
    normalize_before_mask: bool = True
    masked_fill_value: float = 0.0

    def __post_init__(self) -> None:
        if self.bundle.loader_version != TorchTrainDataset.FLAG:
            raise NotImplementedError(
                f"Loader version {self.bundle.loader_version} not supported."
            )
        if not self.strides:
            raise ValueError("need at least one stride")

    @property
    def layout(self) -> DataLayout:
        return self.bundle.data_layout

    @property
    def train_sources(self) -> list[CanonicalSource]:
        return self.bundle.train_sources

    @property
    def primary_source(self) -> CanonicalSource:
        """The first training source; aggregation reads its grid and statistics."""
        return self.bundle.train_sources[0]

    @property
    def validation_source(self) -> CanonicalSource:
        return self.bundle.val_sources[0]

    @functools.cached_property
    def preprocessor(self) -> BatchPreprocessor:
        """Prepares the primary source's batches for physical-space metrics."""
        return BatchPreprocessor(
            self.primary_source,
            prognostic_var_names=self.layout.prognostic_var_names,
            boundary_var_names=self.layout.boundary_var_names,
        )

    def _windows(
        self,
        source: CanonicalSource,
        steps: int,
        stride: int,
        windows_id: str,
        inputs: tuple[str, ...] = (),
    ) -> TrainingWindows:
        return TrainingWindows(
            input_source=source,
            label_source=None,
            prognostic_var_names=self.layout.prognostic_var_names,
            boundary_var_names=self.layout.boundary_var_names,
            input_steps=self.input_steps,
            steps=steps,
            output_steps=self.output_steps,
            normalize_before_mask=self.normalize_before_mask,
            masked_fill_value=self.masked_fill_value,
            stride=stride,
            windows_id=windows_id,
            inputs=inputs,
        )

    def training_windows(self, window: Window) -> list[TrainingWindows]:
        """Samples of ``window`` from every source at every stride."""
        pairs = [(s, src) for s in self.strides for src in self.train_sources]
        return [
            self._windows(source, window.steps, stride, f"train-{index}", window.inputs)
            for index, (stride, source) in enumerate(pairs)
        ]

    def validation_windows(self, inputs: tuple[str, ...] = ()) -> list[TrainingWindows]:
        """One-step samples of the validation source at every stride, with
        ``inputs``.
        """
        return [
            self._windows(self.validation_source, 1, stride, f"val-{index}", inputs)
            for index, stride in enumerate(self.strides)
        ]

    def validation_rollout(self) -> InferenceDataset:
        """The validation source as one long rollout, read step by step."""
        return InferenceDataset(
            source=self.validation_source,
            prognostic_var_names=self.layout.prognostic_var_names,
            boundary_var_names=self.layout.boundary_var_names,
            input_steps=self.input_steps,
            output_steps=self.output_steps,
            normalize_before_mask=self.normalize_before_mask,
            masked_fill_value=self.masked_fill_value,
            long_rollout=True,
        )

    def loaders(
        self,
        window: Window,
        *,
        batch_size: int,
        val_batch_size: int,
        device: torch.device,
        seed: int,
        distributed: "DistributedConfig | None" = None,
    ) -> Loaders:
        """Shuffled training batches of ``window``, and one-step validation ones.

        Each batch holds samples of one preparation policy, which both Torch
        collation and the native loader require. With ``distributed``, each
        rank gets its own share.
        """
        train_windows = self.training_windows(window)
        val_windows = self.validation_windows(window.inputs)
        train_sampler: Sampler
        val_sampler: Sampler
        if distributed is not None:
            assert distributed.world_size is not None
            assert distributed.rank is not None
            train_sampler = DistributedEquivalenceGroupBatchSampler(
                datasets=train_windows,
                batch_size=batch_size,
                num_replicas=distributed.world_size,
                rank=distributed.rank,
                shuffle=True,
                drop_last=True,
                seed=seed,
            )
            val_sampler = DistributedEquivalenceGroupBatchSampler(
                datasets=val_windows,
                batch_size=val_batch_size,
                num_replicas=distributed.world_size,
                rank=distributed.rank,
                shuffle=False,
                drop_last=False,
                seed=seed,
            )
            worker_seed = seed + 2 * distributed.rank
        else:
            train_sampler = EquivalenceGroupBatchSampler.from_datasets(  # type: ignore
                datasets=train_windows,
                batch_size=batch_size,
                shuffle=True,
                drop_last=True,
                seed=seed,
            )
            val_sampler = EquivalenceGroupBatchSampler.from_datasets(  # type: ignore
                datasets=val_windows,
                batch_size=val_batch_size,
                shuffle=True,
                drop_last=False,
                seed=seed,
            )
            worker_seed = seed
        return Loaders(
            train=self.backend.build_batch_loader(
                train_windows, train_sampler, device, seed=worker_seed
            ),
            val=self.backend.build_batch_loader(
                val_windows, val_sampler, device, seed=worker_seed + 1
            ),
            train_sampler=train_sampler,
            val_sampler=val_sampler,
        )
