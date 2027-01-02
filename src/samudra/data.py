# SPDX-FileCopyrightText: 2026 Samudra Authors
#
# SPDX-License-Identifier: Apache-2.0

"""Ocean data for training: sources, their layout, and loaders for a window."""

import dataclasses
import functools
import os
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Protocol

import torch

from samudra.constants import DataLayout
from samudra.curriculum import TrainStage
from samudra.datasets import (
    InferenceDataset,
    ModelBatch,
    TrainBatch,
    TrainBatchLoader,
    TrainingWindows,
    step_context,
)
from samudra.objective import Window
from samudra.utils.ctx import StepContext
from samudra.utils.data import BatchPreprocessor, CanonicalSource, DataBundle, LoadStats
from samudra.utils.samplers import (
    BatchSchedule,
    DistributedEquivalenceGroupBatchSampler,
    EquivalenceGroupBatchSampler,
)

if TYPE_CHECKING:
    from samudra.config import DataLoadingConfig, DistributedConfig
    from samudra.utils.location import Location

__all__ = [
    "InferenceDataset",
    "LoaderBackend",
    "Loaders",
    "LoadStats",
    "OceanData",
    "om4",
    "StageLoaders",
    "TrainBatch",
    "TrainerData",
    "TrainingWindows",
]

# The published OM4 datasets, one directory per resolution (see docs/data.md).
PUBLIC_DATA_ENDPOINT = "https://nyu1.osn.mghpcc.org"
PUBLIC_DATA_BUCKET = "m2lines-pubs"
PUBLIC_DATA_PREFIX = "Samudra/v2026-09"


class LoaderBackend(Protocol):
    """Turns windows and a batch schedule into a loader of device batches."""

    def build_batch_loader(
        self,
        windows: list[TrainingWindows],
        batch_sampler: BatchSchedule,
        device: torch.device,
        *,
        seed: int,
    ) -> TrainBatchLoader[ModelBatch]: ...


Sampler = EquivalenceGroupBatchSampler | DistributedEquivalenceGroupBatchSampler


class StageLoaders[B: TrainBatch](Protocol):
    """The loaders the trainer uses for one curriculum stage: ``train`` and
    ``val`` yield batches of type ``B``.

    The trainer trains on ``train``. It doesn't read ``val`` itself; it hands
    it to the callbacks, as ``Trainer.val_loader``, for validation.

    Under distributed data parallel (DDP), every rank must yield the same
    number of batches in an epoch, since each optimizer step waits for every
    rank's gradients, and ``set_epoch`` must reshuffle the same way on every
    rank, so that the ranks' shares of the data stay disjoint.
    """

    @property
    def train(self) -> TrainBatchLoader[B]: ...

    @property
    def val(self) -> TrainBatchLoader[B]: ...

    def set_epoch(self, epoch: int) -> None:
        """Reshuffle for ``epoch``, the same way on every rank."""
        ...

    def close(self) -> None: ...


class TrainerData[B: TrainBatch](Protocol):
    """What the trainer needs of its data: loaders of batches of type ``B``
    for each curriculum stage.

    ``OceanData`` is one, of ``ModelBatch``es. A data source of one's own can
    be another, of its own ``TrainBatch`` type, paired with an objective that
    reads that type. It is a protocol: a class with these members is one,
    without subclassing.

    The trainer doesn't need the data's variables. A per-channel loss is
    named by a ``PerChannelLoss`` callback, given the layout it follows.

    ``loaders`` builds the loaders (see ``StageLoaders``) for curriculum stage
    ``stage``: samples of ``window`` (with its steps' ``inputs`` and, once per
    window, its ``start_inputs``), in batches of ``stage.batch_size``
    (``val_batch_size`` for validation), on ``device``. An optimizer update
    takes ``stage.gradient_accumulation_steps`` batches on each rank, so data
    that plans by update (a mix that switches source each update, say) reads
    its boundaries from the stage. ``seed`` is the trainer's seed, the same on
    every rank: shuffle with it, so that a run with the same seed sees the same
    batches, and every rank shuffles alike. ``distributed`` is the trainer's
    DDP configuration, or ``None`` on a single process; with it, give each rank
    its own share of the data (``distributed.rank`` of
    ``distributed.world_size``).
    """

    def loaders(
        self,
        window: Window,
        *,
        stage: TrainStage,
        val_batch_size: int,
        device: torch.device,
        seed: int,
        distributed: "DistributedConfig | None",
    ) -> StageLoaders[B]: ...


@dataclasses.dataclass
class Loaders:
    """The training and validation loaders for one curriculum stage."""

    train: TrainBatchLoader[ModelBatch]
    val: TrainBatchLoader[ModelBatch]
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

    @classmethod
    def from_pretrained(
        cls,
        name_or_path: str | os.PathLike[str],
        *,
        revision: str | None = None,
        token: str | None = None,
        trust_remote_code: bool = False,
        data_root: str | os.PathLike[str] | None = None,
    ) -> "OceanData":
        """The data a pretrained emulator was built for, from a Hugging Face Hub
        repo or a local directory: its variables, statistics, masks and splits.

        Its locations are read as the repo's config writes them, relative ones
        against ``data_root`` (the working directory by default). Needs
        ``pip install "samudra[hf]"``; see ``samudra.hub``.
        """
        from samudra.hub import load_data

        return load_data(
            name_or_path,
            revision=revision,
            token=token,
            trust_remote_code=trust_remote_code,
            data_root=data_root,
        )

    def __post_init__(self) -> None:
        if not self.strides:
            raise ValueError("need at least one stride")

    @property
    def layout(self) -> DataLayout:
        return self.bundle.data_layout

    @property
    def in_channels(self) -> int:
        """Channels a network takes: the input history of state, then forcing.

        The network's ``prognostic`` input has ``input_steps`` states of the
        prognostic variables, and ``forcing`` the boundary variables at each
        of those steps; this is their sum, as an input layer sees them stacked.
        """
        layout = self.layout
        variables = len(layout.prognostic_var_names) + len(layout.boundary_var_names)
        return self.input_steps * variables

    @property
    def out_channels(self) -> int:
        """Channels a network returns: ``output_steps`` prognostic states."""
        return self.output_steps * len(self.layout.prognostic_var_names)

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

    def context(self, source: CanonicalSource | None = None) -> StepContext:
        """The ``StepContext`` every step of ``source``'s batches shares: its
        geometry, what each channel is, and its grid's axes.

        ``source`` defaults to the first training source. A batch carries its
        own as ``batch.ctx``; this is for code that builds a context without
        one, such as a test or a notebook calling a loss.
        """
        source = self.primary_source if source is None else source
        return step_context(
            source,
            source,
            self.layout.prognostic_var_names,
            self.layout.boundary_var_names,
            input_steps=self.input_steps,
            output_steps=self.output_steps,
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
        """Samples of ``window`` from every source at every stride.

        Ocean data holds only states and forcing, so it refuses a window
        whose start needs inputs (``Window.start_inputs``); a task's own
        ``TrainerData`` supplies them.
        """
        if window.start_inputs:
            raise ValueError(
                f"OceanData can't supply start inputs {list(window.start_inputs)}; "
                "train an emulator that declares them on data of its own"
            )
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
        stage: TrainStage,
        val_batch_size: int,
        device: torch.device,
        seed: int,
        distributed: "DistributedConfig | None" = None,
    ) -> Loaders:
        """Shuffled training batches of ``window`` for ``stage``, in batches of
        ``stage.batch_size``, and one-step validation ones.

        Each batch holds samples of one preparation policy, which both Torch
        collation and the native loader require. With ``distributed``, each
        rank gets its own share.
        """
        train_windows = self.training_windows(window)
        val_windows = self.validation_windows(window.inputs)
        train_sampler = self._train_sampler(
            train_windows,
            batch_size=stage.batch_size,
            seed=seed,
            distributed=distributed,
        )
        val_sampler: Sampler
        if distributed is not None:
            assert distributed.world_size is not None
            assert distributed.rank is not None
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

    def train_batches(
        self,
        window: Window,
        *,
        batch_size: int,
        seed: int,
        distributed: "DistributedConfig | None" = None,
    ) -> int:
        """How many training batches of ``window`` each rank's loader gives an
        epoch, without building the loader.
        """
        return len(
            self._train_sampler(
                self.training_windows(window),
                batch_size=batch_size,
                seed=seed,
                distributed=distributed,
            )
        )

    @staticmethod
    def _train_sampler(
        train_windows: list[TrainingWindows],
        *,
        batch_size: int,
        seed: int,
        distributed: "DistributedConfig | None",
    ) -> Sampler:
        if distributed is not None:
            assert distributed.world_size is not None
            assert distributed.rank is not None
            return DistributedEquivalenceGroupBatchSampler(
                datasets=train_windows,
                batch_size=batch_size,
                num_replicas=distributed.world_size,
                rank=distributed.rank,
                shuffle=True,
                drop_last=True,
                seed=seed,
            )
        return EquivalenceGroupBatchSampler.from_datasets(  # type: ignore
            datasets=train_windows,
            batch_size=batch_size,
            shuffle=True,
            drop_last=True,
            seed=seed,
        )


def om4(
    dataset: str = "om4_twodeg",
    *,
    train: tuple[str, str],
    val: tuple[str, str],
    prognostic: str = "thermo_dynamic_all",
    forcing: str = "tau_hfds",
    input_steps: int = 1,
    output_steps: int = 1,
    strides: Sequence[int] = (1,),
    loading: "DataLoadingConfig | None" = None,
    location: "str | os.PathLike | Location | None" = None,
    means: "str | os.PathLike | Location | None" = None,
    stds: "str | os.PathLike | Location | None" = None,
) -> OceanData:
    """OM4 training data, streamed from the public bucket or read from a copy.

    ``dataset`` names a published dataset (``om4_twodeg``, ``om4_onedeg``,
    ``om4_halfdeg``, ``om4_quarterdeg``, or a ``_filter`` variant; see
    ``docs/data.md``), read anonymously over S3. ``location`` reads a copy
    instead: a local Zarr store, or any location a YAML config accepts. The
    normalization statistics default to the stores beside the data
    (``OM4_means.zarr`` and ``OM4_stds.zarr`` for ``OM4.zarr``); ``means`` and
    ``stds`` point elsewhere.

    ``train`` and ``val`` are inclusive ``(start, end)`` dates. ``prognostic``
    and ``forcing`` choose the variable sets by key (see
    ``samudra.constants``), and ``input_steps`` and ``output_steps`` the states
    per model call. ``loading`` is a ``data.loading`` config; it defaults to
    worker processes on the CPU.
    """
    from samudra.config import (
        CpuDataLoadingConfig,
        DataConfig,
        Om4DataSourceConfig,
        Om4TimeConfig,
    )
    from samudra.utils.location import LocalLocation, S3Location

    def resolve(where):
        if where is None or not isinstance(where, (str, os.PathLike)):
            return where
        return LocalLocation(path=Path(where).expanduser().resolve())

    if location is None:
        location = S3Location(
            endpoint_url=PUBLIC_DATA_ENDPOINT,
            anon=True,
            bucket=PUBLIC_DATA_BUCKET,
            path=f"{PUBLIC_DATA_PREFIX}/{dataset}/OM4.zarr",
        )
    source = Om4DataSourceConfig(
        prognostic_vars_key=prognostic,
        boundary_vars_key=forcing,
        train_time=Om4TimeConfig.model_validate({"start": train[0], "end": train[1]}),
        val_time=Om4TimeConfig.model_validate({"start": val[0], "end": val[1]}),
        data_location=resolve(location),
        data_means_location=resolve(means),
        data_stds_location=resolve(stds),
    )
    config = DataConfig(
        sources=[source],
        loading=loading if loading is not None else CpuDataLoadingConfig(),
        input_steps=input_steps,
        output_steps=output_steps,
        strides=list(strides),
    )
    # Every location above is absolute, so the root they resolve against is unused.
    return config.build(LocalLocation(path=Path.cwd()), include_inference=False)
