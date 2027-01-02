# SPDX-FileCopyrightText: 2026 Samudra Authors
#
# SPDX-License-Identifier: Apache-2.0

import logging
import time
from collections.abc import Iterator, Mapping, Sequence
from concurrent.futures.thread import ThreadPoolExecutor
from dataclasses import dataclass
from typing import ClassVar, Literal, Protocol, final

import numpy as np
import torch
import xarray as xr
from jaxtyping import Int
from torch.utils.data import Dataset
from xarray.coding.times import encode_cf_datetime

from samudra.constants import (
    Boundary,
    BoundaryVarNames,
    Prognostic,
    PrognosticVarNames,
    RolloutStep,
    TimeIndices,
)
from samudra.geometry import Geometry
from samudra.utils.ctx import BatchGrid, StepContext
from samudra.utils.data import (
    BatchPreprocessor,
    CanonicalReadRequest,
    CanonicalSource,
    LoadStats,
)
from samudra.utils.device import using_gpu
from samudra.utils.logging import elapsed
from samudra.utils.train_progress import BatchCounts
from samudra.variables import Variables, VariableView

logger = logging.getLogger(__name__)


def step_context(
    input_source: CanonicalSource,
    label_source: CanonicalSource,
    prognostic_var_names: Sequence[str],
    boundary_var_names: Sequence[str],
    *,
    input_steps: int,
    output_steps: int,
) -> StepContext:
    """The context every step of these sources' batches shares.

    Its geometry is the label source's grid, the grid the emulator predicts
    on. Each depth level's wet mask is the mask of the prognostic channels on
    that level, which a source reads from the store's per-level masks. A
    level that no prognostic channel has (``so_0`` and ``so_2`` without
    ``so_1``) has no mask to read, and is all dry here; no channel uses it.
    """
    variables = Variables.of(
        prognostic=prognostic_var_names,
        forcing=boundary_var_names,
        input_steps=input_steps,
        output_steps=output_steps,
    )
    levels = VariableView.of(prognostic_var_names, steps=1).levels
    by_level = {level: channel for channel, level in reversed(list(enumerate(levels)))}
    mask = label_source.masks.prognostic
    for channel, level in enumerate(levels):
        if not torch.equal(mask[channel], mask[by_level[level]]):
            raise ValueError(
                f"prognostic channels {by_level[level]} and {channel} are both on "
                f"depth level {level} but have different wet masks"
            )
    dry = torch.zeros_like(mask[0])
    depth = max(levels) + 1
    wet = torch.stack(
        [mask[by_level[level]] if level in by_level else dry for level in range(depth)]
    )
    layout = label_source.data_layout
    lat, lon = label_source.resolution
    geometry = Geometry.from_grid(
        lat=lat,
        lon=lon,
        wet=wet,
        thickness=layout.depth_thickness[:depth],
        grid_type=layout.grid_type,
    )
    return StepContext(
        geometry=geometry,
        variables=variables,
        grid=BatchGrid(input_source.resolution, label_source.resolution),
    )


class InferenceDataset(Dataset):
    """Dataset of overlapping windows used for autoregressive inference.

    Each window contains ``input_steps`` historical states followed by
    ``output_steps`` target states. Consecutive windows advance by
    ``output_steps`` so that every model output becomes the newest part of the
    next input history. For example::

        input_steps=1, output_steps=1: [0 | 1], [1 | 2], [2 | 3]
        input_steps=2, output_steps=2: [0, 1 | 2, 3], [2, 3 | 4, 5]
        input_steps=2, output_steps=1: [0, 1 | 2], [1, 2 | 3], [2, 3 | 4]

    The values before ``|`` are inputs and those after it are targets.
    """

    @elapsed
    def __init__(
        self,
        source: CanonicalSource,
        prognostic_var_names,
        boundary_var_names,
        input_steps,
        output_steps,
        normalize_before_mask,
        masked_fill_value,
        long_rollout,
    ):
        super().__init__()
        # NOTE: Keep tensors on CPU during initialization. This allows the dataset
        # to be passed between DataLoader worker processes. Call to(device) before
        # using the dataset for inference.

        self.input_steps = input_steps
        self.output_steps = output_steps
        if not 1 <= self.output_steps <= self.input_steps:
            raise ValueError(
                f"output_steps must be between 1 and {self.input_steps}, "
                f"got {self.output_steps}"
            )
        self.prognostic_var_names = tuple(prognostic_var_names)
        self.boundary_var_names = tuple(boundary_var_names)

        self.num_prognostic_channels = self.input_steps * len(prognostic_var_names)
        self.num_output_channels = self.output_steps * len(prognostic_var_names)
        self.input_resolution = source.resolution
        self._device = torch.device("cpu")
        self._source = source
        self._times = source.time
        self.preprocessor = BatchPreprocessor(
            source,
            self.prognostic_var_names,
            self.boundary_var_names,
            normalize_before_mask=normalize_before_mask,
            masked_fill_value=masked_fill_value,
        )

        window_size = self.input_steps + self.output_steps
        num_windows = (source.time.size - window_size) // self.output_steps + 1
        if num_windows <= 0:
            rolling_values = np.empty((0, window_size), dtype=int)
        else:
            starts = np.arange(num_windows) * self.output_steps
            rolling_values = starts[:, None] + np.arange(window_size)[None, :]
        self.rolling_indices = xr.DataArray(
            rolling_values,
            dims=["window_dim", "time"],
        )

        if long_rollout:
            logger.info(
                f"Long rollout will use input at time {source.time.values[0]} and produce"
                f" output at {source.time.values[self.input_steps]}"
            )

        self.wet_label = source.masks.prognostic_for_steps(self.output_steps)
        self.size = len(self.rolling_indices)

        if using_gpu():
            self.wet_label = self.wet_label.pin_memory()

        # Inference only currently supports the same output resolution as the input
        # resolution.
        self.ctx = step_context(
            source,
            source,
            self.prognostic_var_names,
            self.boundary_var_names,
            input_steps=self.input_steps,
            output_steps=self.output_steps,
        )

    def __len__(self):
        return self.size

    def to(self, device: torch.device) -> "InferenceDataset":
        """Move the dataset's context tensors to the specified device.

        Call this before using the dataset for inference to ensure tensors
        are on the correct device (GPU).
        """
        self.ctx = self.ctx.to(device)
        self._device = device
        self.wet_label = self.wet_label.to(device, non_blocking=True)
        return self

    @property
    def initial_prognostic(self):
        x_index = self._get_x_index(0)
        data_in = self._get_prognostic(x_index)
        return data_in

    def inference_target(self, step: int | slice):
        x_index = self._get_x_index(step)
        label = self._get_label(x_index)
        return label

    def get_initial_input(self) -> tuple[Prognostic, Boundary]:
        prog, boundary, _ = self.__getitem__(0)
        return prog, boundary

    def get_target_time(self, start_step: int, num_steps: int):
        x_index = self._get_x_index(start_step)
        batch_index = x_index.values[0]
        start_target_index = batch_index[self.input_steps]

        return self._times.isel(
            time=slice(
                start_target_index,
                start_target_index + num_steps * self.output_steps,
            )
        )

    def step_inputs(self, step: int, names: tuple[str, ...]) -> dict[str, torch.Tensor]:
        """The inputs ``names`` for model step ``step``, for a batch of one.

        ``time`` is the times of the states the step predicts, ``(1,
        output_steps)``; see ``SUPPORTED_INPUTS``.
        """
        unsupported = sorted(set(names) - set(SUPPORTED_INPUTS))
        if unsupported:
            raise ValueError(
                f"the data can't supply inputs named {unsupported}; it supplies "
                f"{list(SUPPORTED_INPUTS)}"
            )
        inputs = {}
        if "time" in names:
            times = self.get_target_time(step, 1).values
            inputs["time"] = encode_times(times).unsqueeze(0)
        return inputs

    def get_boundary(self, step: int) -> Boundary:
        """Return boundary at the requested step."""
        x_index = self._get_x_index(step)
        boundary = self._get_boundary(x_index)
        return boundary

    @elapsed(level=logging.DEBUG)
    def __getitem__(self, idx):
        x_index = self._get_x_index(idx)
        data_in_prog = self._get_prognostic(x_index)
        data_in_boundary = self._get_boundary(x_index)
        label = self._get_label(x_index)
        return (data_in_prog, data_in_boundary, label)

    def _get_x_index(self, idx):
        if isinstance(idx, slice):
            if (
                (idx.start is not None and idx.start < 0)
                or (idx.stop is not None and idx.stop < 0)
                or (idx.step is not None and idx.step < 0)
            ):
                raise IndexError("Sorry, negative indexing is not supported!")
            if idx.step is None:
                idx = slice(idx.start, idx.stop, 1)
            if idx.start is None and idx.stop is None:
                idx = slice(0, self.size, idx.step)
            elif idx.start is None:
                idx = slice(0, idx.stop, idx.step)
            elif idx.stop is None:
                idx = slice(idx.start, self.size, idx.step)
        elif isinstance(idx, int):
            if idx < 0:
                raise IndexError("Sorry, negative indexing is not supported!")
            elif idx >= self.size:
                raise IndexError(f"Index {idx} out of range with size {self.size}")
            idx = slice(idx, idx + 1, 1)

        rolling_idx = self.rolling_indices.isel(window_dim=idx)
        x_index = xr.Variable(["window_dim", "time"], rolling_idx)

        return x_index

    def _get_prognostic(self, x_index):
        return self._read_and_prepare(
            x_index.values[:, : self.input_steps],
            channels=self.prognostic_var_names,
            prognostic=True,
        )

    def _get_boundary(self, x_index):
        """
        This function returns the boundary condition for the current time step.

        With multiple input steps, the boundary condition considered is always the
        last input step.
        """
        return self._read_and_prepare(
            x_index.values[:, : self.input_steps],
            channels=self.boundary_var_names,
            prognostic=False,
        )

    def _get_label(self, x_index):
        return self._read_and_prepare(
            x_index.values[:, self.input_steps :],
            channels=self.prognostic_var_names,
            prognostic=True,
        )

    def _read_and_prepare(
        self,
        time_indices: np.ndarray,
        *,
        channels: tuple[str, ...],
        prognostic: bool,
    ) -> torch.Tensor:
        data = torch.from_numpy(self._source.read(time_indices, channels))
        prepare = (
            self.preprocessor.prepare_prognostic
            if prognostic
            else self.preprocessor.prepare_boundary
        )
        return prepare(data, self._device)

    def get_coords_dict(self):
        return self._source.coordinates()


#: The inputs, beyond history and forcing, that training windows can supply to
#: each step. ``time`` is the times of the states the step predicts, ``(batch,
#: output_steps)``, as int64 seconds since 1970-01-01 in the source's own
#: calendar, so it works for no-leap and other model calendars as well.
SUPPORTED_INPUTS = ("time",)


def encode_times(times: np.ndarray) -> torch.Tensor:
    """``times`` (datetime64 or cftime) as int64 seconds since 1970-01-01, in
    their own calendar.
    """
    calendar = getattr(np.asarray(times).flat[0], "calendar", None)
    seconds, _, _ = encode_cf_datetime(
        np.asarray(times), units="seconds since 1970-01-01", calendar=calendar
    )
    return torch.from_numpy(np.asarray(seconds, dtype=np.int64))


def step_times(source: CanonicalSource, time_indices: np.ndarray) -> torch.Tensor:
    """The source's times at ``time_indices``; see ``encode_times``."""
    return encode_times(np.asarray(source.time.values)[np.asarray(time_indices)])


class HostBatch:
    def __init__(self, dataset_id: "TorchTrainDataset.Id"):
        self.dataset_id: TorchTrainDataset.Id = dataset_id
        self.steps: list[RolloutStep] = []
        self.load_stats: LoadStats | None = None

    def append(
        self,
        input_: torch.Tensor,
        boundary: torch.Tensor,
        label: torch.Tensor,
        inputs: Mapping[str, torch.Tensor] | None = None,
    ):
        """Add a prognostic input, forcing, label and other inputs as the last step."""
        self.steps.append(RolloutStep(input_, boundary, label, dict(inputs or {})))

    def pin_memory(self):
        self.steps = [
            RolloutStep(
                step.prognostic.pin_memory(),
                step.forcing.pin_memory(),
                step.label.pin_memory(),
                {name: value.pin_memory() for name, value in step.inputs.items()},
            )
            for step in self.steps
        ]
        return self


class ModelBatch:
    """A single batch of training data.

    A batch holds ``steps``, one ``RolloutStep`` per model call of a window,
    in time order: its input history, forcing, label and any other inputs the
    emulator declared, by name. ``batch[k]`` is step ``k`` and ``len(batch)``
    the window's length. ``ctx`` is what stays the same at every step: the
    grid and masks, passed to the emulator and the loss. ``start_inputs``
    holds what the emulator's ``start`` declared it needs once per window
    (``Emulator.start_inputs``), by name, each with a leading batch axis;
    rollouts pass them to ``start`` as keyword arguments. It is empty unless
    the emulator declared some.
    """

    def __init__(self, ctx: StepContext):
        self.ctx = ctx
        self.steps: list[RolloutStep] = []
        self.start_inputs: dict[str, torch.Tensor] = {}
        self.load_stats: LoadStats | None = None

    def append(
        self,
        prognostic_input: Prognostic,
        boundary_input: Boundary,
        label: Prognostic,
        inputs: Mapping[str, torch.Tensor] | None = None,
    ) -> None:
        """Add another RolloutStep as a new step."""
        self.steps.append(
            RolloutStep(prognostic_input, boundary_input, label, dict(inputs or {}))
        )

    def get_initial_input(self) -> tuple[Prognostic, Boundary]:
        return self.get_input(0)

    def get_input(self, step: int) -> tuple[Prognostic, Boundary]:
        return self.steps[step].prognostic, self.steps[step].forcing

    def get_label(self, step: int) -> Prognostic:
        return self.steps[step].label

    def __getitem__(self, step: int) -> RolloutStep:
        return self.steps[step]

    def __len__(self) -> int:
        return len(self.steps)

    def __iter__(self):
        return iter(self.steps)

    def repeat_interleave(self, repeats: int) -> "ModelBatch":
        """The batch with each window repeated ``repeats`` times on the batch
        axis, its copies together: window ``w``'s are rows ``w * repeats`` to
        ``(w + 1) * repeats - 1`` of every tensor of every step.

        An ensemble objective rolls the repeated batch out as members, and
        folds a result back with ``x.unflatten(0, (-1, repeats))``. The
        context is shared, so it must be one every window shares (its
        tensors' leading axis is 1); ``load_stats`` and ``counts`` stay the
        loaded batch's concern, not this copy's.
        """
        if isinstance(repeats, bool) or not isinstance(repeats, int) or repeats < 1:
            raise ValueError(f"repeats must be a positive int, got {repeats!r}")
        if self.ctx.geometry.windows != 1:
            raise NotImplementedError(
                "repeating a batch whose context has a row per window (tiles) "
                "isn't supported yet: the context would need repeating too"
            )

        def repeat(x: torch.Tensor) -> torch.Tensor:
            return x.repeat_interleave(repeats, 0)

        repeated = ModelBatch(self.ctx)
        for step in self.steps:
            repeated.append(
                repeat(step.prognostic),
                repeat(step.forcing),
                repeat(step.label),
                {name: repeat(value) for name, value in step.inputs.items()},
            )
        repeated.start_inputs = {
            name: repeat(value) for name, value in self.start_inputs.items()
        }
        return repeated

    def record_stream(self, stream: torch.cuda.Stream) -> None:
        """Keep batch storage alive until work queued on ``stream`` completes."""
        for tensor in self.ctx.tensors():
            tensor.record_stream(stream)
        for step in self.steps:
            for tensor in step.tensors():
                tensor.record_stream(stream)
        for tensor in self.start_inputs.values():
            tensor.record_stream(stream)

    def counts(self, world_size: int) -> BatchCounts:
        """How much data this batch holds, summed over ``world_size`` ranks.

        Every step's label is one model example for each sample, on the
        output grid; the input grid is the grid of the steps' inputs.
        """
        local_batch_size, output_channels, *output_grid = self.get_label(0).shape
        sample_windows = local_batch_size * world_size
        model_examples = sample_windows * len(self)
        output_grid_cells = model_examples * output_grid[0] * output_grid[1]
        return BatchCounts(
            sample_windows=sample_windows,
            model_examples=model_examples,
            output_grid_cells=output_grid_cells,
            target_values=output_grid_cells * output_channels,
            input_grid=(
                self.ctx.grid.input_resolution_cpu[0].shape[0],
                self.ctx.grid.input_resolution_cpu[1].shape[0],
            ),
            output_grid=(output_grid[0], output_grid[1]),
        )


class TrainBatch(Protocol):
    """What the trainer needs of a training batch; the objective reads the rest.

    A ``ModelBatch`` is one. A data loader may yield a batch type of its own
    when a ``ModelBatch`` can't hold what a step needs (two grids, say), with
    an objective that reads that type. The trainer passes the batch to the
    objective and the callbacks as it is, and needs only two things of it:

    - ``load_stats``, how long the batch took to load, or ``None`` if unknown,
      in which case the batch's logs leave out ``train/batch/data_load_time``;
    - ``counts(world_size)``, how much data it holds summed over
      ``world_size`` ranks, for the ``progress/*`` metrics (see
      ``BatchCounts``).

    It is a protocol: a class with these members is one, without subclassing.
    """

    @property
    def load_stats(self) -> LoadStats | None: ...

    def counts(self, world_size: int) -> BatchCounts: ...


class TrainBatchLoader[B: TrainBatch](Protocol):
    """Training-loop contract shared by Torch and native batch loaders: an
    iterable of batches of type ``B`` with a length, which can be reshuffled for
    an epoch and closed.

    The library's loaders yield ``ModelBatch``es; a loader of one's own may
    yield another ``TrainBatch``.
    """

    def __iter__(self) -> Iterator[B]: ...

    def __len__(self) -> int: ...

    def set_epoch(self, epoch: int) -> None: ...

    def close(self) -> None: ...


def close_pytorch_dataloader(dataloader: torch.utils.data.DataLoader) -> None:
    """Deterministically stop persistent workers created by a PyTorch loader."""
    iterator = dataloader._iterator
    if iterator is not None:
        shutdown_workers = getattr(iterator, "_shutdown_workers", None)
        if shutdown_workers is not None:
            shutdown_workers()
        dataloader._iterator = None


@dataclass(frozen=True)
class BatchReadUse:
    """One canonical source read and its model-facing preparation policy."""

    source: CanonicalSource
    request: CanonicalReadRequest
    mask: torch.Tensor
    role: Literal["input", "boundary", "label"]


@dataclass(frozen=True)
class BatchReadStep:
    input: BatchReadUse
    boundary: BatchReadUse
    label: BatchReadUse


@dataclass(frozen=True)
class BatchReadPlan:
    """Storage-independent reads for a homogeneous batch and full rollout."""

    dataset_id: str
    steps: tuple[BatchReadStep, ...]


class TrainingWindows:
    """Training-window semantics shared by sample and native batch readers."""

    def __init__(
        self,
        input_source: CanonicalSource,
        label_source: CanonicalSource | None,
        prognostic_var_names: PrognosticVarNames,
        boundary_var_names: BoundaryVarNames,
        input_steps: int,
        output_steps: int,
        steps: int,
        normalize_before_mask: bool,
        masked_fill_value: float,
        stride: int = 1,
        windows_id: str | None = None,
        inputs: tuple[str, ...] = (),
    ) -> None:
        unsupported = sorted(set(inputs) - set(SUPPORTED_INPUTS))
        if unsupported:
            raise ValueError(
                f"the data can't supply inputs named {unsupported}; it supplies "
                f"{list(SUPPORTED_INPUTS)}"
            )
        self.inputs = tuple(inputs)
        self.id = windows_id or f"TrainingWindows_{id(self)}"
        self.input_source = input_source
        self.label_source = label_source or input_source
        self.input_steps = input_steps
        self.output_steps = output_steps
        if not 1 <= self.output_steps <= self.input_steps:
            raise ValueError(
                f"output_steps must be between 1 and {self.input_steps}, "
                f"got {self.output_steps}"
            )
        self.steps = steps
        self.stride = stride
        self.normalize_before_mask = normalize_before_mask
        self.masked_fill_value = masked_fill_value
        self.prognostic_var_names = tuple(prognostic_var_names)
        self.boundary_var_names = tuple(boundary_var_names)
        self.num_prognostic_channels = input_steps * len(prognostic_var_names)
        self.num_output_channels = output_steps * len(prognostic_var_names)
        self.num_boundary_channels = input_steps * len(boundary_var_names)
        if not np.array_equal(self.input_source.time, self.label_source.time):
            raise ValueError("Input and label sources have different time slices")

        total_times = input_steps + output_steps
        num_windows = input_source.time.size - (total_times - 1) * stride
        indices = xr.DataArray(np.arange(num_windows), dims=["window"])
        offsets = xr.DataArray(np.arange(total_times), dims=["time"])
        self.rolling_indices: Int[xr.DataArray, "window time"] = (
            indices + stride * offsets
        )
        self.input_prognostic_mask = input_source.masks.prognostic
        self.label_prognostic_mask = self.label_source.masks.prognostic
        self.boundary_mask = input_source.masks.boundary
        self.ctx = step_context(
            input_source,
            self.label_source,
            self.prognostic_var_names,
            self.boundary_var_names,
            input_steps=input_steps,
            output_steps=output_steps,
        )
        self.size = (
            input_source.time.size
            - steps * output_steps * stride
            - (input_steps - 1) * stride
        )

    def __len__(self) -> int:
        return self.size

    @property
    def sources(self) -> tuple[CanonicalSource, ...]:
        if self.label_source is self.input_source:
            return (self.input_source,)
        return self.input_source, self.label_source

    @property
    def batch_compatibility_key(self) -> str:
        """Preserve the current homogeneous dataset-ID batching contract."""
        return self.id

    def window_indices(self, index: int, step: int) -> TimeIndices:
        if index < 0:
            raise IndexError("Negative training-window indices are not supported")
        if index >= len(self):
            raise IndexError("Training-window index out of range")
        window = index + step * self.output_steps * self.stride
        return self.rolling_indices.isel(window=window, drop=True).to_numpy()

    def window_plan(self, indices: list[int]) -> BatchReadPlan:
        """Plan all canonical reads for a batch and full rollout."""
        if not indices:
            raise ValueError("Cannot plan an empty training batch")
        planned_steps = []
        for step in range(self.steps):
            relative = np.stack(
                [self.window_indices(index, step) for index in indices]
            ).astype(np.int64, copy=False)
            current = relative[:, : self.input_steps]
            forecast = relative[:, self.input_steps :]
            planned_steps.append(
                BatchReadStep(
                    input=BatchReadUse(
                        self.input_source,
                        CanonicalReadRequest(current, self.prognostic_var_names),
                        self.input_prognostic_mask,
                        "input",
                    ),
                    boundary=BatchReadUse(
                        self.input_source,
                        CanonicalReadRequest(current, self.boundary_var_names),
                        self.boundary_mask,
                        "boundary",
                    ),
                    label=BatchReadUse(
                        self.label_source,
                        CanonicalReadRequest(forecast, self.prognostic_var_names),
                        self.label_prognostic_mask,
                        "label",
                    ),
                )
            )
        return BatchReadPlan(self.id, tuple(planned_steps))


class BatchPreparer:
    """Rank-local normalization, masking, shaping, and device-static caches."""

    def __init__(self, windows: TrainingWindows) -> None:
        self.windows = windows
        self._input = BatchPreprocessor(
            windows.input_source,
            windows.prognostic_var_names,
            windows.boundary_var_names,
            normalize_before_mask=windows.normalize_before_mask,
            masked_fill_value=windows.masked_fill_value,
        )
        self._label = (
            self._input
            if windows.label_source is windows.input_source
            else BatchPreprocessor(
                windows.label_source,
                windows.prognostic_var_names,
                windows.boundary_var_names,
                normalize_before_mask=windows.normalize_before_mask,
                masked_fill_value=windows.masked_fill_value,
            )
        )
        self._device_ctx: dict[torch.device, StepContext] = {}

    def prepare_host_batch(
        self, host_batch: HostBatch, device: torch.device
    ) -> ModelBatch:
        model_batch = self.new_model_batch(device)
        for step in host_batch.steps:
            model_batch.append(
                self._input.prepare_prognostic(step.prognostic, device),
                self._input.prepare_boundary(step.forcing, device),
                self._label.prepare_prognostic(step.label, device),
                {
                    name: value.to(device, non_blocking=True)
                    for name, value in step.inputs.items()
                },
            )
        model_batch.load_stats = host_batch.load_stats
        return model_batch

    def new_model_batch(self, device: torch.device) -> ModelBatch:
        device_ctx = self._device_ctx.get(device)
        if device_ctx is None:
            device_ctx = self.windows.ctx.to(device)
            self._device_ctx[device] = device_ctx
        return ModelBatch(device_ctx)

    def normalize_and_mask_device_planes(
        self,
        use: BatchReadUse,
        data: torch.Tensor,
        device: torch.device,
    ) -> torch.Tensor:
        """Prepare unique ``(time, variable, lat, lon)`` planes on device."""
        if data.device.type != device.type or (
            device.index is not None and data.device.index != device.index
        ):
            raise ValueError(
                f"Unique ocean planes are on {data.device}; expected {device}"
            )

        preprocessor = self._label if use.role == "label" else self._input
        return preprocessor.prepare_planes(
            data, device, boundary=use.role == "boundary"
        )


@final
class TorchTrainDataset(Dataset[HostBatch]):
    """Adapt training windows to PyTorch's per-sample Dataset interface."""

    type Id = str

    # Shared across all instances within a process. Created lazily on first
    # __getitem__ call so that each DataLoader worker gets its own clean
    # executor.
    _shared_executor: ClassVar[ThreadPoolExecutor | None] = None

    @classmethod
    def _get_executor(cls) -> ThreadPoolExecutor:
        if cls._shared_executor is None:
            cls._shared_executor = ThreadPoolExecutor(
                max_workers=None, thread_name_prefix="concurrent_compute"
            )
        return cls._shared_executor

    @elapsed
    def __init__(self, windows: TrainingWindows, *, concurrent_compute_: bool = False):
        super().__init__()
        self.windows = windows
        self.preparer = BatchPreparer(windows)
        self.id = windows.id
        self._concurrent_compute = concurrent_compute_

    def __len__(self) -> int:
        return len(self.windows)

    @property
    def input_steps(self) -> int:
        return self.windows.input_steps

    @property
    def output_steps(self) -> int:
        return self.windows.output_steps

    @property
    def steps(self) -> int:
        return self.windows.steps

    @property
    def stride(self) -> int:
        return self.windows.stride

    @property
    def prognostic_var_names(self) -> tuple[str, ...]:
        return self.windows.prognostic_var_names

    @property
    def boundary_var_names(self) -> tuple[str, ...]:
        return self.windows.boundary_var_names

    @property
    def sources(self) -> tuple[CanonicalSource, ...]:
        return self.windows.sources

    @property
    def batch_compatibility_key(self) -> str:
        return self.windows.batch_compatibility_key

    @elapsed(level=logging.DEBUG)
    def __getitem__(self, idx: int):
        start_time = time.perf_counter()
        host_batch = HostBatch(self.id)
        plan = self.windows.window_plan([idx])
        for step in plan.steps:
            reads = (step.input, step.boundary, step.label)
            # This adapter reads one sample. Preserve one-dimensional time
            # indexing to avoid Xarray/Dask's more expensive batched indexing.
            if self._concurrent_compute:
                executor = self._get_executor()
                futures = [
                    executor.submit(
                        use.source.read,
                        use.request.time_indices[0],
                        use.request.channels,
                    )
                    for use in reads
                ]
                loaded = [future.result() for future in futures]
            else:
                loaded = [
                    use.source.read(
                        use.request.time_indices[0],
                        use.request.channels,
                    )
                    for use in reads
                ]
            input_, boundary, label = map(torch.from_numpy, loaded)
            inputs = {}
            if "time" in self.windows.inputs:
                inputs["time"] = step_times(
                    step.label.source, step.label.request.time_indices[0]
                )
            host_batch.append(input_, boundary, label, inputs)
        host_batch.load_stats = LoadStats(time.perf_counter() - start_time)

        return host_batch

    def to_model_batch(self, host_batch: HostBatch, device: torch.device) -> ModelBatch:
        """Convert HostBatch to ModelBatch, moving tensors to the specified device.

        Args:
            host_batch: CPU data from worker process
            device: Target device (typically GPU) to move tensors to

        Returns:
            ModelBatch with tensors on the target device
        """
        return self.preparer.prepare_host_batch(host_batch, device)


@final
class TorchBatchLoader:
    """Wrapper around a torch DataLoader that handles GPU post-processing.

    This class wraps a DataLoader[HostBatch] and converts the raw data
    to ModelBatch by applying GPU-based normalization and masking. This allows
    the data loading process to handle I/O while the main process handles
    GPU operations.

    Since the data samples flow from one process to the other, we want to tie
    them back to the dataset they came from which knows how to do that second
    half once they're in the main process which has GPU access set up. To do that,
    each data sample (which could come from a different dataset) has a dataset ID
    -- `datasets` maps from those IDs to the original datasets.
    """

    def __init__(
        self,
        host_loader: torch.utils.data.DataLoader[HostBatch],
        datasets: list[TorchTrainDataset],
        device: torch.device,
    ):
        self._host_loader = host_loader
        self._datasets = {dataset.id: dataset for dataset in datasets}
        self._device = device

    def __iter__(self) -> Iterator[ModelBatch]:
        """Iterate over the dataloader, converting HostBatch to ModelBatch."""
        for host_batch in self._host_loader:
            dataset = self._datasets[host_batch.dataset_id]
            model_batch = dataset.to_model_batch(host_batch, self._device)
            yield model_batch

    def __len__(self) -> int:
        return len(self._host_loader)

    def set_epoch(self, epoch: int) -> None:
        set_epoch = getattr(self._host_loader.batch_sampler, "set_epoch", None)
        if set_epoch is not None:
            set_epoch(epoch)

    def close(self) -> None:
        """Release persistent PyTorch workers owned by this loader."""
        close_pytorch_dataloader(self._host_loader)

    def __getitem__(self, index: int) -> ModelBatch:
        """Access a single item by index, converting HostBatch to ModelBatch.

        Note: This bypasses the DataLoader's sampling/batching and directly accesses
        the underlying dataset for test purposes.
        """
        # Access the underlying dataset directly
        host_batch = self._host_loader.dataset[index]
        # Apply the collate function to add batch dimension (expects a list)
        collate_fn = self._host_loader.collate_fn
        if collate_fn is not None:
            host_batch = collate_fn([host_batch])
        # Get the dataset that created this raw data
        dataset = self._datasets[host_batch.dataset_id]
        # Convert to ModelBatch
        model_batch = dataset.to_model_batch(host_batch, self._device)
        return model_batch

    @property
    def dataset(self):
        return self._host_loader.dataset

    @property
    def sampler(self):
        return self._host_loader.sampler
