# SPDX-FileCopyrightText: 2027 Samudra Authors
# SPDX-License-Identifier: Apache-2.0
"""What the six-hour and five-day observation tasks share.

- The networks: ``samudra.models.surface_initialized``'s, with a history
  length, tasks and forcing widths of their own (``NetworkConfig``).
- ``ObsContext``, a ``sam.StepContext`` extension carrying the batch's task and
  each state channel's loss weights.
- ``ObservationEmulator``, a ``sam.Emulator`` whose network is the evolution
  network and which owns the initializer that makes a rollout's first state,
  and each task's forcing encoder.
- ``load_reference_checkpoint``, for checkpoints of the reference code's
  ``SurfaceInitializedModel``.
- ``PlanLoader``, which reads a plan of examples in worker processes, and the
  callbacks both tasks use (``PostTraining``, ``JsonLines``).
"""

from __future__ import annotations

import contextlib
import dataclasses
import functools
import json
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path
from typing import Any, ClassVar, Literal

import torch
import torch.distributed as dist
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint

import samudra as sam
from samudra.config import UNetBackboneConfig
from samudra.config_base import BaseConfig
from samudra.models.surface_initialized import (
    ERA5_ENCODER_WIDTH,
    Evolution,
    HistoryInitializer,
    make_unet,
)
from samudra.objective import Window
from samudra.observations.constants import (
    CONTEXT_CHANNELS,
    MODEL_FORCING_CHANNELS,
    OBSERVATION_FORCING_CHANNELS,
    STATE_HISTORY_STEPS,
    SURFACE_NAMES,
)
from samudra.observations.replay import ReplayEntry, ReplayPool

Padding = Literal["circular", "constant", "reflect", "replicate"]


def identity_adapters(channels: int, tasks: Sequence[str]) -> nn.ModuleDict:
    """One identity 1x1 projection per task (``surface_initialized``'s
    ``identity_adapters`` fixes the tasks).
    """
    with torch.random.fork_rng(devices=[]):
        adapters = nn.ModuleDict()
        for task in tasks:
            layer = nn.Conv2d(channels, channels, 1)
            nn.init.dirac_(layer.weight)
            assert layer.bias is not None
            nn.init.zeros_(layer.bias)
            adapters[task] = layer
    return adapters


class SurfaceInitializer(HistoryInitializer):
    """``HistoryInitializer`` with a history length and tasks of its own.

    The library's fixes its history at 19 five-day steps and its tasks at OM4
    and observations; the six-hour task takes 29 steps and LLC. ``forward``
    is the library's. Parameter names match, so the reference's checkpoints
    load.
    """

    def __init__(
        self,
        names: Sequence[str],
        backbone: UNetBackboneConfig,
        pad: Padding,
        forcing_channels: int,
        kernel_size: int,
        *,
        history: int,
        tasks: Sequence[str],
    ) -> None:
        nn.Module.__init__(self)
        self.history = history
        self.channels = len(names)
        self.surface = [list(names).index(name) for name in SURFACE_NAMES]
        per_step = 2 * len(SURFACE_NAMES) + forcing_channels
        inputs = history * per_step + CONTEXT_CHANNELS
        self.net = make_unet(
            inputs, STATE_HISTORY_STEPS * self.channels, backbone, pad, kernel_size
        )
        self.input_adapters = identity_adapters(inputs, tasks)


def era5_encoder() -> nn.Module:
    """Maps ERA5's 8 fields to OM4's 3 forcing channels, starting at zero
    forcing (the reference's per-source encoder).
    """
    encoder = nn.Sequential(
        nn.Conv2d(OBSERVATION_FORCING_CHANNELS, ERA5_ENCODER_WIDTH, 1),
        nn.GELU(),
        nn.Conv2d(ERA5_ENCODER_WIDTH, MODEL_FORCING_CHANNELS, 1),
    )
    final = encoder[-1]
    assert isinstance(final, nn.Conv2d) and final.bias is not None
    nn.init.zeros_(final.weight)
    nn.init.zeros_(final.bias)
    return encoder


class NetworkConfig(BaseConfig):
    """The reference's ``model:`` block, with the history and tasks, which the
    reference fixes per task, as settings.

    ``forcing_mode``: ``shared_era5`` forces every task with ERA5's 8 fields;
    ``per_source`` forces simulations with their own 3 (wind stress and heat
    flux) and maps observations' ERA5 to those 3 through a learned encoder.
    """

    backbone: UNetBackboneConfig
    initializer_backbone: UNetBackboneConfig | None = None
    evolution_backbone: UNetBackboneConfig | None = None
    pad: Padding = "circular"
    output_kernel_size: Literal[1, 3] = 1
    activation_checkpointing: bool = True
    history_steps: int
    tasks: tuple[str, ...]
    forcing_mode: Literal["shared_era5", "per_source"]
    residual: Literal["increment_rms"] | None = None
    precision: Literal["fp32", "bf16"] = "fp32"

    def build(
        self, names: Sequence[str], increment_scale: Tensor | None = None
    ) -> ObservationEmulator:
        """``names`` are the state's channels; ``increment_scale`` is q, each
        channel's typical one-step change in normalized units, required
        exactly when ``residual`` is set.
        """
        if (self.residual is None) != (increment_scale is None):
            raise ValueError(
                "model.residual: increment_rms needs the data's increment scale, "
                "and only it does"
            )
        shared = self.forcing_mode == "shared_era5"
        forcing = OBSERVATION_FORCING_CHANNELS if shared else MODEL_FORCING_CHANNELS
        # The reference builds the initializer under a forked RNG when it has its
        # own backbone, so the evolution network's initial weights don't depend
        # on it. Kept, so a run from scratch starts where the reference's does.
        fork = (
            torch.random.fork_rng(devices=[])
            if self.initializer_backbone is not None
            else contextlib.nullcontext()
        )
        with fork:
            initializer = SurfaceInitializer(
                names,
                self.initializer_backbone or self.backbone,
                self.pad,
                forcing,
                self.output_kernel_size,
                history=self.history_steps,
                tasks=self.tasks,
            )
        evolution = Evolution(
            len(names),
            self.evolution_backbone or self.backbone,
            self.pad,
            forcing,
            self.output_kernel_size,
        )
        # As the reference: the ERA5 encoder after the evolution network, then
        # the evolution network's adapters, so initial weights match.
        encoders = nn.ModuleDict(
            {
                task: nn.Identity()
                if shared or task != "observation"
                else era5_encoder()
                for task in self.tasks
            }
        )
        evolution.input_adapters = identity_adapters(
            STATE_HISTORY_STEPS * len(names) + CONTEXT_CHANNELS + forcing,
            self.tasks,
        )
        target = (
            None
            if increment_scale is None
            else sam.targets.Increments(
                scale=increment_scale, output_steps=1, scale_kind="increment_rms"
            )
        )
        return ObservationEmulator(
            evolution,
            initializer,
            encoders,
            names=names,
            tasks=self.tasks,
            forcing_in={
                task: OBSERVATION_FORCING_CHANNELS
                if shared or task == "observation"
                else MODEL_FORCING_CHANNELS
                for task in self.tasks
            },
            target=target,
            activation_checkpointing=self.activation_checkpointing,
            precision=self.precision,
        )


@dataclasses.dataclass(frozen=True, kw_only=True)
class ObsContext(sam.StepContext):
    """What every step of a batch shares, for these tasks.

    - ``task``: which input adapters and forcing encoder the batch's windows
      go through. A batch comes from one source.
    - ``weights``: each state channel's loss weights, ``(1, channels, y, x)``:
      wet area scaled so the largest is 1 (six-hour), or cos(latitude) on wet
      cells (five-day). Their support is each channel's wet mask.

    ``label_mask`` is that support. The library's derives it from the
    geometry's masks by depth level, which can't say that LLC's velocity and
    tracer cells differ at the same level.
    """

    task: str
    weights: Tensor

    @functools.cached_property
    def label_mask(self) -> Tensor:
        return self.weights > 0


# The task each reference source trains (the references' ``exposure`` counts
# updates by source).
SOURCE_TASKS = {
    "obs": "observation",
    "llc": "llc",
    "om4": "om4-family",
    "cm4": "om4-family",
}


class TaskRecord(nn.Module):
    """How many optimizer updates trained each task, saved with the weights.

    An obs-only run never trains its simulation task's adapters, and scores
    through them are meaningless; the emulator refuses to evaluate a task
    that has none.
    """

    def __init__(self, tasks: Sequence[str]) -> None:
        super().__init__()
        self.updates = dict.fromkeys(tasks, 0)

    def get_extra_state(self) -> dict[str, Any]:
        return {"updates": dict(self.updates)}

    def set_extra_state(self, state: dict[str, Any]) -> None:
        if set(state["updates"]) != set(self.updates):
            raise ValueError(
                f"saved tasks {sorted(state['updates'])} differ from {sorted(self.updates)}"
            )
        self.updates = dict(state["updates"])


class ObservationEmulator(sam.Emulator):
    """The evolution network as an emulator, with the initializer that makes
    a rollout's first state.

    A state is two frames of the state's channels. ``initialize`` infers it
    from surface history, in place of ``start``, which takes a history of
    states the observations don't have. ``predict`` runs one step; each step
    needs the position and season planes at its time, passed as the keyword
    input ``context``. Forcing is each task's own (``forcing_in`` channels),
    mapped to the networks' by the task's encoder. With an ``Increments``
    target the network's output is each step's change in units of q.
    """

    inputs: ClassVar[tuple[str, ...]] = ("context",)

    def __init__(
        self,
        evolution: Evolution,
        initializer: SurfaceInitializer,
        forcing_encoders: nn.ModuleDict,
        *,
        names: Sequence[str],
        tasks: Sequence[str],
        forcing_in: dict[str, int],
        target: sam.targets.Target | None,
        activation_checkpointing: bool,
        precision: Literal["fp32", "bf16"] = "fp32",
    ) -> None:
        super().__init__(
            evolution,
            out_channels=len(names),
            input_steps=STATE_HISTORY_STEPS,
            output_steps=1,
            target=target,
            precision=precision,
        )
        self.initializer = initializer
        self.forcing_encoders = forcing_encoders
        self.names = tuple(names)
        self.tasks = tuple(tasks)
        self.forcing_in = dict(forcing_in)
        self.task_record = TaskRecord(self.tasks)
        self.surface = [self.names.index(name) for name in SURFACE_NAMES]
        self.activation_checkpointing = activation_checkpointing

    def _call(self, function: Callable[..., Tensor], *args: Any) -> Tensor:
        """Call a network, keeping activations for backward or recomputing them."""
        if self.training and self.activation_checkpointing and torch.is_grad_enabled():
            return checkpoint(function, *args, use_reentrant=False)
        return function(*args)

    def _check_task(self, ctx: ObsContext) -> None:
        if ctx.task not in self.tasks:
            raise ValueError(f"task {ctx.task!r} is not one of {self.tasks}")
        if not self.training and not self.trained(ctx.task):
            raise ValueError(
                f"task {ctx.task!r} never trained: its scores would be meaningless"
            )

    def trained(self, task: str) -> bool:
        """Whether any optimizer update trained ``task``."""
        return self.task_record.updates[task] > 0

    def record_update(self, task: str) -> None:
        """Count an optimizer update that trained ``task``."""
        self.task_record.updates[task] += 1

    def encode(self, forcing: Tensor, task: str) -> Tensor:
        """A task's forcing as the networks take it; ``(batch, [time,]
        channels, y, x)``.
        """
        if forcing.shape[-3] != self.forcing_in[task]:
            raise ValueError(
                f"{task} forcing has {self.forcing_in[task]} channels, "
                f"got {forcing.shape[-3]}"
            )
        frames = forcing.flatten(0, -4)
        encoded = self.forcing_encoders[task](frames)
        return encoded.unflatten(0, forcing.shape[:-3])

    #: The initializer infers the first states from observed surface history,
    #: so it takes no history of states (``start(None, ctx, **inputs)``).
    start_inputs = ("surface", "forcing", "context", "visible")

    def start(
        self, history: Tensor | None, ctx: sam.StepContext, **inputs: Any
    ) -> sam.RolloutState:
        """The first state, inferred from ``surface`` history where ``visible``.

        ``surface`` and ``visible`` are ``(batch, history, 2, y, x)`` (SST,
        SSH), ``forcing`` ``(batch, history, forcing, y, x)`` and ``context``
        the position and season planes at the last history frame, ``(batch,
        5, y, x)``. Returns a rollout state whose history is the two inferred
        frames, time-major.
        """
        if history is not None:
            raise ValueError(
                "ObservationEmulator infers its first state from surface history: "
                "pass history=None and the start inputs"
            )
        assert isinstance(ctx, ObsContext)
        self._check_task(ctx)
        with self.autocast():
            states = self._call(
                self.initializer,
                inputs["surface"],
                self.encode(inputs["forcing"], ctx.task),
                inputs["context"],
                ctx.label_mask[0],
                inputs["visible"],
                ctx.task,
            )
        return sam.RolloutState(states.flatten(1, 2))

    def predict(
        self,
        state: sam.RolloutState,
        forcing: Tensor,
        ctx: sam.StepContext,
        **inputs: Any,
    ) -> tuple[Tensor, Any]:
        assert isinstance(ctx, ObsContext)
        self._check_task(ctx)
        output = self._call(
            self.network,
            self.states(state),
            self.encode(forcing, ctx.task),
            inputs["context"],
            ctx.label_mask[0],
            ctx.task,
        )
        return output, state.memory

    def states(self, state: sam.RolloutState) -> Tensor:
        """A rollout state's frames, ``(batch, 2, channels, y, x)``."""
        return state.history.unflatten(1, (self.input_steps, len(self.names)))

    def loss_scale(self) -> Tensor | None:
        """Divisor that puts forecast errors in the increments' units: q over
        its geometric mean, so channels are weighted as q weights them while
        the loss keeps a whole-state loss's size. None for whole states.
        """
        target = self.target
        if not isinstance(target, sam.targets.Increments):
            return None
        return target.scale / target.scale.log().mean().exp()


def reference_names(state: dict[str, Any]) -> dict[str, Any]:
    """A reference state dict's keys as the port's emulator names them."""
    return {
        ("network." + key.removeprefix("evolution."))
        if key.startswith("evolution.")
        else key: value
        for key, value in state.items()
    }


def load_reference_checkpoint(
    emulator: ObservationEmulator,
    path: Path,
    *,
    weights: Literal["model", "ema"] = "model",
) -> dict[str, Any]:
    """Load a checkpoint of the reference's ``SurfaceInitializedModel``, and
    return the whole checkpoint.

    ``weights`` picks the trained weights or their exponential moving
    average, which fine-tunes start from. The evolution network becomes the
    emulator's ``network``; the initializer and forcing encoders keep their
    names; the residual head's saved scale must equal the emulator's q. The
    checkpoint's ``exposure`` says which tasks trained. Raises on any other
    missing or extra key.
    """
    saved = torch.load(path, map_location="cpu", weights_only=False)
    state = dict(saved.get("model", saved))
    if weights == "ema":
        averaged = saved["ema"]["ema_params"]
        found = {
            key: averaged[key.replace(".", "")]
            for key in state
            if not key.endswith("_extra_state") and key.replace(".", "") in averaged
        }
        if len(found) != len(averaged):
            raise ValueError(
                f"{path}: {len(averaged)} averaged weights, {len(found)} matched by name"
            )
        state.update(found)
    residual = state.pop("residual._extra_state", None)
    scale = emulator.loss_scale()
    if (residual is None) != (scale is None):
        raise ValueError(
            f"{path} was trained with {'no' if residual is None else 'a'} residual "
            "head, unlike this emulator"
        )
    if residual is not None:
        assert isinstance(emulator.target, sam.targets.Increments)
        if residual["scale_kind"] != emulator.target.scale_kind or not torch.allclose(
            residual["scale"].float(), emulator.target.scale.cpu(), rtol=1e-6, atol=0
        ):
            raise ValueError(f"{path}'s increment scale differs from the data's")
    renamed = reference_names(state)
    renamed["target._extra_state"] = emulator.target.get_extra_state()
    if "exposure" not in saved:
        raise ValueError(f"{path} doesn't record which sources trained it")
    updates = dict.fromkeys(emulator.tasks, 0)
    for source, counts in saved["exposure"].items():
        task = SOURCE_TASKS[source]
        if task not in updates:
            if counts["updates"]:
                raise ValueError(f"{path} trained {source}, a task this emulator lacks")
            continue
        updates[task] += counts["updates"]
    renamed["task_record._extra_state"] = {"updates": updates}
    emulator.load_state_dict(renamed, strict=True)
    return saved


class _PlanDataset[T](torch.utils.data.Dataset):
    def __init__(self, read: Callable[[T], Any], plan: Sequence[T]) -> None:
        self.read, self.plan = read, list(plan)

    def __len__(self) -> int:
        return len(self.plan)

    def __getitem__(self, index: int) -> Any:
        return self.read(self.plan[index])


class PlanLoader[T]:
    """Reads a plan of examples in order, in worker processes, onto ``device``.

    ``read`` turns a planned item into a batch, on the CPU; a batch with a
    ``to`` method is moved to ``device``, others (slots the objective fills)
    pass as they are. ``plan`` gives an epoch's items.
    """

    def __init__(
        self,
        read: Callable[[T], Any],
        plan: Callable[[int], list[T]],
        device: torch.device,
        workers: int,
    ) -> None:
        self.read, self.plan, self.device, self.workers = read, plan, device, workers
        self.epoch = 1

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __len__(self) -> int:
        return len(self.plan(self.epoch))

    def __iter__(self) -> Iterator[Any]:
        loader = torch.utils.data.DataLoader(
            _PlanDataset(self.read, self.plan(self.epoch)),
            batch_size=None,
            shuffle=False,
            num_workers=self.workers,
            pin_memory=self.device.type == "cuda",
            persistent_workers=False,
        )
        for batch in loader:
            yield batch.to(self.device) if hasattr(batch, "to") else batch

    def close(self) -> None:
        pass


@dataclasses.dataclass
class PlanLoaders:
    train: PlanLoader
    val: PlanLoader

    def set_epoch(self, epoch: int) -> None:
        self.train.set_epoch(epoch)

    def close(self) -> None:
        pass


@dataclasses.dataclass(frozen=True)
class UpdatePlan:
    """Where a rank's examples sit in each optimizer update: ``accumulation``
    examples per update across all ranks, of which this rank, ``rank`` of
    ``world_size``, takes its share (``deal``).
    """

    rank: int
    world_size: int
    accumulation: int

    @classmethod
    def of(
        cls, window: Window, stage: sam.TrainStage, distributed: Any, fresh: int
    ) -> UpdatePlan:
        """The plan for ``stage``, one example per batch, checking that the
        window asks only for the start inputs the tasks' batches carry and
        that ``fresh`` examples fit in an update.
        """
        if stage.batch_size != 1:
            raise ValueError("the observation tasks train on one example per batch")
        if unknown := set(window.start_inputs) - set(ObservationEmulator.start_inputs):
            raise ValueError(
                f"the tasks' batches carry no start inputs {sorted(unknown)}"
            )
        rank, world_size = (
            (0, 1)
            if distributed is None
            else (distributed.rank, distributed.world_size)
        )
        accumulation = stage.gradient_accumulation_steps * world_size
        if not 1 <= fresh <= accumulation:
            raise ValueError(
                f"{fresh} fresh examples don't fit in {accumulation} per update"
            )
        return cls(rank, world_size, accumulation)

    def examples(self) -> range:
        return deal(self.accumulation, self.rank, self.world_size)


def deal(accumulation: int, rank: int, world_size: int) -> range:
    """The indices of an update's windows that rank ``rank`` of ``world_size``
    takes: r, r + W, r + 2W and so on, as the reference deals them.
    """
    if accumulation % world_size:
        raise ValueError(
            f"{accumulation} windows per update don't divide among {world_size} ranks"
        )
    return range(rank, accumulation, world_size)


class PostTraining(sam.Callback):
    """Restarts the EMA when post-training begins, after update ``start``.

    The data switches its source mix and the schedule cools the learning
    rate on their own; restarting the EMA needs the trainer's tracker, which
    isn't public.
    """

    def __init__(self, start: int) -> None:
        self.start, self.updates = start, 0

    def on_batch_end(self, trainer: sam.Trainer, end: Any) -> None:
        if end.progress.optimizer_stepped:
            self.updates += 1
            if self.updates == self.start:
                trainer._ema = trainer.ema.build(trainer.model)


class JsonLines(sam.Callback):
    """Appends each optimizer update's logs, and each epoch's, to a file."""

    def __init__(self, path: Path) -> None:
        self.path = path

    def _write(self, record: dict[str, Any]) -> None:
        with self.path.open("a") as f:
            f.write(json.dumps(record, default=float) + "\n")

    def on_batch_end(self, trainer: sam.Trainer, end: Any) -> None:
        if end.progress.optimizer_stepped:
            self._write(end.logs)

    def on_epoch_end(self, trainer: sam.Trainer, end: Any) -> None:
        self._write(end.logs)


class SharedReplay:
    """Replay pools kept identical on every rank: the references' one global
    pool, under data dealt out to ranks.

    An update's examples are numbered across ranks, and the last
    ``accumulation - fresh`` of them replay. ``draw`` makes the whole update's
    draws from its source's pool in that order, the same on every rank, and
    returns the one for an example. After each optimizer update, ``step``
    gathers the update's final states from every rank, orders them by
    example, and adds the previous update's to the pools: update N's states
    can first be drawn in update N + 2, as the references plan. Everything a
    checkpoint holds is therefore the same on every rank.
    """

    def __init__(
        self,
        sources: Sequence[str],
        *,
        seed: int,
        per_month: int,
        max_age: int,
        accumulation: int,
        fresh: int,
    ) -> None:
        self.pools = {
            source: ReplayPool(
                source, seed + i + 1, per_month=per_month, max_age=max_age
            )
            for i, source in enumerate(sources)
        }
        self.fresh, self.replayed = fresh, accumulation - fresh
        # This update's trajectories and the previous update's, not yet drawable,
        # each with its example's number.
        self._pending: list[tuple[int, ReplayEntry]] = []
        self._waiting: list[tuple[int, ReplayEntry]] = []
        self._plan: tuple[int, list[ReplayEntry | None]] | None = None
        self._source: str | None = None
        self._group: Any = None

    def seen(self, source: str) -> None:
        """Record the source of this update's examples."""
        self._source = source

    def draw(self, source: str, update: int, example: int) -> ReplayEntry | None:
        """The state example ``example`` of update ``update`` continues, or
        None if the pool is empty.
        """
        if not self.fresh <= example < self.fresh + self.replayed:
            raise ValueError(f"example {example} of an update doesn't replay")
        self.seen(source)
        self._make_plan(source, update)
        assert self._plan is not None
        return self._plan[1][example - self.fresh]

    def _make_plan(self, source: str, update: int) -> None:
        if self._plan is None or self._plan[0] != update:
            pool = self.pools[source]
            self._plan = (update, [pool.draw(update) for _ in range(self.replayed)])

    def remember(self, example: int, entry: ReplayEntry) -> None:
        self._pending.append(
            (example, dataclasses.replace(entry, states=entry.states.detach().cpu()))
        )

    def step(self, update: int) -> None:
        """After optimizer update ``update``: share its states, and make the
        previous update's drawable.
        """
        if self.replayed == 0:
            return
        # A rank that drew nothing this update still advances the pool's
        # generator as the others did.
        if self._source is not None:
            self._make_plan(self._source, update)
        for _, entry in self._waiting:
            self.pools[entry.source].add(entry)
        gathered = self._gather(self._pending)
        self._waiting = sorted(gathered, key=lambda pair: pair[0])
        self._pending, self._source = [], None

    def _gather(
        self, items: list[tuple[int, ReplayEntry]]
    ) -> list[tuple[int, ReplayEntry]]:
        if not dist.is_available() or not dist.is_initialized():
            return list(items)
        if dist.get_world_size() == 1:
            return list(items)
        if self._group is None:  # every rank reaches its first step together
            self._group = dist.new_group(backend="gloo")
        parts: list[Any] = [None] * dist.get_world_size()
        dist.all_gather_object(parts, list(items), group=self._group)
        return [item for part in parts for item in part]

    def state_dict(self) -> dict[str, Any]:
        return {
            "pools": {name: pool.state_dict() for name, pool in self.pools.items()},
            "waiting": list(self._waiting),
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        for name, pool in self.pools.items():
            pool.load_state_dict(state["pools"][name])
        self._waiting, self._pending, self._plan = list(state["waiting"]), [], None


class ReplayConfig(BaseConfig):
    per_month: int = 2
    max_age: int = 250
