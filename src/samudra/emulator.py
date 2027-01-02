# SPDX-FileCopyrightText: 2026 Samudra Authors
#
# SPDX-License-Identifier: Apache-2.0

"""The emulator: a network, plus what turns one forward pass into a forecast."""

import contextlib
import dataclasses
import itertools
import logging
import os
from collections.abc import Callable
from typing import TYPE_CHECKING, Any, ClassVar, Literal, Self, final, get_args

import cftime
import numpy as np
import pandas as pd
import torch
import xarray as xr
from torch.utils import _pytree as pytree

from samudra.constants import Boundary, Prognostic
from samudra.datasets import InferenceDataset
from samudra.targets import Increments, States, Target, describe_saved
from samudra.utils.ctx import StepContext
from samudra.utils.output import ModelInferenceOutput
from samudra.utils.writer import predictions_dataset, unnormalized_predictions

if TYPE_CHECKING:
    from samudra.config import EvalConfig, PretrainedConfig, TrainConfig
    from samudra.data import OceanData


logger = logging.getLogger(__name__)

# The version of the checkpoint layout this code saves. Version 0, saved before
# the emulator existed, stored the network's weights at the top level of the
# model's state; `migrate_checkpoint` reads it.
CHECKPOINT_FORMAT = 1

#: The precision an emulator runs its network in: float32, or bfloat16 mixed
#: precision under autocast.
Precision = Literal["fp32", "bf16"]


@dataclasses.dataclass(frozen=True)
class RolloutState:
    """What a rollout carries from one step to the next.

    ``history`` holds the newest ``input_steps`` states, normalized and stacked
    by time into channels, oldest first: ``(batch, input_steps * channels,
    lat, lon)``. ``memory`` is anything else the emulator carries forward: an
    LSTM's hidden and cell states, say. It is ``None`` for an emulator whose
    next state depends only on the history. Memory is a tensor, or a tuple,
    list or dict of them (what PyTorch calls a pytree), so a rollout can
    detach it from the graph and move it between devices without knowing what
    it holds.

    ``Emulator.start`` makes the first state and ``Emulator.step`` each next
    one. A training loop that changes a state between steps (feeding the next
    step the truth rather than the prediction, say) uses
    ``dataclasses.replace(state, history=...)`` or ``detach``, which keep
    every other field the state has, a subclass's included. ``step`` raises a
    ``ValueError`` on a history that isn't ``input_steps`` states, so a
    replacement of the wrong shape fails before the network runs.
    """

    history: Prognostic
    memory: Any = None

    def detach(self) -> Self:
        """The same state, cut from the autograd graph.

        Gradients of anything computed from the result stop here: they don't
        reach the steps, or the data, that made this state.
        """
        return dataclasses.replace(
            self,
            history=self.history.detach(),
            memory=pytree.tree_map_only(torch.Tensor, torch.Tensor.detach, self.memory),
        )


@dataclasses.dataclass(frozen=True, eq=False)
class ForecastStep:
    """One step of a forecast, as ``Emulator.forecast``'s ``on_step`` sees it.

    ``index`` counts model steps from 0. ``time`` holds the times of the
    states the step predicts (``output_steps`` of them). ``prediction`` is what
    ``Emulator.step`` returned: normalized, depth-stacked channels, for a batch
    of one. ``state`` is the rollout state after the step, memory included.
    Read them; changing them in place changes the forecast.
    """

    index: int
    time: np.ndarray
    prediction: Prognostic
    state: RolloutState


class Emulator(torch.nn.Module):
    """A network, with what turns one forward pass into a forecast.

    The network is any module whose ``forward(prognostic, forcing, ctx)`` maps
    the input history and forcing to the next state. Its inputs are normalized
    and stacked by time into channels, ``(batch, steps * channels, lat,
    lon)``, and it returns ``(batch, output_steps * prognostic_channels, lat,
    lon)``. Keyword inputs to ``step`` (a noise vector, say) pass through to
    the network unchanged. A network doesn't mask land, add a residual or roll
    out.

    The emulator does those, and sets the network's precision: with
    ``precision="bf16"``, ``step`` runs ``predict`` under ``autocast()``, so
    training, validation and forecasts all run the network in bfloat16 mixed
    precision. A module inside the network can opt out locally with
    ``torch.autocast(..., enabled=False)``, as Samudra's output convolution
    does. Code that calls ``network`` itself, outside ``step``, runs it under
    ``autocast()`` to match.

     A rollout begins from ``start``, and each
    ``step`` calls ``predict``, zeroes land in its output, turns the output
    into states through the target (``States`` by default, or ``Increments``
    on the newest input; see ``samudra.targets``) and advances the rollout
    state. To change how an emulator predicts (a sampler, an ensemble, a
    baseline, a recurrent network), override ``predict``, and ``start`` if it
    carries memory or learns its first state; ``step`` is the same for every emulator. ``forecast`` runs
    a free-running rollout from data and returns it in physical units.
    Training rollouts are an objective's job (``samudra.objective.Rollout``).
    """

    #: The data, beyond history and forcing, each step needs (``"time"``, say),
    #: by name. Training, validation and forecasts supply them to ``step`` as
    #: keyword arguments, from each step's ``RolloutStep.inputs``.
    inputs: ClassVar[tuple[str, ...]] = ()

    #: The data ``start`` needs once per window, beyond the input history (a
    #: learned initializer's observations and their masks, say), by name.
    #: Training supplies them to ``start`` as keyword arguments, from the
    #: batch's ``start_inputs``. An emulator that declares any overrides
    #: ``start`` to read them.
    start_inputs: ClassVar[tuple[str, ...]] = ()

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        if "step" in cls.__dict__:
            raise TypeError(
                f"{cls.__name__} overrides Emulator.step, which masks land and "
                "applies the target the same way for every emulator: override "
                "predict instead"
            )
        if cls.start_inputs and cls.start is Emulator.start:
            raise TypeError(
                f"{cls.__name__} declares start_inputs {cls.start_inputs} but "
                "doesn't override start, which would ignore them"
            )

    def __init__(
        self,
        network: torch.nn.Module,
        *,
        out_channels: int,
        input_steps: int,
        output_steps: int,
        target: Target | None = None,
        precision: Precision = "fp32",
    ) -> None:
        super().__init__()
        if not 1 <= output_steps <= input_steps:
            raise ValueError(
                "an emulator needs 1 <= output_steps <= input_steps, since each "
                "call's states replace as many in a history of input_steps "
                f"states; got output_steps={output_steps}, input_steps={input_steps}"
            )
        if out_channels % output_steps:
            raise ValueError(
                f"out_channels ({out_channels}) must be output_steps "
                f"({output_steps}) states of the same size"
            )
        if precision not in get_args(Precision):
            raise ValueError(
                f"precision must be one of {get_args(Precision)}, got {precision!r}"
            )
        self.network = network
        self.out_channels = out_channels
        self.input_steps = input_steps
        self.output_steps = output_steps
        self.target: Target = States() if target is None else target
        self.precision: Precision = precision

    @classmethod
    def for_data(
        cls,
        network: torch.nn.Module,
        data: "OceanData",
        *,
        target: Target | None = None,
        precision: Precision = "fp32",
        **settings: Any,
    ) -> Self:
        """An emulator of ``network`` that fits ``data``'s variables and steps.

        It reads the channel counts and steps from ``data``; the
        network should take ``data.in_channels`` and return
        ``data.out_channels``. ``target`` says what the network predicts:
        states by default, or ``Increments.for_data(data)`` for increments on
        the newest input. ``precision`` is ``"fp32"`` or ``"bf16"``; see
        ``autocast``. A subclass's own keyword arguments (a sampler's step
        count, say) pass through ``settings`` to its constructor. The emulator
        doesn't keep ``data``. It fails if the target doesn't suit the data's
        land values (``Target.check_land``).
        """
        target = States() if target is None else target
        target.check_land(data)
        return cls(
            network,
            out_channels=data.out_channels,
            input_steps=data.input_steps,
            output_steps=data.output_steps,
            target=target,
            precision=precision,
            **settings,
        )

    @classmethod
    def from_pretrained(
        cls,
        name_or_path: str | os.PathLike[str],
        *,
        data: "OceanData | None" = None,
        revision: str | None = None,
        token: str | None = None,
        trust_remote_code: bool = False,
        data_root: str | os.PathLike[str] | None = None,
    ) -> "Emulator":
        """A pretrained emulator from a Hugging Face Hub repo or a local directory.

        It is built from the repo's config for its data, holds the repo's
        weights, and is in eval mode. Pass ``data`` (from
        ``OceanData.from_pretrained``) to reuse data already built. A repo whose
        types come from plugin files loads only with ``trust_remote_code=True``,
        since they are code. Needs ``pip install "samudra[hf]"``; see
        ``samudra.hub``.
        """
        from samudra.hub import load_emulator

        emulator = load_emulator(
            name_or_path,
            data=data,
            revision=revision,
            token=token,
            trust_remote_code=trust_remote_code,
            data_root=data_root,
        )
        if not isinstance(emulator, cls):
            raise TypeError(
                f"{name_or_path} builds a {type(emulator).__name__}, not a {cls.__name__}"
            )
        return emulator

    def save_pretrained(
        self,
        directory: str | os.PathLike[str],
        *,
        config: "TrainConfig | EvalConfig | PretrainedConfig",
    ) -> None:
        """Write this emulator to ``directory`` so ``from_pretrained`` can load it.

        ``config`` is the config it was built from (a training, eval or
        pretrained config): its ``data`` and ``model`` sections are saved with
        the weights, and the plugin files its types come from are copied. Needs
        ``pip install "samudra[hf]"``; see ``samudra.hub``.
        """
        from samudra.hub import save_pretrained

        save_pretrained(self, directory, data=config.data, model=config.model)

    def push_to_hub(
        self,
        repo_id: str,
        *,
        config: "TrainConfig | EvalConfig | PretrainedConfig",
        private: bool | None = None,
        token: str | None = None,
        revision: str | None = None,
        commit_message: str = "Upload emulator",
        model_card: str | None = None,
    ) -> str:
        """Upload this emulator to the Hugging Face Hub model repo ``repo_id``.

        It saves as ``save_pretrained`` does, with a model card (``model_card``,
        or a short one naming the model and how to load it). The repo is
        created if needed, with ``private`` applying only then. Returns the
        commit's URL. Needs ``pip install "samudra[hf]"`` and a Hub login
        (``hf auth login``) or ``token``.
        """
        from samudra.hub import push_to_hub

        return push_to_hub(
            self,
            repo_id,
            data=config.data,
            model=config.model,
            private=private,
            token=token,
            revision=revision,
            commit_message=commit_message,
            model_card=model_card,
        )

    def load_checkpoint(self, path: str | os.PathLike[str]) -> Self:
        """Load the weights a training run saved at ``path``, and return self.

        It loads the checkpoint's model weights: a run's ``ckpt.pt`` holds
        its trained weights (and, apart, the EMA's, which this ignores), and
        ``ema_ckpt.pt`` holds the EMA's as the model's. Build the emulator from the run's config and
        data first (``cfg.model.build(data)``), so its parameters match; a
        mismatch raises, naming the keys. Checkpoints from earlier versions of
        samudra load too. The weights move to wherever the emulator is.
        """
        checkpoint = migrate_checkpoint(torch.load(path, map_location="cpu"))
        # Checkpoints saved under DDP by older versions name its wrapper.
        self.load_state_dict(
            {k.removeprefix("module."): v for k, v in checkpoint["model"].items()}
        )
        return self

    @property
    def device(self) -> torch.device:
        """Where the emulator's weights are, and so where it forecasts.

        An emulator with no weights or buffers (a persistence baseline, say)
        runs on the CPU.
        """
        for tensor in itertools.chain(self.parameters(), self.buffers()):
            return tensor.device
        return torch.device("cpu")

    def autocast(self) -> contextlib.AbstractContextManager[Any]:
        """A context that runs the network in the emulator's precision.

        For ``precision="bf16"`` it is ``torch.autocast`` to bfloat16 on the
        emulator's device; for ``"fp32"`` it does nothing, so an autocast the
        caller entered still applies. ``step`` runs ``predict`` inside it. An
        objective that calls ``network`` directly (a diffusion objective's
        denoising loss, say) enters it too, so the network trains in the
        precision it predicts in.
        """
        if self.precision == "fp32":
            return contextlib.nullcontext()
        return torch.autocast(self.device.type, dtype=torch.bfloat16)

    def start(
        self, history: Prognostic | None, ctx: StepContext, **inputs: Any
    ) -> RolloutState:
        """The state a rollout begins from, given its input history.

        An emulator with memory overrides this to build its first memory, from
        the history and the grid. ``inputs`` are the window's ``start_inputs``:
        what the emulator declared in ``start_inputs``, and empty unless it
        declared some. A rollout passes them on, as ``emulator.start(
        batch[0].prognostic, batch.ctx, **batch.start_inputs)``, so a learned
        initializer can read data that isn't a history of states. An override
        reads them from ``inputs``, as ``predict`` does.

        ``history`` is ``None`` when the start inputs replace it: a learned
        initializer that infers the first states from observations has no
        history of states to take. An objective over a task's own batch type,
        whose batches hold no states, passes ``None``; ``Rollout`` and a
        ``ModelBatch`` always have a history. The default start needs one.
        """
        if history is None:
            raise ValueError(
                f"{type(self).__name__} starts from a history of states, but "
                "got None; an emulator whose start inputs replace the history "
                "overrides start"
            )
        return RolloutState(history)

    def predict(
        self,
        state: RolloutState,
        forcing: Boundary,
        ctx: StepContext,
        **inputs: Any,
    ) -> tuple[torch.Tensor, Any]:
        """The next output, in the target's coordinates, and the new memory.

        The default calls the network on the history and keeps the memory as
        it is. ``inputs`` pass through to the network, which raises a
        ``TypeError`` for any it doesn't take. ``step`` masks land in the
        output and decodes it, so an override returns raw output: an emulator
        with no memory returns ``output, state.memory``. ``step`` calls it
        under ``autocast()``, in the emulator's precision.
        """
        return self.network(state.history, forcing, ctx, **inputs), state.memory

    @final
    def step(
        self,
        state: RolloutState,
        forcing: Boundary,
        ctx: StepContext,
        **inputs: Any,
    ) -> tuple[Prognostic, RolloutState]:
        """One model call: the next ``output_steps`` states, and the next state.

        The prediction is normalized. Land is zeroed in ``predict``'s output,
        before the target decodes it, as every model did before the emulator
        existed; so land in the prediction is what the target decodes from
        zero: zero for ``States``, the newest input's land value for
        ``Increments``. Losses and forecasts mask land themselves. Every
        rollout calls this; subclasses override ``predict`` instead.

        ``predict`` runs under ``autocast()``, so an override runs in the
        emulator's precision too; the land mask and the target's decoding run
        outside it, in the output's dtype. It raises a ``ValueError`` before
        the network runs if ``state.history`` isn't ``input_steps`` states.
        """
        self._check_history(state.history)
        with self.autocast():
            predicted = self.predict(state, forcing, ctx, **inputs)
        if not (isinstance(predicted, tuple) and len(predicted) == 2):
            raise TypeError(
                f"{type(self).__name__}.predict returned "
                f"{type(predicted).__name__}, not (output, memory); an emulator "
                "with no memory returns `output, state.memory`"
            )
        output, memory = predicted
        output = torch.where(ctx.label_mask, output, 0.0)
        prediction = self.target.decode(state.history, output)
        history = self.advance_history(state.history, prediction)
        return prediction, RolloutState(history, memory)

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs) -> None:
        """Reject a checkpoint trained with a different target.

        Each target records its kind. Checkpoints from before models recorded
        their head (main's, trained with or without ``pred_residuals: true``)
        have no record, so they load into ``States``, or into unscaled
        ``Increments`` with one output step, which matches the head
        ``pred_residuals: true`` built. That head added each of several output
        steps to the input in the same slot. Any other target was never
        trained before the record existed, so it can't load them.
        """
        key = f"{prefix}target._extra_state"
        if key not in state_dict:
            target = self.target
            kind = target.get_extra_state()["target"]
            if kind not in (States.kind, Increments.kind):
                raise ValueError(
                    "This checkpoint records no target: it was trained before "
                    "targets were recorded, with states or unscaled increments. "
                    f"It can't load into {target.describe()}"
                )
            if isinstance(target, Increments) and (
                target.scale_kind != "none" or target.output_steps != 1
            ):
                raise ValueError(
                    "This checkpoint records no target: it was trained with "
                    "states, or with pred_residuals: true, before targets were "
                    "recorded. Load it with `model.target: states`, or with "
                    "`model.target: increments` and one output step for "
                    "pred_residuals: true, not with "
                    f"{target.describe()} and {target.output_steps} output steps"
                )
            # load_state_dict passes a copy, so the caller's dict is unchanged.
            state_dict[key] = self.target.get_extra_state()
        saved = state_dict[key]
        if saved["target"] != self.target.get_extra_state()["target"]:
            trained_with = describe_saved(saved)
            raise ValueError(
                f"This checkpoint was trained with {trained_with}, but this model "
                f"was configured with {self.target.describe()}: set {trained_with}"
            )
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)

    def loss_coordinates(
        self,
        state: RolloutState,
        prediction: Prognostic,
        label: Prognostic,
        ctx: StepContext,
    ) -> tuple[Prognostic, Prognostic, StepContext]:
        """The loss's arguments: the prediction, label and context, in the
        coordinates the target compares.

        ``state`` is the one the prediction was made from (the state passed
        to ``step``), and ``prediction`` and ``label`` are one call's states,
        ``(batch, output_steps * channels, lat, lon)``. It returns them as the
        target's increments, or as the states themselves for ``States``, with
        the same shape, and the context the loss reads them with. Training
        and validation losses compare these: ``loss_fn(*emulator.
        loss_coordinates(state, prediction, label, ctx))``.
        """
        prediction, label = self.target.loss_coordinates(
            state.history, prediction, label
        )
        return prediction, label, ctx

    def advance_history(self, history: Prognostic, states: Prognostic) -> Prognostic:
        """``history`` moved on by one model call.

        The oldest ``output_steps`` states drop out and ``states`` join as the
        newest, so the result has ``history``'s shape. ``history`` is
        ``input_steps`` states, ``(batch, input_steps * channels, lat, lon)``,
        and ``states`` one call's worth, ``(batch, output_steps * channels,
        lat, lon)``, both normalized and time-major: ``states`` is a
        prediction from ``step``, which advances its history this way, or a
        step's ``label``, which feeds the next step the truth instead (teacher
        forcing). Gradients flow through both inputs. It raises a
        ``ValueError`` if either has another number of channels.
        """
        self._check_history(history)
        if states.shape[1] != self.out_channels:
            raise ValueError(
                f"advance_history takes one model call's states, {self.out_channels} "
                f"channels, but got {states.shape[1]}"
            )
        return torch.cat((history[:, self.out_channels :], states), dim=1)

    def newest(self, states: Prognostic) -> Prognostic:
        """The newest state in ``states``, ``(batch, channels, lat, lon)``.

        ``states`` is any number of prognostic states, normalized and stacked
        by time into channels, oldest first: a history (a ``RolloutState``'s,
        or a ``RolloutStep``'s ``prognostic``), or a call's ``label`` or
        prediction. A state has ``out_channels // output_steps`` channels, and
        the result is the last that many. It raises a ``ValueError`` unless
        ``states`` holds a whole, positive number of states.
        """
        channels = self.out_channels // self.output_steps
        if not states.shape[1] or states.shape[1] % channels:
            raise ValueError(
                f"a state has {channels} channels, but this tensor has "
                f"{states.shape[1]}, which isn't a whole number of states"
            )
        return states[:, -channels:]

    def _check_history(self, history: Prognostic) -> None:
        """Raise unless ``history`` is ``input_steps`` states."""
        expected = self.input_steps * (self.out_channels // self.output_steps)
        if history.shape[1] != expected:
            raise ValueError(
                f"a history holds {self.input_steps} states, {expected} channels, "
                f"but this one has {history.shape[1]}. A history made with "
                "advance_history keeps the right shape"
            )

    def _inference(
        self,
        dataset: InferenceDataset,
        initial: Prognostic | RolloutState,
        steps_completed=0,
        num_steps=None,
        epoch=None,
        on_step: Callable[[ForecastStep], None] | None = None,
    ) -> ModelInferenceOutput:
        """A free-running rollout of ``num_steps`` model steps through ``dataset``,
        for its first sample.

        ``initial`` is an input history to start from, or the ``final_state``
        of an earlier call, to continue a rollout run in chunks with the
        emulator's memory intact. ``forecast`` and rollout validation call
        this; it supplies each step the inputs the emulator declares.
        """
        # `dataset[idx]` returns `(prog, boundary, label)`.
        out_shape = (num_steps, *dataset[0][-1].shape[1:])

        pred_tensor = torch.zeros(out_shape, device=self.device)
        target_time = dataset.get_target_time(steps_completed, num_steps)

        if isinstance(initial, RolloutState):
            state = initial
        else:
            if self.start_inputs:
                raise ValueError(
                    f"{type(self).__name__}'s start needs inputs "
                    f"{list(self.start_inputs)}, which inference from OceanData "
                    "can't supply"
                )
            state = self.start(initial.to(self.device), dataset.ctx)
        for step in range(num_steps):
            logger.info(
                f"Inference [epoch {epoch}]: Rollout step {steps_completed + step} "
                f"of {steps_completed + num_steps - 1}."
            )
            boundary_tensor = dataset.get_boundary(
                steps_completed + step,
            ).to(device=state.history.device)

            inputs = {
                name: value.to(self.device)
                for name, value in dataset.step_inputs(
                    steps_completed + step, self.inputs
                ).items()
            }
            pred, state = self.step(state, boundary_tensor, dataset.ctx, **inputs)

            pred_tensor[step] = pred[0]
            if on_step is not None:
                n = dataset.output_steps
                on_step(
                    ForecastStep(
                        index=step,
                        time=target_time.values[step * n : (step + 1) * n].copy(),
                        prediction=pred,
                        state=state,
                    )
                )

        target_tensor = dataset.inference_target(
            slice(steps_completed, steps_completed + num_steps)
        ).to(device=self.device)

        inference_output = ModelInferenceOutput(
            pred_tensor,
            target_tensor,
            target_time,
            final_state=state,
        )
        return inference_output

    @torch.no_grad()
    def forecast(
        self,
        data: "OceanData",
        steps: int,
        *,
        start: Any = None,
        on_step: Callable[[ForecastStep], None] | None = None,
    ) -> xr.Dataset:
        """A free-running forecast through ``data``'s validation split.

        The forecast starts from the data's state at time ``start``, a time in
        the split: a string naming a period that holds exactly one time (such
        as the day ``"2015-01-03"``), or a datetime matched exactly, read in the
        data's calendar. By default it starts from the first state with enough input
        history before it. It then runs ``steps`` time steps, each prediction
        fed back in and the forcing read from the data, so the first forecast
        time is the one after ``start``.

        It returns the predicted prognostic variables in physical units,
        depth-stacked as the source stores them (``thetao`` over ``time, lev,
        y, x``), with land as NaN and the source's coordinates, so it lines up
        with the truth. It is held in memory. The emulator runs in eval mode
        with its current weights; for a trainer's EMA weights, call it inside
        ``trainer.eval_weights()``.

        ``on_step``, if given, is called after each model step with a
        ``ForecastStep``: the step's prediction and the rollout state after
        it. Use it to watch a forecast as it runs, such as an emulator's
        memory, without changing the emulator. It runs in eval mode, without
        gradients, with tensors on the emulator's device; copy (or ``.item()``)
        what you keep, as an emulator may update its memory in place.
        """
        dataset = data.validation_rollout()
        if steps < 1 or steps % dataset.output_steps:
            raise ValueError(
                f"steps must be a positive multiple of output_steps "
                f"({dataset.output_steps}), got {steps}"
            )
        window = _start_window(dataset, data.validation_source.time, start)
        model_steps = steps // dataset.output_steps
        available = len(dataset) - window
        if model_steps > available:
            raise ValueError(
                f"the validation split has {available * dataset.output_steps} "
                f"steps after the start, fewer than the {steps} asked for"
            )

        # Each module's own mode, so a child kept in eval mode stays there.
        modes = [(module, module.training) for module in self.modules()]
        self.eval()
        try:
            dataset.to(self.device)
            output = self._inference(
                dataset,
                dataset[window][0],
                steps_completed=window,
                num_steps=model_steps,
                on_step=on_step,
            )
        finally:
            for module, training in modes:
                module.training = training

        states = unnormalized_predictions(
            output.prediction, dataset.output_steps, dataset.preprocessor
        )
        return predictions_dataset(
            states.cpu().numpy(),
            output.time,
            coords=dataset.get_coords_dict(),
            data_layout=data.layout,
        )


def _start_window(dataset: InferenceDataset, time: xr.DataArray, start: Any) -> int:
    """The rollout window whose newest input state is at ``start``."""
    if start is None:
        return 0
    index = time.indexes["time"]
    if isinstance(index, xr.CFTimeIndex) and not isinstance(
        start, (str, cftime.datetime)
    ):
        # A datetime, numpy or pandas time names the same fields in the data's
        # calendar (OM4's is Julian).
        stamp = pd.Timestamp(start)
        start = index.date_type(
            stamp.year,
            stamp.month,
            stamp.day,
            stamp.hour,
            stamp.minute,
            stamp.second,
            stamp.microsecond,
        )
    try:
        selected = time.sel(time=start)
    except KeyError:
        raise ValueError(
            f"start {start!r} is not a time in the validation split, which runs "
            f"from {time.values[0]} to {time.values[-1]}"
        ) from None
    # A string names a period, such as a day, and must hold exactly one time.
    if selected.ndim:
        if selected.size != 1:
            raise ValueError(
                f"start {start!r} matches {selected.size} times in the validation "
                "split; give one time"
            )
        selected = selected.isel(time=0)
    index = int(np.flatnonzero(time.values == selected.values)[0])
    # Window k's inputs are times k * output_steps onward, input_steps of them.
    offset = index - (dataset.input_steps - 1)
    if offset < 0 or offset % dataset.output_steps:
        raise ValueError(
            f"cannot start at {start!r}: a forecast needs {dataset.input_steps} "
            f"input states ending there, at a multiple of output_steps "
            f"({dataset.output_steps}) into the split"
        )
    return offset // dataset.output_steps


def migrate_checkpoint(checkpoint: dict[str, Any]) -> dict[str, Any]:
    """A checkpoint in the layout this code loads, from any layout it has saved.

    Format 0, saved before the emulator existed, stored the network's weights
    at the top level of the model's state (``unet.*``, ``decoder.*``); format 1
    stores them under ``network.``. Format 0 recorded a residual head as
    ``residual._extra_state`` and whether there was one as the model's
    ``_extra_state``; format 1 records the target as ``target._extra_state``.
    The EMA names its weights after the parameters with the dots removed, so ``unetlayers0...`` (or, from older
    trackers under DDP, ``moduleunetlayers0...``) becomes
    ``networkunetlayers0...``. The optimizer keys its state by parameter
    position, which is unchanged, and the loss state has no parameter names.
    """
    version = checkpoint.get("format_version", 0)
    if version == CHECKPOINT_FORMAT:
        return checkpoint
    if version != 0:
        raise ValueError(
            f"This checkpoint has format {version}; this version of samudra reads "
            f"formats 0 to {CHECKPOINT_FORMAT}. Load it with a newer samudra"
        )
    migrated = dict(checkpoint)
    model = {key.removeprefix("module."): v for key, v in checkpoint["model"].items()}
    if "residual_scale" in model:
        raise ValueError(
            "This checkpoint saved its residual scale as residual_scale, as "
            "the Δ-norm experiment branches did; this version can't load it. "
            "Evaluate it with the code it was trained with"
        )
    marker = model.pop("_extra_state", None)
    head = model.pop("residual._extra_state", None)
    migrated["model"] = {f"network.{key}": value for key, value in model.items()}
    if head is not None:
        migrated["model"]["target._extra_state"] = {"target": "increments", **head}
    elif marker is not None:
        migrated["model"]["target._extra_state"] = {"target": "states"}
    ema = checkpoint.get("ema")
    if ema is not None and (ema_params := ema.get("ema_params")) is not None:
        migrated["ema"] = {
            **ema,
            "ema_params": {
                # Older trackers kept DDP's prefix, without its dot.
                "network" + name.removeprefix("module"): value
                for name, value in ema_params.items()
            },
        }
    migrated["format_version"] = CHECKPOINT_FORMAT
    return migrated
