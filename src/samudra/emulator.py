# SPDX-FileCopyrightText: 2026 Samudra Authors
#
# SPDX-License-Identifier: Apache-2.0

"""The emulator: a network, plus what turns one forward pass into a forecast."""

import logging
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
import xarray as xr

from samudra.constants import Boundary, Prognostic
from samudra.datasets import InferenceDataset
from samudra.models.residual import ResidualHead, residual_config_yaml
from samudra.utils.ctx import BatchGrid
from samudra.utils.device import get_device
from samudra.utils.output import ModelInferenceOutput
from samudra.utils.writer import predictions_dataset, unnormalized_predictions

if TYPE_CHECKING:
    from samudra.data import OceanData

logger = logging.getLogger(__name__)

# The version of the checkpoint layout this code saves. Version 0, saved before
# the emulator existed, stored the network's weights at the top level of the
# model's state; `migrate_checkpoint` reads it.
CHECKPOINT_FORMAT = 1


class Emulator(torch.nn.Module):
    """A network, with what turns one forward pass into a forecast.

    The network is any module whose ``forward(prognostic, boundary, grid)``
    maps the current state and forcing to the next state. Its inputs are
    normalized and stacked by time into channels, ``(batch, steps * channels,
    lat, lon)``, and it returns ``(batch, output_steps * prognostic_channels,
    lat, lon)``. A network doesn't mask land, add a residual or roll out.

    The emulator does those: it zeroes land in the network's output, adds an
    optional residual head (predicting increments on the newest input), and
    feeds predictions back in as input history (``advance_history``).
    ``forecast`` runs a free-running rollout from data and returns it in
    physical units; ``inference`` is the tensor-level loop beneath it.
    Training rollouts are an objective's job (``samudra.objective.Rollout``).
    All of them call ``step``.
    """

    def __init__(
        self,
        network: torch.nn.Module,
        *,
        out_channels: int,
        input_steps: int,
        residual: ResidualHead | None = None,
    ) -> None:
        super().__init__()
        if input_steps < 1:
            raise ValueError(f"input_steps must be positive, got {input_steps}")
        self.network = network
        self.out_channels = out_channels
        self.input_steps = input_steps
        # None predicts full states; a head predicts increments on the input.
        self.residual = residual

    @classmethod
    def for_data(
        cls, network: torch.nn.Module, data: "OceanData", *, residual: bool = False
    ) -> "Emulator":
        """An emulator of ``network`` that fits ``data``'s variables and steps.

        It reads the channel counts and input history from ``data``; the
        network should take ``data.in_channels`` and return
        ``data.out_channels``. With ``residual``, the network predicts each
        next state as an unscaled increment on the one before it. The emulator
        doesn't keep ``data``.
        """
        channels = len(data.layout.prognostic_var_names)
        head = None
        if residual:
            head = ResidualHead(
                scale=torch.ones(channels), output_steps=data.output_steps
            )
        return cls(
            network,
            out_channels=data.out_channels,
            input_steps=data.input_steps,
            residual=head,
        )

    def step(
        self, prognostic: Prognostic, boundary: Boundary, ctx: BatchGrid
    ) -> Prognostic:
        """One model call: the next ``output_steps`` states, normalized."""
        network_output = self.network(prognostic, boundary, ctx)
        decodings = torch.where(ctx.label_mask, network_output, 0.0)
        if self.residual is None:
            return decodings
        return self.residual(prognostic, decodings)

    def get_extra_state(self) -> dict[str, bool]:
        # Whether the model predicts increments; the head records which head.
        return {"residual_head": self.residual is not None}

    def set_extra_state(self, state: dict[str, bool]) -> None:
        # Checked in _load_from_state_dict, which also sees the head's record.
        pass

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs) -> None:
        """Reject a checkpoint trained with a different residual setting.

        Checkpoints from before models recorded their head (main's, trained
        with or without ``pred_residuals: true``) have the same keys, so they
        load without a head, or into an unscaled head with one output step,
        where it matches the head ``pred_residuals: true`` built. That head
        added each of several output steps to the input in the same slot.
        """
        marker_key = f"{prefix}_extra_state"
        head_key = f"{prefix}residual._extra_state"
        if f"{prefix}residual_scale" in state_dict:
            raise ValueError(
                "This checkpoint saved its residual scale as residual_scale, as "
                "the Δ-norm experiment branches did; this version can't load it. "
                "Evaluate it with the code it was trained with"
            )
        if marker_key not in state_dict:
            if head_key not in state_dict and self.residual is not None:
                head = self.residual
                if head.scale_kind != "none" or head.output_steps != 1:
                    raise ValueError(
                        "This checkpoint records no residual head: it was trained "
                        "without model.residual, or with pred_residuals: true "
                        "before heads were recorded. Load it without "
                        "model.residual, or with `model.residual: true` and one "
                        "output step for pred_residuals: true, not with "
                        f"{head.describe()} and {head.output_steps} output steps"
                    )
                state_dict[head_key] = head.get_extra_state()
            # load_state_dict passes a copy, so the caller's dict is unchanged.
            state_dict[marker_key] = {"residual_head": head_key in state_dict}
        trained_with_head = state_dict[marker_key]["residual_head"]
        if trained_with_head and self.residual is None:
            trained_with = residual_config_yaml(state_dict[head_key]["scale_kind"])
            raise ValueError(
                f"This checkpoint was trained with {trained_with}, but this model "
                f"has no residual head: set {trained_with}"
            )
        if not trained_with_head and self.residual is not None:
            raise ValueError(
                "This checkpoint was trained without model.residual, but this "
                f"model was configured with {self.residual.describe()}: remove "
                "model.residual"
            )
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)

    def loss_coordinates(
        self, prognostic: Prognostic, prediction: Prognostic, label: Prognostic
    ) -> tuple[Prognostic, Prognostic]:
        """The prediction and label in the units the network predicts.

        These are the residual head's increments, or the states themselves
        without a head. Training and validation losses compare these.
        """
        if self.residual is None:
            return prediction, label
        return (
            self.residual.increments(prognostic, prediction, prediction),
            self.residual.increments(prognostic, prediction, label),
        )

    def advance_history(
        self, prognostic: Prognostic, prediction: Prognostic
    ) -> Prognostic:
        """Drop the oldest predicted span and append the new prediction block."""
        return torch.cat((prognostic[:, self.out_channels :], prediction), dim=1)

    def inference(
        self,
        dataset: InferenceDataset,
        initial_prognostic: torch.Tensor,
        steps_completed=0,
        num_steps=None,
        epoch=None,
    ) -> ModelInferenceOutput:
        # `dataset[idx]` returns `(prog, boundary, label)`.
        out_shape = (num_steps, *dataset[0][-1].shape[1:])

        pred_tensor = torch.zeros(out_shape, device=get_device())
        initial_prognostic = initial_prognostic.to(get_device())
        target_time = dataset.get_target_time(steps_completed, num_steps)

        prog_tensor = initial_prognostic
        for step in range(num_steps):
            logger.info(
                f"Inference [epoch {epoch}]: Rollout step {steps_completed + step} "
                f"of {steps_completed + num_steps - 1}."
            )
            boundary_tensor = dataset.get_boundary(
                steps_completed + step,
            ).to(device=prog_tensor.device)

            pred = self.step(prog_tensor, boundary_tensor, dataset.ctx)

            pred_tensor[step] = pred[0]
            prog_tensor = self.advance_history(prog_tensor, pred)

        target_tensor = dataset.inference_target(
            slice(steps_completed, steps_completed + num_steps)
        ).to(device=get_device())

        inference_output = ModelInferenceOutput(
            pred_tensor,
            target_tensor,
            target_time,
            final_prognostic=prog_tensor,
        )
        return inference_output

    @torch.no_grad()
    def forecast(
        self, data: "OceanData", steps: int, *, start: Any = None
    ) -> xr.Dataset:
        """A free-running forecast through ``data``'s validation split.

        The forecast starts from the data's state at time ``start``, a time in
        the split matched exactly (a string such as ``"2015-01-03"`` or a
        datetime). By default it starts from the first state with enough input
        history before it. It then runs ``steps`` time steps, each prediction
        fed back in and the forcing read from the data, so the first forecast
        time is the one after ``start``.

        It returns the predicted prognostic variables in physical units,
        depth-stacked as the source stores them (``thetao`` over ``time, lev,
        y, x``), with land as NaN and the source's coordinates, so it lines up
        with the truth. It is held in memory. The emulator runs in eval mode
        with its current weights; for a trainer's EMA weights, call it inside
        ``trainer.eval_weights()``.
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

        was_training = self.training
        self.eval()
        try:
            dataset.to(get_device())
            output = self.inference(
                dataset,
                initial_prognostic=dataset[window][0],
                steps_completed=window,
                num_steps=model_steps,
            )
        finally:
            self.train(was_training)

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
    try:
        selected = time.sel(time=start)
    except KeyError:
        raise ValueError(
            f"start {start!r} is not a time in the validation split, which runs "
            f"from {time.values[0]} to {time.values[-1]}"
        ) from None
    if selected.ndim:
        raise ValueError(
            f"start {start!r} matches {selected.size} times in the validation "
            "split; give one time"
        )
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
    stores them under ``network.``. The residual head (``residual.*``) and the
    model's extra state keep their keys. The EMA names its weights after the
    parameters with the dots removed, so ``unetlayers0...`` (or, from older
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
    migrated["model"] = {
        _format_1_key(key.removeprefix("module.")): value
        for key, value in checkpoint["model"].items()
    }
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


def _format_1_key(key: str) -> str:
    if key == "_extra_state" or key.startswith("residual."):
        return key
    return f"network.{key}"
