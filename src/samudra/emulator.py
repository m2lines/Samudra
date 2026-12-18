# SPDX-FileCopyrightText: 2026 Samudra Authors
#
# SPDX-License-Identifier: Apache-2.0

"""The emulator: a network, plus what turns one forward pass into a forecast."""

import logging
from typing import Any

import torch

from samudra.constants import Boundary, Prognostic
from samudra.datasets import InferenceDataset, ModelBatch
from samudra.models.residual import ResidualHead, residual_config_yaml
from samudra.utils.ctx import BatchGrid
from samudra.utils.device import get_device
from samudra.utils.output import ModelInferenceOutput

logger = logging.getLogger(__name__)

# The version of the checkpoint layout this code saves. Version 0, saved before
# the emulator existed, stored the network's weights at the top level of the
# model's state; `upgrade_checkpoint` reads it.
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
    feeds predictions back in as input history. ``forward`` runs a training
    rollout over a batch and ``inference`` a free-running one; both call
    ``step``.
    """

    def __init__(
        self,
        network: torch.nn.Module,
        *,
        out_channels: int,
        input_steps: int,
        gradient_detach_interval: int,
        residual: ResidualHead | None = None,
    ) -> None:
        super().__init__()
        if input_steps < 1:
            raise ValueError(f"input_steps must be positive, got {input_steps}")
        self.network = network
        self.out_channels = out_channels
        self.input_steps = input_steps
        self.gradient_detach_interval = gradient_detach_interval
        # None predicts full states; a head predicts increments on the input.
        self.residual = residual

    def step(
        self, prognostic: Prognostic, boundary: Boundary, ctx: BatchGrid
    ) -> Prognostic:
        """One model call: the next ``output_steps`` states, normalized."""
        decodings = torch.where(
            ctx.label_mask, self.network(prognostic, boundary, ctx), 0.0
        )
        return self._assemble_prediction(prognostic, decodings)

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

    def _assemble_prediction(
        self, prognostic: Prognostic, decoding: Prognostic
    ) -> Prognostic:
        if self.residual is None:
            return decoding
        return self.residual(prognostic, decoding)

    def _advance_prognostic_history(
        self, prognostic: Prognostic, prediction: Prognostic
    ) -> Prognostic:
        """Drop the oldest predicted span and append the new prediction block."""
        return torch.cat((prognostic[:, self.out_channels :], prediction), dim=1)

    def forward(
        self,
        batch: ModelBatch,
        loss_fn=None,
    ) -> torch.Tensor | list[torch.Tensor]:
        outputs: list[torch.Tensor] = []
        loss = torch.tensor(torch.nan)
        prog_tensor, _ = batch.get_initial_input()
        for step in range(len(batch)):
            _, boundary_tensor = batch.get_input(step)
            if step > 0:
                if (
                    self.gradient_detach_interval > 0
                    and step % self.gradient_detach_interval == 0
                ):
                    prog_tensor = prog_tensor.detach()

            pred = self.step(prog_tensor, boundary_tensor, batch.ctx)

            if loss_fn is not None:
                step_loss = loss_fn(
                    *self.loss_coordinates(prog_tensor, pred, batch.get_label(step))
                )
                loss = step_loss if step == 0 else loss + step_loss

            outputs.append(pred)
            prog_tensor = self._advance_prognostic_history(prog_tensor, pred)

        if loss_fn is None:
            return outputs
        else:
            return loss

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
            prog_tensor = self._advance_prognostic_history(prog_tensor, pred)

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


def upgrade_checkpoint(checkpoint: dict[str, Any]) -> dict[str, Any]:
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
    upgraded = dict(checkpoint)
    upgraded["model"] = {
        _format_1_key(key.removeprefix("module.")): value
        for key, value in checkpoint["model"].items()
    }
    ema = checkpoint.get("ema")
    if ema is not None and (ema_params := ema.get("ema_params")) is not None:
        upgraded["ema"] = {
            **ema,
            "ema_params": {
                # Older trackers kept DDP's prefix, without its dot.
                "network" + name.removeprefix("module"): value
                for name, value in ema_params.items()
            },
        }
    upgraded["format_version"] = CHECKPOINT_FORMAT
    return upgraded


def _format_1_key(key: str) -> str:
    if key == "_extra_state" or key.startswith("residual."):
        return key
    return f"network.{key}"
