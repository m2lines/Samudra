# SPDX-FileCopyrightText: 2026 Samudra Authors
#
# SPDX-License-Identifier: Apache-2.0

# TODO: Need to return step-wise losses for logging

import logging
from typing import Literal

import torch

from samudra.conservation import HeatBudgetClosure
from samudra.constants import Boundary, Prognostic
from samudra.models.residual import ResidualHead, residual_config_yaml
from samudra.utils.ctx import BatchGrid

logger = logging.getLogger(__name__)

from samudra.datasets import InferenceDataset, ModelBatch
from samudra.utils.device import get_device
from samudra.utils.loss import BandBiasPenalty
from samudra.utils.output import ModelInferenceOutput, RolloutLoss

RolloutLabel = Literal["data", "error_persistence", "blend"]
ROLLOUT_LABELS: tuple[RolloutLabel, ...] = ("data", "error_persistence", "blend")
"""What later rollout steps are graded against in training.

``data`` grades every step against the data's next state. From the second step
on, the model's input is its own earlier prediction, so this asks it to erase
its accumulated error in one step. ``error_persistence`` shifts each later
label by the model's current error (its newest input minus the data's), so the
model's first output step is graded on the step it takes from its own newest
state against the step the data took. ``blend`` shifts each later label by
``1 - λ`` times that error, so ``λ = 1`` is ``data`` and ``λ = 0`` is
``error_persistence``; λ ramps linearly across the rollout's later steps
(see `rollout_lambdas`).
"""


def rollout_lambdas(n_steps: int, first: float, last: float) -> list[float]:
    """λ for each of a rollout's `n_steps` steps under a `blend` label.

    Step 0 starts from the data, so it has no error to shift and gets λ = 1.
    Steps 1 to `n_steps - 1` ramp linearly from `first` to `last`.
    """
    if n_steps < 3:
        raise ValueError(
            f"A λ ramp needs at least two steps after the first, got {n_steps} steps"
        )
    span = n_steps - 2
    return [1.0] + [first + (last - first) * (k - 1) / span for k in range(1, n_steps)]


class BaseModel(torch.nn.Module):
    """Abstract base model for neural ocean emulators.

    Provides shared functionality for all ocean emulator models, including
    residual prediction, ocean masking, and gradient detaching for multi-step
    autoregressive rollouts.
    """

    def __init__(
        self,
        in_channels,
        out_channels,
        input_steps,
        last_kernel_size,
        pad,
        gradient_detach_interval: int,
        residual: ResidualHead | None = None,
    ) -> None:
        super().__init__()
        assert last_kernel_size % 2 != 0, "Cannot use even kernel sizes!"
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.N_pad = int((last_kernel_size - 1) / 2)
        self.pad: str = pad
        if input_steps < 1:
            raise ValueError(f"input_steps must be positive, got {input_steps}")
        self.input_steps = input_steps
        self.gradient_detach_interval = gradient_detach_interval
        # None predicts full states; a head predicts increments on the input.
        self.residual = residual
        # None leaves the global heat budget free; set_heat_budget_closure adds one.
        self.closure: HeatBudgetClosure | None = None

    def set_heat_budget_closure(self, closure: HeatBudgetClosure) -> None:
        """Close the global heat budget of every step this model predicts.

        Set it before building the optimizer and loading a checkpoint: a learned
        spread has parameters, which train and save with the model's.
        """
        if self.closure is not None:
            raise ValueError("This model already has a heat budget closure")
        self.closure = closure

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
        closure_key = f"{prefix}closure._extra_state"
        if closure_key in state_dict and self.closure is None:
            raise ValueError(
                "This checkpoint was trained with a heat budget closure, but this "
                "model has none: set model.heat_budget_closure as it was trained"
            )
        if closure_key not in state_dict and self.closure is not None:
            raise ValueError(
                "This checkpoint was trained without a heat budget closure, but this "
                "model has one: drop model.heat_budget_closure, or fine-tune"
            )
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

    def _error_persistent_label(
        self,
        prognostic: Prognostic,
        data_prognostic: Prognostic,
        label: Prognostic,
        weight: float = 1.0,
    ) -> Prognostic:
        """`label` shifted, at every output step, by `weight` times the newest input's error.

        Only the newest history slot's error is used; older slots keep the
        model's own values. The error is not detached, so the label moves with
        the model's state: with a residual head the anchor cancels and the first
        output step is graded on its increment alone; without one the loss
        compares the model's increment from its newest input with the data's.
        """
        if prognostic.shape[1] % self.input_steps:
            raise ValueError(
                f"Prognostic input has {prognostic.shape[1]} channels, not a "
                f"multiple of its {self.input_steps} input steps"
            )
        n_var = prognostic.shape[1] // self.input_steps
        if label.shape[1] % n_var:
            raise ValueError(
                f"Label has {label.shape[1]} channels, not a multiple of the "
                f"{n_var} prognostic variables"
            )
        error = prognostic[:, -n_var:] - data_prognostic[:, -n_var:]
        return label + weight * error.repeat(1, label.shape[1] // n_var, 1, 1)

    def _advance_prognostic_history(
        self, prognostic: Prognostic, prediction: Prognostic
    ) -> Prognostic:
        """Drop the oldest predicted span and append the new prediction block."""
        return torch.cat((prognostic[:, self.out_channels :], prediction), dim=1)

    def forward_once(
        self, prognostic: Prognostic, boundary: Boundary, ctx: BatchGrid
    ) -> Prognostic:
        raise NotImplementedError()

    def forward(
        self,
        batch: ModelBatch,
        loss_fn=None,
        rollout_label: RolloutLabel = "data",
        rollout_lambda: tuple[float, float] | None = None,
        rollout_penalty: BandBiasPenalty | None = None,
    ) -> torch.Tensor | list[torch.Tensor] | RolloutLoss:
        """Roll the model out over ``batch``.

        Without ``loss_fn``, returns each step's prediction. With it, returns the
        per-channel loss summed over steps. With ``rollout_penalty`` too, returns
        a :class:`RolloutLoss`: the penalty needs every step's error before it
        can be computed, so it can't be a per-step loss. The penalty compares
        with the data, whatever ``rollout_label`` is.
        """
        if rollout_penalty is not None and loss_fn is None:
            raise ValueError("rollout_penalty needs a loss_fn")
        if rollout_label not in ROLLOUT_LABELS:
            raise ValueError(
                f"rollout_label must be one of {ROLLOUT_LABELS}, got {rollout_label!r}"
            )
        if rollout_label != "data" and loss_fn is None:
            raise ValueError("rollout_label only applies when a loss_fn is given")
        if (rollout_label == "blend") != (rollout_lambda is not None):
            raise ValueError(
                "rollout_lambda is required for, and only for, rollout_label 'blend'"
            )
        lambdas = (
            rollout_lambdas(len(batch), *rollout_lambda)
            if rollout_lambda is not None
            else None
        )
        outputs: list[torch.Tensor] = []
        step_errors: list[torch.Tensor] = []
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

            decodings = self.forward_once(prog_tensor, boundary_tensor, batch.ctx)
            pred = self._assemble_prediction(prog_tensor, decodings)
            if self.closure is not None:
                pred = self.closure(prog_tensor, boundary_tensor, pred)

            if loss_fn is not None:
                label = batch.get_label(step)
                if rollout_label == "error_persistence" and step > 0:
                    label = self._error_persistent_label(
                        prog_tensor, batch.get_input(step)[0], label
                    )
                elif lambdas is not None and step > 0:
                    label = self._error_persistent_label(
                        prog_tensor,
                        batch.get_input(step)[0],
                        label,
                        weight=1.0 - lambdas[step],
                    )
                step_loss = loss_fn(*self.loss_coordinates(prog_tensor, pred, label))
                loss = step_loss if step == 0 else loss + step_loss
                if rollout_penalty is not None:
                    step_errors.append(
                        rollout_penalty.signed_errors(
                            pred, batch.get_label(step), batch.ctx
                        )
                    )

            outputs.append(pred)
            prog_tensor = self._advance_prognostic_history(prog_tensor, pred)

        if loss_fn is None:
            return outputs
        if rollout_penalty is None:
            return loss
        penalty, band_error = rollout_penalty(step_errors)
        return RolloutLoss(loss, penalty, band_error)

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

            decodings = self.forward_once(prog_tensor, boundary_tensor, dataset.ctx)
            pred = self._assemble_prediction(prog_tensor, decodings)
            if self.closure is not None:
                pred = self.closure(prog_tensor, boundary_tensor, pred)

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
