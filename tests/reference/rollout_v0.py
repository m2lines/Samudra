# SPDX-FileCopyrightText: 2026 Samudra Authors
#
# SPDX-License-Identifier: Apache-2.0

"""The training and inference rollouts of `samudra.models.base.BaseModel`, verbatim.

The library refactor (docs/design/library-rfc.md) moves these loops out of the
model, into an emulator and a training objective, and moves the residual head
with them. This copy is what the moved code is checked against in
`tests/test_golden_rollout.py`, so the refactor can't change the numbers a model
produces or trains on without a test failing.

    source : m2lines/Samudra, src/samudra/models/base.py and models/residual.py
    commit : f8000e5de
    symbols: BaseModel.loss_coordinates, _assemble_prediction,
             _advance_prognostic_history, forward, inference;
             ResidualHead._step_scale, forward, increments

The methods are unmodified, apart from this header, the imports, and the residual
head's methods becoming those of a plain class. Don't tidy them: the moment they
change they stop being the reference.

`ReferenceRollout` runs them from explicit parts, so nothing it computes comes
from the code under test except the network's one-step function: build it with
`ReferenceRollout.of(model)` for a model of today's code, or from its parts once
the model is split. It zeroes land cells in each network output, as every model
does at the end of `forward_once` today, so it works whether the network or the
emulator masks.
"""

import logging
from collections.abc import Callable

import torch

from samudra.constants import Boundary, Prognostic
from samudra.datasets import InferenceDataset, ModelBatch
from samudra.emulator import RolloutState
from samudra.targets import Increments
from samudra.utils.ctx import BatchGrid
from samudra.utils.device import get_device
from samudra.utils.output import ModelInferenceOutput

logger = logging.getLogger(__name__)

Step = Callable[[Prognostic, Boundary, BatchGrid], Prognostic]


class ReferenceResidualHead:
    def __init__(self, scale: torch.Tensor, output_steps: int):
        self.scale = scale.detach().clone().float()
        self.output_steps = output_steps

    def _step_scale(self) -> torch.Tensor:
        # Channels are time-major: output_steps blocks of one value per variable.
        return self.scale.repeat(self.output_steps).view(1, -1, 1, 1)

    def __call__(self, prognostic: Prognostic, decoding: Prognostic) -> Prognostic:
        n_var = self.scale.numel()
        batch, _, *grid = decoding.shape
        increments = (decoding * self._step_scale()).reshape(
            batch, self.output_steps, n_var, *grid
        )
        steps = prognostic[:, -n_var:].unsqueeze(1) + increments.cumsum(dim=1)
        return steps.flatten(1, 2)

    def increments(
        self, prognostic: Prognostic, prediction: Prognostic, states: Prognostic
    ) -> Prognostic:
        n_var = self.scale.numel()
        anchors = torch.cat((prognostic[:, -n_var:], prediction[:, :-n_var]), dim=1)
        return (states - anchors) / self._step_scale()


class ReferenceRollout:
    def __init__(
        self,
        *,
        step: Step,
        residual: ReferenceResidualHead | None,
        out_channels: int,
        gradient_detach_interval: int,
    ):
        def forward_once(prognostic, boundary, ctx):
            return torch.where(ctx.label_mask, step(prognostic, boundary, ctx), 0.0)

        self.forward_once = forward_once
        self.residual = residual
        self.out_channels = out_channels
        self.gradient_detach_interval = gradient_detach_interval

    @classmethod
    def of(cls, model, *, detach_every: int = 0) -> "ReferenceRollout":
        """The reference rollout of an `Emulator`, around its network."""
        head = model.target
        return cls(
            step=model.network,
            residual=ReferenceResidualHead(head.scale, head.output_steps)
            if isinstance(head, Increments)
            else None,
            out_channels=model.out_channels,
            gradient_detach_interval=detach_every,
        )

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

            decodings = self.forward_once(prog_tensor, boundary_tensor, batch.ctx)
            pred = self._assemble_prediction(prog_tensor, decodings)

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

            decodings = self.forward_once(prog_tensor, boundary_tensor, dataset.ctx)
            pred = self._assemble_prediction(prog_tensor, decodings)

            pred_tensor[step] = pred[0]
            prog_tensor = self._advance_prognostic_history(prog_tensor, pred)

        target_tensor = dataset.inference_target(
            slice(steps_completed, steps_completed + num_steps)
        ).to(device=get_device())

        inference_output = ModelInferenceOutput(
            pred_tensor,
            target_tensor,
            target_time,
            # Harness adaptation: the output now holds a rollout state.
            final_state=RolloutState(prog_tensor),
        )
        return inference_output
