# SPDX-FileCopyrightText: 2026 Samudra Authors
#
# SPDX-License-Identifier: Apache-2.0

"""The training and inference rollouts of `samudra.models.base.BaseModel`, verbatim.

The library refactor (docs/design/library-rfc.md) moves these loops out of the
model, into an emulator and a training objective. This copy is what the moved code
is checked against in `tests/test_golden_rollout.py`, so the refactor can't change
the numbers a model produces or trains on without a test failing.

    source : m2lines/Samudra, src/samudra/models/base.py
    commit : f8000e5de
    symbols: BaseModel.loss_coordinates, _assemble_prediction,
             _advance_prognostic_history, forward, inference

The methods are unmodified, apart from this header and the imports. Wrap a
model in `ReferenceRollout(model)` to run them: the wrapper resolves these
methods, and the helpers they call through `self`, from this copy, and forwards
only the model's state (`residual`, `out_channels`, `gradient_detach_interval`,
`forward_once`). Don't tidy the methods: the moment they change they stop being
the reference.
"""

import logging

import torch

from samudra.constants import Prognostic
from samudra.datasets import InferenceDataset, ModelBatch
from samudra.utils.device import get_device
from samudra.utils.output import ModelInferenceOutput

logger = logging.getLogger(__name__)


class ReferenceRollout:
    _FORWARDED = frozenset(
        {"residual", "out_channels", "gradient_detach_interval", "forward_once"}
    )

    def __init__(self, model: torch.nn.Module):
        self._model = model

    def __getattr__(self, name: str):
        if name not in self._FORWARDED:
            raise AttributeError(f"the reference rollout doesn't read {name!r}")
        return getattr(self._model, name)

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
            final_prognostic=prog_tensor,
        )
        return inference_output
