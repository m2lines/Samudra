# SPDX-FileCopyrightText: 2026 Samudra Authors
#
# SPDX-License-Identifier: Apache-2.0

"""Residual prediction: the network predicts increments on the input state."""

from typing import Any, Literal

import torch
from jaxtyping import Float

from samudra.constants import Prognostic

ResidualScale = Literal["none", "increment_rms"]


def residual_config_yaml(scale_kind: ResidualScale) -> str:
    """The ``model.residual`` setting that builds a head, for error messages."""
    if scale_kind == "none":
        return "`model.residual: true`"
    return f"`model.residual: {{scale: {scale_kind}}}`"


class ResidualHead(torch.nn.Module):
    """Turns a network's output into next states, as one-step increments.

    Each output step is an increment on the step before it, starting from the
    newest input: ``z1 = x[t] + q * d1``, ``z2 = z1 + q * d2``, with gradients
    flowing through ``z1``. ``q`` has one value per variable: ones when
    ``scale_kind`` is ``none``, or each variable's typical one-step change
    (from the data, like the normalization statistics) when it is
    ``increment_rms``, so the network emits unit-scale increments.

    The network's outputs ``d`` are the head's coordinates, and training
    compares them with the label expressed in the same coordinates
    (:meth:`increments`), whatever the loss. With ``q`` of ones that equals a
    loss on states, since the anchors cancel in the error.

    The head saves its scale kind and scale with the model's state, and
    loading a state saved by a different head raises, naming the
    ``model.residual`` setting the checkpoint was trained with. ``BaseModel``
    handles checkpoints with no head, or from before heads were recorded.
    """

    def __init__(
        self,
        *,
        scale: Float[torch.Tensor, " var"],
        output_steps: int,
        scale_kind: ResidualScale = "none",
    ) -> None:
        super().__init__()
        if scale_kind == "none" and not bool((scale == 1).all()):
            raise ValueError("An unscaled residual head needs a scale of ones")
        if output_steps < 1:
            raise ValueError(f"output_steps must be positive, got {output_steps}")
        self.output_steps = output_steps
        self.scale_kind = scale_kind
        self.scale: torch.Tensor
        self.register_buffer("scale", scale.float(), persistent=False)

    def describe(self) -> str:
        return residual_config_yaml(self.scale_kind)

    def get_extra_state(self) -> dict[str, Any]:
        return {"scale_kind": self.scale_kind, "scale": self.scale.detach().cpu()}

    def set_extra_state(self, state: dict[str, Any]) -> None:
        trained_with = residual_config_yaml(state["scale_kind"])
        if state["scale_kind"] != self.scale_kind:
            raise ValueError(
                f"This checkpoint was trained with {trained_with}, but this model "
                f"was configured with {self.describe()}: set {trained_with}"
            )
        saved = state["scale"].to(self.scale)
        if saved.shape != self.scale.shape or not torch.allclose(
            saved, self.scale, rtol=1e-6, atol=0
        ):
            raise ValueError(
                "This checkpoint's increment RMS differs from the data source's: "
                "set the source's data_increment_rms_location to the store the "
                "model was trained with"
            )

    def _step_scale(self) -> torch.Tensor:
        # Channels are time-major: output_steps blocks of one value per variable.
        return self.scale.repeat(self.output_steps).view(1, -1, 1, 1)

    def forward(self, prognostic: Prognostic, decoding: Prognostic) -> Prognostic:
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
        """``states`` in the head's coordinates, the units the network predicts.

        Each step is an increment, in units of ``q``, on the step before it in
        ``prediction`` (the newest input for the first step), so for the
        prediction itself these are the network's outputs.
        """
        n_var = self.scale.numel()
        anchors = torch.cat((prognostic[:, -n_var:], prediction[:, :-n_var]), dim=1)
        return (states - anchors) / self._step_scale()
