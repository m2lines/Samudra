# SPDX-FileCopyrightText: 2026 Samudra Authors
#
# SPDX-License-Identifier: Apache-2.0

"""Residual prediction: the network predicts increments on the input state."""

from typing import Any, Literal

import torch
from jaxtyping import Float

from samudra.constants import Prognostic

ResidualAnchor = Literal["same_slot", "chained"]
ResidualScale = Literal["none", "increment_rms"]


def default_anchor(scale_kind: ResidualScale) -> ResidualAnchor:
    """A scaled head chains its outputs; q is the size of one step."""
    return "chained" if scale_kind == "increment_rms" else "same_slot"


def residual_config_yaml(anchor: ResidualAnchor, scale_kind: ResidualScale) -> str:
    """The ``model.residual`` setting that builds a head, for error messages."""
    options: dict[str, str] = {}
    if scale_kind != "none":
        options["scale"] = scale_kind
    if anchor != default_anchor(scale_kind):
        options["anchor"] = anchor
    if not options:
        return "`model.residual: true`"
    spelled = ", ".join(f"{key}: {value}" for key, value in options.items())
    return f"`model.residual: {{{spelled}}}`"


class ResidualHead(torch.nn.Module):
    """Turns a network's output into next states, as increments on its input.

    Each output channel is multiplied by ``scale`` and added to an anchor
    state. With ``same_slot`` anchoring, output step k is added to input step
    k, so with one output step it is added to the newest input. With
    ``chained`` anchoring, each output step is an increment on the previous
    output, starting from the newest input: ``z1 = x[t] + d1``,
    ``z2 = z1 + d2``, with gradients flowing through ``z1``.

    ``scale`` has one value per output channel: ones when ``scale_kind`` is
    ``none``, or q from the data, like the normalization statistics, when it
    is ``increment_rms``. The head saves its anchor, scale kind and scale with
    the model's state, and loading a state saved by a different head raises,
    naming the ``model.residual`` setting the checkpoint was trained with.
    Checkpoints from before the head was recorded (trained with
    ``pred_residuals: true``) load only into the unscaled, same-slot head that
    setting built.
    """

    def __init__(
        self,
        *,
        input_steps: int,
        scale: Float[torch.Tensor, " out_channel"],
        anchor: ResidualAnchor = "same_slot",
        scale_kind: ResidualScale = "none",
    ) -> None:
        super().__init__()
        if scale_kind == "none" and not bool((scale == 1).all()):
            raise ValueError("An unscaled residual head needs a scale of ones")
        self.input_steps = input_steps
        self.anchor = anchor
        self.scale_kind = scale_kind
        self.scale: torch.Tensor
        self.register_buffer("scale", scale.float(), persistent=False)

    def describe(self) -> str:
        return residual_config_yaml(self.anchor, self.scale_kind)

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs) -> None:
        key = f"{prefix}_extra_state"
        if key not in state_dict:
            if self.scale_kind != "none" or self.anchor != "same_slot":
                raise ValueError(
                    "This checkpoint has no residual head: it was trained without "
                    "model.residual, or with pred_residuals: true before heads were "
                    "recorded. Load it without model.residual, or with "
                    f"`model.residual: true` for pred_residuals: true, not with "
                    f"{self.describe()}"
                )
            # load_state_dict passes a copy, so the caller's dict is unchanged.
            state_dict[key] = self.get_extra_state()
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)

    def get_extra_state(self) -> dict[str, Any]:
        return {
            "anchor": self.anchor,
            "scale_kind": self.scale_kind,
            "scale": self.scale.detach().cpu(),
        }

    def set_extra_state(self, state: dict[str, Any]) -> None:
        trained_with = residual_config_yaml(state["anchor"], state["scale_kind"])
        if (state["anchor"], state["scale_kind"]) != (self.anchor, self.scale_kind):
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

    def forward(self, prognostic: Prognostic, decoding: Prognostic) -> Prognostic:
        increments = decoding * self.scale.view(1, -1, 1, 1)
        if self.anchor == "chained":
            n_var = prognostic.shape[1] // self.input_steps
            batch, _, *grid = increments.shape
            steps = increments.view(batch, -1, n_var, *grid).cumsum(dim=1)
            return (prognostic[:, -n_var:].unsqueeze(1) + steps).flatten(1, 2)
        return prognostic[:, -decoding.shape[1] :] + increments
