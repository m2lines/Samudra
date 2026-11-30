# SPDX-FileCopyrightText: 2026 Samudra Authors
#
# SPDX-License-Identifier: Apache-2.0

"""Residual prediction: the network predicts increments on the input state."""

from typing import Any, Literal

import torch
from jaxtyping import Float

from samudra.constants import Prognostic

ResidualAnchor = Literal["same_slot", "chained"]


class ResidualHead(torch.nn.Module):
    """Turns a network's output into next states, as increments on its input.

    Each output channel is multiplied by ``scale`` and added to an anchor
    state. With ``same_slot`` anchoring, output step k is added to input step
    k, so with one output step it is added to the newest input. With
    ``chained`` anchoring, each output step is an increment on the previous
    output, starting from the newest input: ``z1 = x[t] + d1``,
    ``z2 = z1 + d2``, with gradients flowing through ``z1``.

    ``scale`` has one value per output channel. It comes from the data, like
    the normalization statistics. The anchor and scale are saved with the
    model's state, and loading a state saved with a different anchor or scale
    raises, so a checkpoint can't be evaluated with a different head than it
    was trained with. Checkpoints from before the head was recorded (trained
    with ``pred_residuals: true``) load only into an unscaled, same-slot
    head, the one that setting built.
    """

    def __init__(
        self,
        *,
        input_steps: int,
        scale: Float[torch.Tensor, " out_channel"],
        anchor: ResidualAnchor = "same_slot",
    ) -> None:
        super().__init__()
        self.input_steps = input_steps
        self.anchor = anchor
        self.scale: torch.Tensor
        self.register_buffer("scale", scale.float(), persistent=False)

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs) -> None:
        key = f"{prefix}_extra_state"
        if key not in state_dict and self._is_unrecorded_legacy_head():
            # load_state_dict passes a copy, so the caller's dict is unchanged.
            state_dict[key] = self.get_extra_state()
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)

    def _is_unrecorded_legacy_head(self) -> bool:
        return self.anchor == "same_slot" and bool((self.scale == 1).all())

    def get_extra_state(self) -> dict[str, Any]:
        return {"anchor": self.anchor, "scale": self.scale.detach().cpu()}

    def set_extra_state(self, state: dict[str, Any]) -> None:
        if state["anchor"] != self.anchor:
            raise ValueError(
                f"The checkpoint's residual head has anchor={state['anchor']!r}, "
                f"but this model's has anchor={self.anchor!r}: set "
                "model.residual.anchor to match the training config"
            )
        saved = state["scale"].to(self.scale)
        if saved.shape != self.scale.shape or not torch.allclose(
            saved, self.scale, rtol=1e-6, atol=0
        ):
            raise ValueError(
                "The checkpoint's residual scale differs from this model's: set "
                "model.residual.scale as in the training config, and read the "
                "increment RMS store the model was trained with"
            )

    def forward(self, prognostic: Prognostic, decoding: Prognostic) -> Prognostic:
        increments = decoding * self.scale.view(1, -1, 1, 1)
        if self.anchor == "chained":
            n_var = prognostic.shape[1] // self.input_steps
            batch, _, *grid = increments.shape
            steps = increments.view(batch, -1, n_var, *grid).cumsum(dim=1)
            return (prognostic[:, -n_var:].unsqueeze(1) + steps).flatten(1, 2)
        return prognostic[:, -decoding.shape[1] :] + increments
