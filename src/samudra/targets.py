# SPDX-FileCopyrightText: 2026 Samudra Authors
#
# SPDX-License-Identifier: Apache-2.0

"""Targets: what a network predicts, and how that becomes the next states.

An emulator's target sits between its network and the states it forecasts.
``States`` has the network predict the next states themselves; ``Increments``
has it predict increments on the newest input. A target can be any module with
the three methods of :class:`Target`, so a new parameterization of the
prediction (per-variable transforms, say) is a new target, not a new emulator
setting. A generative emulator generates in its target's coordinates, so
predicting increments composes with any sampler.

Each target records its kind (and anything it was built from) in the model's
state, so a checkpoint loads only into the target it was trained with.
"""

import abc
from typing import TYPE_CHECKING, Any, ClassVar, Literal, Protocol

import torch
from jaxtyping import Float

from samudra.constants import Prognostic

if TYPE_CHECKING:
    from samudra.data import OceanData

__all__ = [
    "Increments",
    "LandValues",
    "States",
    "Target",
]

ResidualScale = Literal["none", "increment_rms"]


class LandValues(Protocol):
    """How data sets land cells: ``OceanData``, or a config's ``DataConfig``."""

    @property
    def masked_fill_value(self) -> float: ...

    @property
    def normalize_before_mask(self) -> bool: ...


class Target(torch.nn.Module, abc.ABC):
    """What a network predicts, and how that becomes the next states.

    All tensors are normalized and stacked by time into channels. ``decode``
    and ``encode`` are inverses: ``encode`` expresses states in the network's
    coordinates, for an emulator that generates in them. ``loss_coordinates``
    gives what training losses compare, which needn't be ``encode`` of both:
    ``Increments`` anchors the label's increments on the prediction.

    A subclass implements those three. It records its ``kind`` (its class
    name, unless the class itself sets one) in the model's state, so a
    checkpoint loads only into a target of the same kind; a target built from
    data also records what it was built from, and checks it in
    ``set_extra_state``.
    """

    kind: ClassVar[str | None] = None

    def describe(self) -> str:
        """The target's setting, for error messages."""
        return f"a {self._kind()} target"

    def _kind(self) -> str:
        # Only a kind the class itself sets counts, so a subclass of a target
        # records its own name rather than inheriting its parent's kind.
        return type(self).__dict__.get("kind") or type(self).__name__

    @abc.abstractmethod
    def decode(self, prognostic: Prognostic, output: Prognostic) -> Prognostic:
        """The next states, from the inputs and the network's output."""

    @abc.abstractmethod
    def encode(self, prognostic: Prognostic, states: Prognostic) -> Prognostic:
        """``states`` in the network's coordinates: the inverse of ``decode``."""

    @abc.abstractmethod
    def loss_coordinates(
        self, prognostic: Prognostic, prediction: Prognostic, label: Prognostic
    ) -> tuple[Prognostic, Prognostic]:
        """The prediction and label in the coordinates a loss compares."""

    @classmethod
    def check_land(cls, data: LandValues) -> None:
        """Check the land values ``data`` feeds the network suit this target.

        The emulator zeroes land in the network's output before ``decode``, so
        a target whose decoded land differs from the data's would show the
        network land values from the second step of a rollout on that it never
        saw in the data. ``Emulator.for_data`` and the configs call it.
        """

    def get_extra_state(self) -> dict[str, Any]:
        return {"target": self._kind()}

    def set_extra_state(self, state: dict[str, Any]) -> None:
        # The emulator checks the kind when it loads.
        pass


def target_config_yaml(scale_kind: ResidualScale | None) -> str:
    """The ``model.target`` setting that builds a target, for error messages:
    states for ``None``, and increments with ``scale_kind`` otherwise.
    """
    if scale_kind is None:
        return "`model.target: states`"
    if scale_kind == "none":
        return "`model.target: increments`"
    return f"`model.target: {{type: increments, scale: {scale_kind}}}`"


class States(Target):
    """The network predicts the next states themselves."""

    kind = "states"

    def describe(self) -> str:
        return target_config_yaml(None)

    @classmethod
    def check_land(cls, data: LandValues) -> None:
        """Predicted states are 0 on land, in normalized units, so the data's
        land must be too: a fill of 0, applied after normalizing.
        """
        if data.masked_fill_value != 0 or not data.normalize_before_mask:
            raise ValueError(
                "A states target writes 0 on land (in normalized units), but this "
                f"data has masked_fill_value={data.masked_fill_value} with "
                f"normalize_before_mask={data.normalize_before_mask}, so land "
                "isn't 0 there: from the second step of a rollout on, the network "
                "would see land values it never saw in the data. Use "
                "masked_fill_value: 0 with normalize_before_mask: true, or predict "
                "increments (`model.target: increments`, or "
                "`sam.targets.Increments`), which keep the input's land values."
            )

    def decode(self, prognostic: Prognostic, output: Prognostic) -> Prognostic:
        return output

    def encode(self, prognostic: Prognostic, states: Prognostic) -> Prognostic:
        return states

    def loss_coordinates(
        self, prognostic: Prognostic, prediction: Prognostic, label: Prognostic
    ) -> tuple[Prognostic, Prognostic]:
        return prediction, label


class Increments(Target):
    """The network predicts one-step increments on the newest input.

    Each output step is an increment on the step before it, starting from the
    newest input: ``z1 = x[t] + q * d1``, ``z2 = z1 + q * d2``, with gradients
    flowing through ``z1``. ``q`` has one value per variable: ones when
    ``scale_kind`` is ``none``, or each variable's typical one-step change
    (from the data, like the normalization statistics) when it is
    ``increment_rms``, so the network emits unit-scale increments.

    Training compares the network's outputs ``d`` with the label expressed as
    increments on the *prediction's* previous step (:meth:`loss_coordinates`),
    whatever the loss. With ``q`` of ones that equals a loss on states, since
    the anchors cancel in the error. :meth:`encode`, the inverse of
    :meth:`decode`, anchors each step on the states' own previous step instead.

    The target saves its scale kind and scale with the model's state, and
    loading a state saved with a different scale raises, naming the
    ``model.target`` setting the checkpoint was trained with.
    """

    kind = "increments"

    def __init__(
        self,
        *,
        scale: Float[torch.Tensor, " var"],
        output_steps: int,
        scale_kind: ResidualScale = "none",
    ) -> None:
        super().__init__()
        if scale_kind == "none" and not bool((scale == 1).all()):
            raise ValueError("Unscaled increments need a scale of ones")
        if output_steps < 1:
            raise ValueError(f"output_steps must be positive, got {output_steps}")
        self.output_steps = output_steps
        self.scale_kind = scale_kind
        self.scale: torch.Tensor
        self.register_buffer("scale", scale.float(), persistent=False)

    @classmethod
    def for_data(cls, data: "OceanData") -> "Increments":
        """Unscaled increments for ``data``'s variables and output steps."""
        channels = len(data.layout.prognostic_var_names)
        return cls(scale=torch.ones(channels), output_steps=data.output_steps)

    def describe(self) -> str:
        return target_config_yaml(self.scale_kind)

    def get_extra_state(self) -> dict[str, Any]:
        return {
            "target": self._kind(),
            "scale_kind": self.scale_kind,
            "scale": self.scale.detach().cpu(),
        }

    def set_extra_state(self, state: dict[str, Any]) -> None:
        trained_with = describe_saved(state)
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

    def _newest(self, prognostic: Prognostic) -> Prognostic:
        return prognostic[:, -self.scale.numel() :]

    def decode(self, prognostic: Prognostic, output: Prognostic) -> Prognostic:
        n_var = self.scale.numel()
        batch, _, *grid = output.shape
        increments = (output * self._step_scale()).reshape(
            batch, self.output_steps, n_var, *grid
        )
        steps = self._newest(prognostic).unsqueeze(1) + increments.cumsum(dim=1)
        return steps.flatten(1, 2)

    def encode(self, prognostic: Prognostic, states: Prognostic) -> Prognostic:
        return self._increments(prognostic, states, states)

    def loss_coordinates(
        self, prognostic: Prognostic, prediction: Prognostic, label: Prognostic
    ) -> tuple[Prognostic, Prognostic]:
        return (
            self._increments(prognostic, prediction, prediction),
            self._increments(prognostic, prediction, label),
        )

    def _increments(
        self, prognostic: Prognostic, anchors_from: Prognostic, states: Prognostic
    ) -> Prognostic:
        """``states`` as increments, in units of ``q``, on ``anchors_from``.

        Each step's anchor is the step before it in ``anchors_from``, and the
        newest input for the first step.
        """
        n_var = self.scale.numel()
        anchors = torch.cat((self._newest(prognostic), anchors_from[:, :-n_var]), dim=1)
        return (states - anchors) / self._step_scale()


def describe_saved(state: dict[str, Any]) -> str:
    """The setting a saved target's record was trained with."""
    if state["target"] == States.kind:
        return target_config_yaml(None)
    if state["target"] == Increments.kind:
        return target_config_yaml(state["scale_kind"])
    return f"a {state['target']} target"
