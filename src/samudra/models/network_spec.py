# SPDX-FileCopyrightText: 2026 Samudra Authors
#
# SPDX-License-Identifier: Apache-2.0

"""What a network is built for: its channels, its steps and its grid."""

import dataclasses
from typing import TYPE_CHECKING

from samudra.constants import GridType

if TYPE_CHECKING:
    from samudra.data import OceanData


@dataclasses.dataclass(frozen=True, kw_only=True)
class NetworkSpec:
    """What a network is built for: the tensors it takes and returns, and the
    grid they lie on.

    A model config's ``build_network(spec)`` and a padding config's
    ``build(spec)`` receive one. Read its fields by name: it gains fields as
    the library learns more about the data (the variables, the grid's
    geometry), and code that reads the fields it needs keeps working.

    A network is called as ``network(history, forcing, ctx)`` and returns the
    next states, so its channels are:

    - ``history_channels``: the ``history`` tensor's, ``input_steps`` states of
      the prognostic variables.
    - ``forcing_channels``: the ``forcing`` tensor's, the boundary variables
      at each of those steps.
    - ``out_channels``: the prediction's, ``output_steps`` prognostic states.

    ``grid_shapes`` has the horizontal shape ``(y, x)`` of each training
    source's tensors, in the order of ``data.sources``. On a curvilinear grid
    (``grid_type`` other than ``gaussian``) ``y`` and ``x`` are index axes, not
    latitude and longitude, so branch with ``samudra.constants.is_rectilinear``
    rather than assume they are. Every source shares ``grid_type``.
    """

    history_channels: int
    forcing_channels: int
    out_channels: int
    input_steps: int
    grid_shapes: tuple[tuple[int, ...], ...]
    grid_type: GridType

    def __post_init__(self) -> None:
        if self.input_steps < 1:
            raise ValueError(f"input_steps must be at least 1, got {self.input_steps}")
        for name in ("history_channels", "forcing_channels"):
            channels = getattr(self, name)
            if channels < 0 or channels % self.input_steps:
                raise ValueError(
                    f"{name}={channels} isn't a whole number of channels per "
                    f"input step (input_steps={self.input_steps})"
                )
        if self.out_channels < 1:
            raise ValueError(
                f"out_channels must be at least 1, got {self.out_channels}"
            )
        if not self.grid_shapes:
            raise ValueError("grid_shapes needs the shape of at least one source")
        if any(not shape or min(shape) < 1 for shape in self.grid_shapes):
            raise ValueError(f"grid_shapes must be positive, got {self.grid_shapes}")

    @property
    def in_channels(self) -> int:
        """The channels of ``history`` and ``forcing`` stacked, as an input
        layer that concatenates them sees them.
        """
        return self.history_channels + self.forcing_channels

    @classmethod
    def for_data(cls, data: "OceanData") -> "NetworkSpec":
        """The spec of a network sized for ``data``'s variables, steps and
        training sources.
        """
        layout = data.layout
        return cls(
            history_channels=data.input_steps * len(layout.prognostic_var_names),
            forcing_channels=data.input_steps * len(layout.boundary_var_names),
            out_channels=data.out_channels,
            input_steps=data.input_steps,
            grid_shapes=tuple(tuple(s.grid_size) for s in data.train_sources),
            grid_type=layout.grid_type,
        )
