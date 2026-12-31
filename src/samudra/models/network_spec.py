# SPDX-FileCopyrightText: 2026 Samudra Authors
#
# SPDX-License-Identifier: Apache-2.0

"""What a network is built for: its channels, its steps and its grid."""

import dataclasses
from typing import TYPE_CHECKING, get_args

from samudra.constants import GridType

if TYPE_CHECKING:
    from samudra.data import OceanData


@dataclasses.dataclass(frozen=True, kw_only=True)
class NetworkSpec:
    """What a network is built for: the tensors it takes and returns, and the
    grid they lie on.

    A model config's ``build_network(spec)`` and a padding config's
    ``build(spec)`` receive one. Read its fields by name. It gains fields as
    the library learns more about the data (the variables, the grid's
    geometry), and every field added later has a default, so code that reads
    the fields it needs, or builds a spec by hand, keeps working.

    A network is called as ``network(history, forcing, ctx)`` and returns the
    next states, so its channels are:

    - ``history_channels``: the ``history`` tensor's, ``input_steps`` states of
      the prognostic variables.
    - ``forcing_channels``: the ``forcing`` tensor's, whatever they hold
      (today the boundary variables at each input step).
    - ``out_channels``: the prediction's, ``output_steps`` prognostic states.

    A network that stacks ``history`` and ``forcing`` takes their sum; one that
    treats them apart reads each.

    ``grid_shapes`` has the horizontal shape ``(y, x)`` of the tensors the
    network receives from each training source, in the order of
    ``data.sources``. On a curvilinear grid (``grid_type`` other than
    ``gaussian``) ``y`` and ``x`` are index axes, not latitude and longitude,
    so branch with ``samudra.constants.is_rectilinear`` rather than assume they
    are. Every source shares ``grid_type``.

    A padding runs at every resolution a network reaches (a U-Net's coarser
    levels too), so it sizes itself from the tensor it pads and reads only
    ``grid_type`` from the spec, never ``grid_shapes``.
    """

    history_channels: int
    forcing_channels: int
    out_channels: int
    input_steps: int
    output_steps: int
    grid_shapes: tuple[tuple[int, int], ...]
    grid_type: GridType

    def __post_init__(self) -> None:
        if self.input_steps < 1 or self.output_steps < 1:
            raise ValueError(
                "input_steps and output_steps must be at least 1, got "
                f"{self.input_steps} and {self.output_steps}"
            )
        if self.history_channels < 1 or self.history_channels % self.input_steps:
            raise ValueError(
                f"history_channels={self.history_channels} must be input_steps="
                f"{self.input_steps} states of the same size"
            )
        if self.out_channels < 1 or self.out_channels % self.output_steps:
            raise ValueError(
                f"out_channels={self.out_channels} must be output_steps="
                f"{self.output_steps} states of the same size"
            )
        if self.forcing_channels < 0:
            raise ValueError(
                f"forcing_channels must be >= 0, got {self.forcing_channels}"
            )
        if self.grid_type not in get_args(GridType):
            raise ValueError(
                f"grid_type must be one of {get_args(GridType)}, got {self.grid_type!r}"
            )
        shapes = tuple(tuple(shape) for shape in self.grid_shapes)
        if not shapes or any(len(shape) != 2 or min(shape) < 1 for shape in shapes):
            raise ValueError(
                "grid_shapes must hold a positive (y, x) shape for each source, "
                f"got {self.grid_shapes}"
            )
        # A list given by hand would make the frozen spec unhashable.
        object.__setattr__(self, "grid_shapes", shapes)

    @classmethod
    def for_data(cls, data: "OceanData") -> "NetworkSpec":
        """The spec of a network sized for ``data``'s variables, steps and
        training sources.
        """
        layout = data.layout
        spec = cls(
            history_channels=data.input_steps * len(layout.prognostic_var_names),
            forcing_channels=data.input_steps * len(layout.boundary_var_names),
            out_channels=data.out_channels,
            input_steps=data.input_steps,
            output_steps=data.output_steps,
            grid_shapes=tuple(
                (s.grid_size[0], s.grid_size[1]) for s in data.train_sources
            ),
            grid_type=layout.grid_type,
        )
        if spec.history_channels + spec.forcing_channels != data.in_channels:
            raise ValueError(
                f"the data takes {data.in_channels} input channels, but its "
                f"history and forcing have {spec.history_channels} and "
                f"{spec.forcing_channels}"
            )
        return spec
