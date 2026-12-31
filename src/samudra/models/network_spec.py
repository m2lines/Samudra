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
    the fields it needs, or builds a spec by hand, keeps working. Every field
    is immutable and hashable (tuples, never tensors), so specs compare and
    hash by value.

    A network is called as ``network(history, forcing, ctx)`` and returns the
    next states, so its channels are:

    - ``history_channels``: the ``history`` tensor's, ``input_steps`` states of
      the prognostic variables.
    - ``forcing_channels``: the ``forcing`` tensor's, whatever they hold
      (today the boundary variables at each input step).
    - ``out_channels``: the prediction's, ``output_steps`` prognostic states.

    A network that stacks ``history`` and ``forcing`` takes their sum; one that
    treats them apart reads each. A network conditioned on more (a diffusion
    model's noisy target, say) builds from
    ``dataclasses.replace(spec, history_channels=...)`` with its own count.

    ``grid_shapes`` has the horizontal shape ``(y, x)`` of each training
    source's tensors, in the order of ``data.train_sources``. On a curvilinear grid (``grid_type`` other than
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
        for name in ("history_channels", "out_channels", "input_steps", "output_steps"):
            _require_int(name, getattr(self, name), minimum=1)
        _require_int("forcing_channels", self.forcing_channels, minimum=0)
        if self.grid_type not in get_args(GridType):
            raise ValueError(
                f"grid_type must be one of {get_args(GridType)}, got {self.grid_type!r}"
            )
        shapes = self.grid_shapes
        if not isinstance(shapes, (tuple, list)) or not shapes:
            raise ValueError(
                "grid_shapes must be a tuple with a (y, x) shape for each source, "
                f"in order, got {shapes!r}"
            )
        for shape in shapes:
            if not isinstance(shape, (tuple, list)) or len(shape) != 2:
                raise ValueError(f"each grid shape must be (y, x), got {shape!r}")
            for size in shape:
                _require_int("a grid size", size, minimum=1)
        # Tuples of ints, so the frozen spec stays hashable.
        object.__setattr__(
            self, "grid_shapes", tuple((int(y), int(x)) for y, x in shapes)
        )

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
            output_steps=data.output_steps,
            grid_shapes=tuple(
                (s.grid_size[0], s.grid_size[1]) for s in data.train_sources
            ),
            grid_type=layout.grid_type,
        )


def _require_int(name: str, value: object, *, minimum: int) -> None:
    # bool is an int, and a numpy integer isn't one; neither belongs here.
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} must be an int >= {minimum}, got {value!r}")
