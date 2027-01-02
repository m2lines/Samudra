# SPDX-FileCopyrightText: 2026 Samudra Authors
#
# SPDX-License-Identifier: Apache-2.0

"""How convolutions pad their input at the edges of the domain.

A grid's topology decides what lies beyond its edges: a global latitude-longitude
grid wraps around in longitude and ends at the poles; a cube-sphere or
lat-lon-cap grid continues onto a neighbouring face; a regional grid has open
boundaries. Blocks take a ``Padding`` for this, so a model can run on another
grid by passing its own, without changing any block.
"""

import torch.nn.functional as F
from jaxtyping import Float
from torch import Tensor, nn


class Padding(nn.Module):
    """Pads a tensor by ``n`` cells on every side: ``padded_y == y + 2 * n``,
    and likewise in x.

    Subclass it for a grid's topology and pass an instance wherever a block
    takes ``pad``. It holds no parameters, so models that use it keep their
    state-dict keys; a subclass that needs tensors (a face's neighbours, say)
    registers them as non-persistent buffers for the same reason.
    """

    def forward(
        self, x: Float[Tensor, "batch channels y x"], n: int
    ) -> Float[Tensor, "batch channels padded_y padded_x"]:
        raise NotImplementedError


class GlobePadding(Padding):
    """Pads in longitude (x) with ``mode`` and with zeros in latitude (y).

    ``mode="circular"`` is a global grid, periodic in longitude: Samudra's
    default. Any of ``torch.nn.functional.pad``'s modes works in longitude.
    """

    MODES = ("circular", "constant", "reflect", "replicate")

    def __init__(self, mode: str = "circular") -> None:
        super().__init__()
        if mode not in self.MODES:
            raise ValueError(f"mode must be one of {self.MODES}, got {mode!r}")
        self.mode = mode

    def forward(
        self, x: Float[Tensor, "batch channels y x"], n: int
    ) -> Float[Tensor, "batch channels padded_y padded_x"]:
        if n == 0:
            return x
        x = F.pad(x, (n, n, 0, 0), mode=self.mode)
        return F.pad(x, (0, 0, n, n), mode="constant")

    def extra_repr(self) -> str:
        return f"mode={self.mode!r}"


def as_padding(pad: "str | Padding") -> Padding:
    """``pad`` as a ``Padding``: a string is ``GlobePadding``'s longitude mode."""
    if isinstance(pad, Padding):
        return pad
    if isinstance(pad, str):
        return GlobePadding(pad)
    raise TypeError(f"pad must be a str or a Padding, got {type(pad).__name__}")
