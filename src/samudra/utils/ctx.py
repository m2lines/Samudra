# SPDX-FileCopyrightText: 2026 Samudra Authors
#
# SPDX-License-Identifier: Apache-2.0

import dataclasses
import functools
from typing import Self

import torch

from samudra.constants import Lat, Lon
from samudra.geometry import Geometry
from samudra.variables import Variables


@dataclasses.dataclass(frozen=True)
class BatchGrid:
    """A batch's input and output grids as 1-D coordinate axes, on the CPU.

    Experimental: networks that build positional features or query an output
    grid read these, but 1-D axes describe only a rectilinear grid. Code that
    needs where cells are reads ``ctx.geometry`` instead.

    - ``input_resolution_cpu``: the input grid's ``(lat, lon)`` axes.
    - ``output_resolution_cpu``: the output grid's, the same as the input's
      except for multi-resolution models.
    """

    input_resolution_cpu: tuple[Lat, Lon]
    output_resolution_cpu: tuple[Lat, Lon]


@dataclasses.dataclass(frozen=True, kw_only=True)
class StepContext:
    """What every step of a batch shares, passed to the network and the loss.

    The data builds it (``OceanData.context()``); code reads it.

    - ``geometry``: the cells of the grid the emulator predicts on (its
      prediction's and label's grid): their coordinates, areas and wet masks,
      and area- and volume-weighted reductions (``samudra.geometry``).
    - ``variables``: what each channel of a prediction, history or forcing
      tensor is (``samudra.variables``).
    - ``grid``: experimental, the input and output grids' 1-D axes
      (``BatchGrid``).
    - ``label_mask``: the wet mask of each channel of a prediction,
      ``(1|B, output_steps * prognostic channels, y, x)``, derived from the
      two above. ``Emulator.step`` zeroes land with it and losses mask with it.

    Every tensor in it has a leading axis of 1 (the whole grid, shared by the
    batch's windows) or of the batch's windows (tiles), so it broadcasts
    against the batch either way.
    """

    geometry: Geometry
    variables: Variables
    grid: BatchGrid

    @functools.cached_property
    def label_mask(self) -> torch.Tensor:
        # Cached, not a field: step and the loss read it every step, and a
        # field the constructor doesn't take breaks dataclasses.replace.
        return self.geometry.wet_at(self.variables.prediction.levels)

    def to(self, device: torch.device) -> Self:
        """The same context with its tensors on ``device``; the experimental
        ``grid`` axes stay on the CPU.
        """
        return dataclasses.replace(self, geometry=self.geometry.to(device))

    def tensors(self) -> tuple[torch.Tensor, ...]:
        """Every tensor on the context's device, for a CUDA stream to keep alive."""
        return (*self.geometry.tensors(), self.label_mask)
