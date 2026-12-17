# SPDX-FileCopyrightText: 2026 Samudra Authors
#
# SPDX-License-Identifier: Apache-2.0

from typing import NamedTuple

import torch
import xarray as xr

from samudra.utils.ctx import BatchGrid


class RolloutLoss(NamedTuple):
    """A rollout's per-channel loss (summed over steps) and its rollout penalty."""

    loss_per_channel: torch.Tensor
    penalty: torch.Tensor
    band_error: torch.Tensor
    """The penalty's rollout-mean signed error per band, detached."""


class TrainBatchOutput:
    def __init__(
        self,
        loss: torch.Tensor,
        loss_per_channel: torch.Tensor,
        penalty: torch.Tensor | None = None,
        band_error: torch.Tensor | None = None,
    ):
        self.loss = loss
        self.loss_per_channel = loss_per_channel
        self.penalty = penalty
        self.band_error = band_error


class ValBatchOutput(TrainBatchOutput):
    def __init__(
        self,
        loss: torch.Tensor,
        loss_per_channel: torch.Tensor,
        input_data: torch.Tensor,
        target_data: torch.Tensor,
        gen_data: torch.Tensor,
        ctx: BatchGrid,
    ):
        super().__init__(loss, loss_per_channel)
        assert target_data.shape == gen_data.shape
        self.input_data = input_data
        self.target_data = target_data
        self.gen_data = gen_data
        self.ctx = ctx


class ModelInferenceOutput:
    def __init__(
        self,
        prediction: torch.Tensor,
        target: torch.Tensor,
        time: xr.DataArray,
        final_prognostic: torch.Tensor | None = None,
    ):
        assert prediction.shape == target.shape
        self.prediction = prediction
        self.target = target
        self.time = time
        self.final_prognostic = (
            prediction[-1].unsqueeze(0)
            if final_prognostic is None
            else final_prognostic
        )
