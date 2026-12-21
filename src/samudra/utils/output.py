# SPDX-FileCopyrightText: 2026 Samudra Authors
#
# SPDX-License-Identifier: Apache-2.0

from typing import TYPE_CHECKING

import torch
import xarray as xr

from samudra.utils.ctx import BatchGrid

if TYPE_CHECKING:
    from samudra.emulator import RolloutState


class TrainBatchOutput:
    def __init__(self, loss: torch.Tensor, loss_per_channel: torch.Tensor):
        self.loss = loss
        self.loss_per_channel = loss_per_channel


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
        final_state: "RolloutState | None" = None,
    ):
        assert prediction.shape == target.shape
        self.prediction = prediction
        self.target = target
        self.time = time
        # The rollout state after the last step: pass it as the next chunk's
        # `initial` to continue the rollout, memory and all.
        self.final_state = final_state

    @property
    def final_prognostic(self) -> torch.Tensor:
        """The input history after the last step (the last prediction, for an
        output built without a rollout state).
        """
        if self.final_state is None:
            return self.prediction[-1].unsqueeze(0)
        return self.final_state.history
