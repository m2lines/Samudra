# SPDX-FileCopyrightText: 2024 Allen Institute for Artificial Intelligence
# SPDX-FileCopyrightText: 2026 Samudra Authors
#
# SPDX-License-Identifier: Apache-2.0

import torch

from samudra.aggregator.loss import (
    get_channel_loss_dict,
    get_depth_loss_dict,
    get_variable_loss_dict,
)
from samudra.constants import DataLayout
from samudra.objective import TrainBatchOutput
from samudra.utils.distributed import all_reduce_mean
from samudra.utils.output import ValBatchOutput
from samudra.utils.wandb import Metrics


class TrainAggregator:
    """Aggregates train statistics for an epoch.

    With a ``data_layout``, it also averages each batch's per-channel loss and
    logs it by channel, depth and variable; without one, only the loss.
    """

    def __init__(self, data_layout: DataLayout | None):
        self.data_layout = data_layout
        self._n_batches = 0
        self._loss = torch.tensor(torch.nan)
        self._loss_per_channel = torch.tensor(torch.nan)

    @torch.no_grad()
    def record_batch(self, batch: TrainBatchOutput | ValBatchOutput):
        if self._n_batches == 0:
            self._loss = batch.loss
        else:
            self._loss += batch.loss
        if self.data_layout is not None:
            if batch.loss_per_channel is None:
                raise ValueError(
                    "a batch has no loss_per_channel, but the aggregator logs one "
                    "by its layout"
                )
            if self._n_batches == 0:
                self._loss_per_channel = batch.loss_per_channel
            else:
                self._loss_per_channel += batch.loss_per_channel
        self._n_batches += 1

    @torch.no_grad()
    def get_logs(self, label: str = "train") -> Metrics:
        loss = self._loss / self._n_batches
        logs = {f"{label}/mean/loss": loss}

        if self.data_layout is not None:
            loss_per_channel = self._loss_per_channel / self._n_batches
            logs |= {
                **get_depth_loss_dict(
                    label, loss_per_channel, data_layout=self.data_layout
                ),
                **get_variable_loss_dict(
                    label, loss_per_channel, data_layout=self.data_layout
                ),
                **get_channel_loss_dict(
                    label, loss_per_channel, data_layout=self.data_layout
                ),
            }
        meaned_logs = {}
        for key in sorted(logs.keys()):
            meaned_logs[key] = float(all_reduce_mean(logs[key].detach()).cpu().numpy())

        return meaned_logs
