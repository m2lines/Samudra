# SPDX-FileCopyrightText: 2026 Samudra Authors
#
# SPDX-License-Identifier: Apache-2.0

"""Training losses: ``loss(prediction, label, grid)`` per channel.

A loss returns one value per prognostic channel, so an objective can weight
channels and log them. ``mse`` is the mean squared error over ocean cells;
``from_metric`` builds the others by name. ``DynamicLoss`` reweights channels
so each contributes about equally (Samudra 2's loss), and ``GradientLoss``
adds a penalty on spatial gradients.
"""

from samudra.utils.loss import DynamicLoss, GradientLoss, LossFnWithContext
from samudra.utils.loss import loss_fn_from_metric as from_metric
from samudra.utils.loss import wet_cell_mse as mse

__all__ = ["DynamicLoss", "GradientLoss", "LossFnWithContext", "from_metric", "mse"]
