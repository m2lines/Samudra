<!--
SPDX-FileCopyrightText: 2026 Samudra Authors

SPDX-License-Identifier: CC-BY-4.0
-->

# Emulator

A model has two parts. The *network* is the architecture: given the current
state and forcing, it returns the next state. The *emulator* wraps a network
and turns one forward pass into a forecast. It zeroes land in the network's
output, applies the optional residual head, and feeds predictions back in as
input history.

A network is any `torch.nn.Module` whose `forward(prognostic, boundary, grid)`
returns `(batch, output_steps * prognostic_channels, lat, lon)`. Samudra,
samudra-multi and SamudraMini are networks; their configs build them wrapped
in an `Emulator`.

Training rollouts belong to an *objective*, not to the emulator: `Rollout`
(`samudra.objective`) steps the emulator over a batch and sums the per-step
losses, comparing them in `Emulator.loss_coordinates` so that a residual
head trains on increments.

::: samudra.emulator

::: samudra.objective

::: samudra.models.residual
