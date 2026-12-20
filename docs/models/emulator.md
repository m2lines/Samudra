<!--
SPDX-FileCopyrightText: 2026 Samudra Authors

SPDX-License-Identifier: CC-BY-4.0
-->

# Emulator

A model has two parts. The *network* is the architecture: given the current
state and forcing, it returns the next state. The *emulator* wraps a network
and turns one forward pass into a forecast. It zeroes land in the network's
output, turns it into states through its *target*, and feeds predictions back
in as input history.

A network is any `torch.nn.Module` whose `forward(prognostic, boundary, grid)`
returns `(batch, output_steps * prognostic_channels, lat, lon)`. Keyword inputs
to `Emulator.step`, such as a noise vector, pass through to the network.

The target says what the network predicts. `States`, the default, has it
predict the next states. `Increments` has it predict increments on the newest
input, which is what `model.residual` builds. A new parameterization of the
prediction is a new subclass of `Target`. Samudra,
samudra-multi and SamudraMini are networks; their configs build them wrapped
in an `Emulator`.

Training rollouts belong to an *objective*, not to the emulator: `Rollout`
(`samudra.objective`) steps the emulator over a batch and sums the per-step
losses, comparing them in `Emulator.loss_coordinates`, the target's coordinates, so
that an `Increments` target trains on increments.

::: samudra.emulator

::: samudra.objective

::: samudra.targets
