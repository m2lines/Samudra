<!--
SPDX-FileCopyrightText: 2026 Samudra Authors

SPDX-License-Identifier: Apache-2.0
-->

# Long-rollout fine-tunes with each rollout label

An experiment record for PR #1068; not intended to merge.

A *long-rollout fine-tune* takes a trained 1° Δ-norm 2→1 model and fine-tunes it on rollouts
that lengthen from 12 to 64 five-day steps (60 to 320 days) at a constant learning rate of
1e-5. It is #1007's recipe, which gave Δ-norm 2→1 a stable rollout and OM4's upper-ocean
warming trend. #1007's fine-tune graded every step with *snap back*: land on the data. This
experiment asks how that interacts with *error persistence*, which grades steps 2 and later on
the step the model takes from its own state against the data's step (`rollout_label`).

| Run | Base model (70 epochs, 8 steps) | Fine-tune label | Question |
| --- | --- | --- | --- |
| control → snap back | #1065 control (snap back) | `snap_back/` | Does #1007's result reproduce on main? |
| EP → snap back | error-persistence run (#1068) | `snap_back/` | Learn the dynamics with EP, then restoring with snap back |
| EP → EP | error-persistence run (#1068) | `error_persistence/` | Does EP alone hold up on long rollouts? |

All three use the same schedule, seed, data and eval as their bases. `submit.sh` runs each on
the full 8-GPU lab share, chained one after another, with each eval running before the next
train. A preflight runs one debug epoch of the 64-step stage on one GPU first, to measure memory.

Single runs of the same recipe have differed by 8 ZJ/yr in the 0–700 m heat-content trend
(#1065), so trend differences smaller than that are not evidence. One-step skill, skill over
the first 16 steps, and the noise-perturbation test are less noisy.
