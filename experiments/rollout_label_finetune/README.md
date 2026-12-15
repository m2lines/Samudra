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
| EP → blend λ = 0.25 | error-persistence run (#1068) | `blend_const_0p25/` | Is there a λ between the two labels that beats both? |
| EP → blend λ = 0.5 | error-persistence run (#1068) | `blend_const_0p5/` | (with EP → snap back, λ = 1, points on one curve) |
| EP → blend λ = 0.75 | error-persistence run (#1068) | `blend_const_0p75/` | |
| EP → blend, snap back first | error-persistence run (#1068) | `blend_snap_back_first/` | λ falls 0.9 → 0.1 across each rollout (not yet run) |
| EP → blend, EP first | error-persistence run (#1068) | `blend_ep_first/` | λ rises 0.1 → 0.9 across each rollout (not yet run) |
| EP → snap back, multiscale loss | error-persistence run (#1068) | `snap_back_multiscale/` | Does grading block-mean errors (whole grid, 30- and 10-cell tiles) fix heat uptake? |
| EP → snap back, multiscale × 0.01 | error-persistence run (#1068) | `snap_back_multiscale_w0p01/` | The same with block and cell terms about equal: what does the weighting trade? |

All three use the same schedule, seed, data and eval as their bases. `submit.sh` runs each on
the full 8-GPU lab share, chained one after another, with each eval running before the next
train. A preflight runs one debug epoch of the 64-step stage on one GPU first, to measure memory.

Single runs of the same recipe have differed by 8 ZJ/yr in the 0–700 m heat-content trend
(#1065), so trend differences smaller than that are not evidence. One-step skill, skill over
the first 16 steps, and the noise-perturbation test are less noisy.

The *blend* runs (`rollout_label: blend`) shift each label after the first step by (1 − λ) times
the model's current error, so λ = 1 is snap back and λ = 0 is error persistence. `rollout_lambda`
sets λ at the second step and at the last, ramped linearly between. The first round holds λ
constant at 0.25, 0.5 and 0.75, to find where between the two labels the trade-off between one-step
skill and rollout stability is best. The two ramped configs (0.9 → 0.1 and 0.1 → 0.9, both
averaging 0.5) ask whether snap back should come early or late in a rollout; they wait on that
answer. The blend runs ran on Empire AI Beta (4 B200 per run, gradient accumulation 8 for the
same global batch of 32), not through `submit.sh`. EP → snap back was also rerun there from the
error-persistence run (the first one started on Torch and resumed on Beta at epoch 23 with a
different GPU count), so every point on the λ curve comes from the same pipeline, and the two
runs of it give a rough measure of run-to-run noise.

The *multiscale* run (`snap_back_multiscale/`) is EP → snap back with the loss from the
`feature/multiscale-integral-loss` branch, cherry-picked here. Rolling out EP → snap back's final
checkpoint from four start dates 5–20 days apart gave heat-uptake trends within ±0.25 ZJ/yr
(14.95–15.45 against OM4's 9.8), so the 8 ZJ/yr swings between ladder checkpoints are differences
between the checkpoints, not rollout noise. Nothing in the cell loss pins the trend down. On the
EP base's rollouts the block-mean terms are 3–27× the cell MSE for temperature and grow with
lead, so the coherent error that becomes drift is most of the error the cell MSE barely weighs.

