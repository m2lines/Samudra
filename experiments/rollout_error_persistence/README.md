<!--
SPDX-FileCopyrightText: 2026 Samudra Authors

SPDX-License-Identifier: Apache-2.0
-->

# Rollout labels: error persistence vs. data

An experiment record, not intended to merge. It tests `rollout_label: error_persistence` (PR #1067) against the 1°
Δ-norm 2→1 control of #1065 (run `2026-12-07-dn-main-onedeg-2to1-rust`, code `6ffa835e`).

## The question

Training rolls the model out 8 steps. From the second step on, its input is its own prediction, but the default label
is the data's next state, so the loss asks the model to erase its accumulated error in one step. With Δ-norm, a small
error in a slowly changing channel becomes a label many typical changes large. `error_persistence` grades each later
step on the step the model takes from its own state against the step the data took.

The Solver-as-Teacher probe (#1066) estimated how close each label is to what OM4 does next from a perturbed state.
For errors the size of Samudra's, the error-persistence label was 40–67% closer in Δ-norm units. This run asks
whether training on it changes skill or stability.

## The run

Code: `6ffa835e` plus the #1067 commit. Config: `onedeg_2to1/`, identical to
`experiments/delta_norm_main_controls/onedeg_2to1/` except `rollout_label: error_persistence` and the run names. The
job shape (4 GPUs × accumulation 2, seed 15, Rust loader, 70 epochs) and the eval and metrics jobs are the control's,
through `submit.sh`.

## Predictions, written before the run

1. Training is stable: no NaN or inf, and the epoch-70 validation loss is within 10% of the control's 0.254. The
   validation loss is one-step, so it should barely move.
2. One-step RMSE (598 forecasts from 2014-10-20, `one_step.py` from #980) is within ±5% of the control's at every
   depth.
3. The eight-year rollout is stable: no NaN, and the annual-mean hottest SST stays below 45 °C.
4. Weak, because #1065 found an 8 ZJ/yr difference in 0–700 m OHC trend between two otherwise matching runs: the
   0–700 m trend is closer to OM4's +9.2 ZJ/yr than the control's −8.0.

Multi-step skill from true initial states (lead times of 2–16 steps) is the main measurement, but I have no confident
direction for it: the new label no longer trains the model to steer back toward the data, which could cost skill at
longer leads even if the steps themselves improve.
