<!--
SPDX-FileCopyrightText: 2026 Samudra Authors

SPDX-License-Identifier: Apache-2.0
-->

# Δ-norm on main: controls and the ½° test

An experiment record, not intended to merge.

Δ-norm is the scaled-residual setup: the model predicts the one-step change,
scaled by its RMS τ, and a normalized-delta loss weights each channel by
τ/σ. The November runs used experiment branches. Main now has the feature
(#1043) and the published increment RMS stores (#1063), so these runs check
that main reproduces the November result, then test whether Δ-norm helps at ½°.

| Run | Config | Question |
| --- | --- | --- |
| 1° control | `onedeg_2to1/` | Does main reproduce Δ-norm 2→1 (#984)? |
| ½° Δ-norm 2→1, two-job recipe | `halfdeg_2to1/`, then a fine-tune config | Does Δ-norm beat Samudra 2 at ½°? |
| ½° Samudra 2 | `halfdeg_samudra2/` | The ½° baseline, retrained on main with v2026-09 |

¼° runs only if Δ-norm wins at ½°.

## 1° control

Same recipe as #984: 2 inputs, 1 output, 70 epochs, batch 4 on 4 GPUs with
gradient accumulation 2, lr 6e-4 cosine, EMA 0.999, 8 rollout calls,
whole-grid weighting (`loss: legacy_mse`), and seed 15. It differs from #984 in three ways:

- **Code:** main at 653e9320 plus two cherry-picked feature PRs. #1064 lets
  the Rust loader read a stored `hfds_anomalies`. #1020 starts a fresh EMA when
  fine-tuning; it doesn't affect this run.
- **τ:** the published `OM4_increment_rms.zarr`, computed over the full record
  (1958–2022). #984 used a store computed in November.
- **Loader:** the Rust loader on a staged copy of the 1° store
  (`scripts/stage_stored_anomalies.py`). #984 used the Python loader.

Run with `submit.sh` (see its header). It chains train, eval and metrics.

### Pre-registered predictions

1. The Rust loader keeps the GPUs busy. The median data wait is under 0.1 s
   per step, and GPU utilization stays above 50%, so the scheduler doesn't kill
   the job.
2. Training is stable: no NaN or inf loss, and the validation loss follows
   #984's curve to within 10% at epoch 70.
3. One-step RMSE for `thetao` and `so`, against OM4 over 2015–2022, is within
   ±3% of #984's.
4. The 8-year rollout doesn't blow up. As in #984, it misses most of OM4's
   0–700 m warming: the trend is below +5 ZJ/yr against OM4's +9.3.

## ½° runs

Both runs read a staged copy of the published ½° store
(`Samudra/v2026-09/om4_halfdeg` on OSN), made with
`scripts/stage_stored_anomalies.py`. Both use the same 40-day training
horizon and run at batch 2 × accumulation 4 on 4 GPUs. That keeps the 1°
control's effective batch of 32 but halves the BatchNorm batch. The Δ-norm run
doesn't fit at batch 4: its one-GPU preflight used 86–88 GB and ran out of
memory on the 95 GB GPU. Samudra 2 fits at batch 4 (57 GB) but matches the
Δ-norm run here, so batch size isn't a second difference between them.

- **Δ-norm 2→1** (`halfdeg_2to1/`) is the 1° control's recipe at ½°. It's job 1
  of the two-job recipe. Job 2 is a late + long fine-tune from its final EMA
  weights at lr 1e-5, with rollout calls rising from 12 to 64. At 1°, 64 calls
  at batch 1 used 35 GB, so at ½° they would need about 140 GB, more than the
  96 GB per GPU. A memory preflight will set the ½° ladder before that job
  starts.
- **Samudra 2** (`halfdeg_samudra2/`) is the paper's ½° recipe
  (`Samudra/models/samudra2-paper/halfdeg` on OSN): full-state outputs, two
  steps per call, a dynamic loss with limit 20, and 4 calls.

### Pre-registered predictions

5. Neither ½° run blows up in the eight-year rollout. The test is that SST stays
   below 40 °C and global-mean `thetao` stays within 0.5 °C of OM4.
6. One-step RMSE for `thetao` and `so` over 2015–2022 is lower for plain
   Δ-norm 2→1 than for Samudra 2.
7. Samudra 2 at ½° misses most of OM4's 0–700 m warming: its trend is below
   +5 ZJ/yr. After the fine-tune, Δ-norm 2→1's trend is between +4.7 and
   +14 ZJ/yr, within 50% of OM4's +9.3.
