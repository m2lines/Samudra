<!--
SPDX-FileCopyrightText: 2026 Samudra Authors
SPDX-License-Identifier: Apache-2.0
-->

# Residual scaling for six-hour LLC + observation training

Status: the screen (plan step 2) launched on 2026-12-12 on the **tidal** LLC store,
not waiting for the detided one (#1051), to get a first read on the head quickly.
Its SSH scale is therefore mostly tide (see "Caveat" below). Stacked on #1056
(spike diagnosis), which is stacked on #1037.

## Why

Over 30-day rollouts, LLC-trained runs drift far less than observation-only runs,
but at 72 hours observation-only still wins. The six-hour model also predicts whole
states, so on LLC its SST is about 4× worse than persistence even though SST is an
input (#1056's report). On OM4, predicting each step's change in units of the
channel's typical change, with the loss compared in those units (Δ-norm, #1043),
gave our leading 1° model. This branch brings that head to the six-hour snapshot task.

## What changed

- `SurfaceInitializedConfig.residual: increment_rms` puts #1043's `ResidualHead`
  (copied unchanged from `main`) after the evolution network:
  `x[t+6h] = x[t] + q · d`. q is each channel's typical six-hour change divided by
  its normalization std. Unset, the model predicts whole states as before.
- The snapshot objective compares forecast errors in the head's units, (prediction −
  target) / q, for both LLC and observation targets. Two differences from #1043:
  - The initializer's reconstruction and completion terms stay in state units; the
    head only touches the evolution network.
  - q is divided by its geometric mean over the 205 channels before the loss uses it.
    Per channel the weighting is #1043's 1/q², but the forecast loss keeps roughly
    its current size, so it doesn't swamp the initializer terms or pin the gradient
    clip at 1.0.
- `data.increment_rms` points at an `.npz` written by
  `python -m samudra.observations.snapshot_increments <train.yaml> <out.npz>`: the
  RMS over wet cells of six-hour changes of the 205 LLC channels over the LLC
  training split, in physical units. Observations give only daily SST and SSH, so
  all channels, SST and SSH included, take their scale from LLC. The run manifest
  records the file's SHA-256, and the head saves q in checkpoints, so a run can't
  resume or be evaluated with another scale.
- `rollout_eval.py` builds residual models with the data's q.

## Plan

1. Write `increment_rms.npz` from the **detided** LLC store (#1051): SSH's typical
   six-hour change is mostly tide until the tides are filtered out. A detided store
   also needs a new snapshot preparation, because the preparation pins the LLC
   store's metadata checksum.
2. Screen, about 4,000 updates each, β₂ 0.95, detided LLC: {observations only,
   LLC + observations} × {whole state, residual}. Score each with `rollout_eval.py`
   (72 h and 30 days).
3. Candidate: the best arm with the full 11,000-update recipe against its
   observation-only control, three seeds each.

## Running the screen

On Beta, run root `/projects/ny/lz1955/multiscale/amerose/runs/residual-screen-20261212`:

1. `prepare.sbatch` (one standard node, since the test QOS was full) writes
   `increment_rms_tidal_v1.npz` from the tidal store with `snapshot_increments`,
   preflights the mixed residual arm for 100 updates, and runs the 5-day
   observation normalization refit for OM4 v2026-09 (#1077) alongside.
2. `screen.sbatch <arm>` for each of `obs-whole`, `obs-residual`, `mixed-whole`
   and `mixed-residual`, queued after step 1 succeeds: β₂ 0.95, 3,000 main updates
   then the 1,000-update observation cooldown, on four GB200s each.

Slurm jobs, submitted with the run root's `submit.sh`: prepare 248417; arms
248418 (mixed-residual), 248419 (obs-residual), 248420 (mixed-whole) and 248421
(obs-whole). Code: `42a6f78ce` (the screen) and `4f6293eec` (`main`, for the refit).

**Observed-SSH scale (added 2026-12-12).** At update 1,000 the obs-only residual
arm had better SST than whole-state (24 h RMSE 0.207 against 0.281 °C) but worse
SSH (7.6 against 1.3 cm): the tidal SSH scale is about 1.0 m per six hours. A
second residual pair, `obs-residual-obsssh` and `mixed-residual-obsssh`, takes
SSH's scale from observed daily SSH instead (`snapshot_increments --ssh
observations`: the RMS of daily DUACS changes over the observation training split,
divided by four steps per day) and keeps LLC's scale for the other 204 channels.
`increments.sbatch` writes `increment_rms_obsssh_v1.npz`, and the pair runs after it.

Caveat: with tides in the store, SSH's typical six-hour change is mostly tide, so
q for SSH is far larger than SSH's change in the daily observations. The residual
arms then weigh observation SSH errors less than the whole-state arms do. Surface
temperature is less affected: sub-daily variability (diurnal heating and tides) is
24% of its variance at six-hour sampling, against 94% for SSH (#1051). Compare SSH between arms with that in mind,
and rerun the screen once the detided store exists.

## Tests

`tests/test_snapshot_residual.py`:
- the increment RMS of linear trajectories equals their slopes;
- a network that predicts no change persists the state (a whole-state model returns zeros);
- whole-state and residual checkpoints refuse to load into each other's models;
- doubling the loss scale quarters the forecast loss and leaves the initializer terms alone;
- residual training resumes bit for bit.
