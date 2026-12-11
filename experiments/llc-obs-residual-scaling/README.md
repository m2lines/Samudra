<!--
SPDX-FileCopyrightText: 2026 Samudra Authors
SPDX-License-Identifier: Apache-2.0
-->

# Residual scaling for six-hour LLC + observation training

Status: code and tests done; nothing has run yet. Stacked on #1056 (spike diagnosis), which is stacked on #1037.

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

## Tests

`tests/test_snapshot_residual.py`:
- the increment RMS of linear trajectories equals their slopes;
- a network that predicts no change persists the state (a whole-state model returns zeros);
- whole-state and residual checkpoints refuse to load into each other's models;
- doubling the loss scale quarters the forecast loss and leaves the initializer terms alone;
- residual training resumes bit for bit.
