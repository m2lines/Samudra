<!-- SPDX-FileCopyrightText: 2026 Samudra Authors -->
<!-- SPDX-License-Identifier: CC-BY-4.0 -->

# Multi-step fine-tuning for six-hour LLC + observation training

An experiment record, not intended to merge. It is the latest step of the six-hour
LLC + observation task, and the reference recipe for porting that task to the new
library API (#1147).

## Lineage

Each branch is stacked on the one before it:

| Branch | PR | Adds |
|---|---|---|
| `experiment/llc-observation-six-hour` | #1037 | The task: coarsened LLC4320 snapshots every six hours plus daily observed SST and SSH, a 29-step surface history, an initializer that builds the 3-D state, and three-day training windows (Jesse's runs) |
| `experiment/llc-obs-spike-diagnosis` | #1056 | β₂ = 0.95, fairer LLC baselines, post-training arms, `rollout_eval.py` (30-day rollouts) |
| `experiment/llc-obs-residual-scaling` | #1074 | A residual head scaled by the six-hour increment RMS; then (commit 938f7589a) forecast losses in state units and replay for snapshot training |
| `experiment/llc-obs-multistep-finetune` | this one | Multi-step fine-tuning stages (`make_stage.py`) and `llc-obs-attribution/rollout_attribution.py` |

## Short answer

- The #1074 follow-up recipe is the first six-hour recipe whose 30-day rollouts stay
  bounded and beat persisted anomaly on observed SST and SSH at every lead. The
  residual head alone blew up by day 14.
- Multi-step fine-tuning on top of it helps. It lowers day-30 observed SST error from
  0.69 to 0.62 °C against a control that trains just as long on the base recipe.
- LLC still doesn't improve the observation forecast: the observations-only arm
  is best on SST (0.53 °C at day 30).
- But the observations-only arm's good surface hides a growing instability below
  it. A small disturbance to its starting state grows 11× in temperature and salinity
  by day 30, and still accelerating. Its velocity fields become 68× rougher at every depth.
  The LLC-trained arm stays flat on every such measure. The recipe tames the surface;
  LLC training still stabilizes the velocities and the interior (see
  [Attribution](#attribution-what-keeps-the-rollouts-stable)).
- All of this is one seed, on LLC targets that still contain tides (#1051).

## The recipes

**Base recipe** (Beta job 249899, `mixed-residual-state-replay`, code 938f7589a).
Everything #1037's long mixed run used, except:

| Setting | Value |
|---|---|
| Mix | `llc-obs` for 3,000 updates, then 1,000 observation-only updates cooling linearly from 1e-4 to 1e-6 |
| Optimizer | AdamW, lr 1e-4, β = (0.9, 0.95), weight decay 0.01, clip 1.0, EMA |
| Head | `model.residual: increment_rms`, τ from the tidal LLC store (`increment_rms_tidal_v1.npz`) |
| Forecast loss | `snapshot.forecast_loss_units: state` (errors in normalized state units, not head units) |
| Replay | `fresh_examples: 4` of `gradient_accumulation_steps: 8`; `replay: {max_age: 250, per_month: 2}`; up to six replayed windows (leads to 21 days) |
| Windows | `history_steps: 29`, `forecast_steps: 12` (three days), `observation_stride: 4` |
| Loss weights | SST 0.5, SSH 0.5, reconstruction 0.1, completion 0.1 |
| Seed | 1729 |

Its observations-only twin (job 250358, `obs-residual-state-replay`) is the same with
`pretrain_mix: obs`.

**Multi-step fine-tuning arms** (code 81b87089f). Each arm starts from a base run's
EMA weights at update 3,000, before the observation-only cooldown, and runs six
stages of 520 updates at a constant lr of 1e-5, with no post-training phase.
Each stage starts from the previous stage's endpoint.

| Arm | Starts from | Windows (six-hour steps) per stage | Replay |
|---|---|---|---|
| A | mixed base @3000 | 20, 28, 40, 56, 84, 120 | off: full backpropagation through each window |
| B | observations-only twin @3000 | 20, 28, 40, 56, 84, 120 | off |
| C (control) | mixed base @3000 | 12 in every stage | on, as in the base |

A against C isolates multi-step fine-tuning. A against B asks whether LLC helps.
Stage 6 windows are 30 days, the length of the evaluation rollouts.

## Results

30-day rollouts with `rollout_eval.py` from #1056's validation origins: 60 for the
observations (2013-11-09 to 2014-07-01) and 24 for LLC (2012-09-21 to 2012-10-16).
These are validation origins, not a held-out test set, but no checkpoint was chosen
on them: every arm is scored at its endpoint.
RMSE over origins, physical units. `@3000` is before the cooldown and `@4000` is the end
of the base run.

**Observed SST (°C)**

| Estimate | Day 1 | Day 7 | Day 14 | Day 30 |
|---|---:|---:|---:|---:|
| Persistence | 0.217 | 0.593 | 0.82 | 1.28 |
| Persisted anomaly | 0.215 | 0.546 | 0.673 | 0.783 |
| Climatology | 0.774 | 0.776 | 0.779 | 0.787 |
| #1074 screen, whole-state head @3000 | 0.277 | 0.503 | 0.669 | 1.03 |
| #1074 screen, residual head @3000 | 0.199 | 0.437 | 1.84 | 2,970 |
| Base recipe, mixed @3000 | 0.212 | 0.497 | 0.592 | 0.732 |
| Base recipe, mixed @4000 | 0.211 | 0.474 | 0.554 | 0.664 |
| Base recipe, observations only @4000 | 0.210 | 0.464 | 0.545 | 0.673 |
| C: base recipe continued | 0.211 | 0.484 | 0.569 | 0.688 |
| A: multi-step, mixed | 0.211 | 0.472 | 0.541 | 0.623 |
| **B: multi-step, observations only** | 0.211 | **0.429** | **0.482** | **0.534** |

**Observed SSH (cm)**

| Estimate | Day 1 | Day 7 | Day 14 | Day 30 |
|---|---:|---:|---:|---:|
| Persistence | 0.583 | 3.56 | 5.53 | 7.74 |
| Persisted anomaly | 0.585 | 3.57 | 5.53 | 7.59 |
| Climatology | 7.80 | 7.80 | 7.80 | 7.82 |
| #1074 screen, whole-state head @3000 | 1.17 | 4.48 | 14.7 | 46.6 |
| #1074 screen, residual head @3000 | 9.62 | 22.6 | 571 | 1.4 × 10⁶ |
| Base recipe, mixed @3000 | 1.28 | 3.39 | 4.62 | 6.00 |
| Base recipe, mixed @4000 | 0.621 | 2.88 | 4.15 | 5.59 |
| Base recipe, observations only @4000 | 0.527 | 3.02 | 4.54 | 6.16 |
| C: base recipe continued | 1.10 | 3.18 | 4.43 | 5.89 |
| A: multi-step, mixed | 1.25 | 3.02 | 4.14 | **5.43** |
| B: multi-step, observations only | 0.643 | **2.81** | 4.16 | 5.51 |

**LLC, 24 origins (day 30).** Surface temperature °C, surface eastward velocity m/s.

| Estimate | Surface T | Surface u |
|---|---:|---:|
| Persistence | 1.37 | 0.182 |
| Training-year mean | 1.28 | 0.164 |
| Same season last year | 0.866 | 0.184 |
| Base recipe, mixed @3000 | 1.25 | 0.122 |
| Base recipe, mixed @4000 (after obs-only cooldown) | 1.17 | 0.175 |
| C: base recipe continued | 1.25 | 0.124 |
| A: multi-step, mixed | 1.02 | 0.126 |
| B: multi-step, observations only (LLC input path untrained) | 1.33 | 0.269 |

For scale, #1056's long runs (10,000+ updates, same script and origins) reached day-30
observed SST of 0.79–1.27 °C and SSH of 30–35 cm when mixed, and 2.5–4.4 °C and
46–112 cm observations-only.

**Reading the tables:**
- The base recipe fixes the blow-up: every arm built on it stays bounded and beats
  persisted anomaly on observed SST and SSH at days 7, 14 and 30.
- Multi-step fine-tuning beats the same number of updates on the base recipe
  (A against C) on observed SST and SSH from day 7, and on LLC surface temperature.
- B is best on observed SST. LLC training is worth about 0.09 °C of day-30 SST in the
  wrong direction, as in #1056.
- On LLC start dates, the base run's obs-only cooldown erases its velocity skill
  (0.122 → 0.175 m/s). B's LLC row isn't a fair comparison: B never trained its
  LLC input adapter (an identity 1×1 convolution per task), so it sees LLC inputs
  through an untrained path.
- Mixed arms are worse than observation-trained ones on day-1 SSH (1.1–1.3 against
  0.5–0.6 cm). The cooldown removes that gap, so a short obs-only phase after
  multi-step fine-tuning may be worth testing.

## Attribution: what keeps the rollouts stable?

`llc-obs-attribution/rollout_attribution.py` rolls each checkpoint 30 days from the
same origins and records, per day and channel:
- **growth:** the RMS difference between a rollout from the initialized state and
  one from that state plus white noise of 1 q per channel, divided by the noise RMS.
  Below 1 means the model damps a disturbance.
- **roughness:** the mean square of the prediction minus its 3×3 wet-neighbour mean,
  a measure of grid-scale noise.
- **drift:** the mean, RMS and largest value of the normalized prediction.

On 16 December we ran it on #1056's long runs (β₂ 0.95, 10,000 and 11,000
updates), whose observation-only run reached 4.4 °C SST error by day 30. There the
observation-only model amplified a disturbance 17× within a day and became
hundreds of times rougher everywhere, while the mixed one didn't. We credited
LLC4320 with the stability. This section adds arms A and B.

Observation origins (60). Values are medians over origins of each variable group's
mean over channels. "Roughness ×" is day 30 over day 1. "Interior T structure" is
the RMS of the normalized interior temperature (levels 10 and deeper) on day 1, where 0
means the model predicts the mean everywhere.

| Checkpoint | T/S growth, day 1 | T/S growth, day 30 | u/v growth, day 30 | T/S roughness × | u/v roughness × | SSH roughness × | Interior T structure | Largest \|u\| (σ), day 30 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| #1056 observations only @11000 | 17.1 | 215 | 3.46 | 563 | 536 | 243 | 0.142 | 21.9 |
| #1056 mixed @11000 | 5.07 | 4.62 | 0.182 | 3.15 | 1.3 | 24.3 | 0.527 | 2.79 |
| A: multi-step, mixed | 1.31 | 1.79 | 0.069 | 1.71 | 1.17 | 0.48 | 0.443 | 3.48 |
| B: multi-step, observations only | 1.19 | 10.9 | 4.37 | 5.15 | 67.8 | 0.39 | 0.246 | 50.1 |

The @10000 checkpoints of the long runs look the same as @11000.

**What this says:**
- **The new recipe removes the first-day amplification, with or without LLC.** Both
  arms start at 1.2–1.3× against 5× and 17× for the long runs. Both damp and smooth
  SSH, which roughened 24× even in the mixed long run.
- **Without LLC, velocities are still unstable.** B's velocity perturbations grow
  4.4× by day 30, against 0.07× for A. Its velocity fields get 68× rougher. For
  eastward velocity that's 50–130× in every depth band, least at the surface, so
  it isn't a surface problem spreading down. Its largest eastward velocity reaches 50 standard deviations by day 30.
- **B's interior perturbation growth is still accelerating.** T/S growth goes 1.2, 2.9, 5.1
  and 10.9 at days 1, 7, 16 and 30. That's a doubling time of about 13 days late in
  the month, with no sign of leveling off. It is almost the same on every origin
  (10.9–11.0 at day 30), so it looks like a mode of the model, not of the flow.
- **None of this shows in B's surface scores yet.** SST and SSH are the only fields
  scored on observation origins, and B is best on SST through day 30. We expect
  longer rollouts to expose it; that is untested.
- **A is the most stable checkpoint on every measure.** LLC
  training now earns its keep in the velocities and the interior, not the surface.
- **B infers a thinner interior** (structure 0.25, against 0.44 for A), though
  more than the long observation-only run (0.14).

Fields, error maps at days 1, 7, 14 and 30, and the per-day tables are on Beta under
`attribution-20261215/{long-runs-beta0.95,msft-A,msft-B}/`. To reproduce the table,
copy the three `rollout_daily.parquet` files and run:

```bash
uv run --with duckdb python experiments/llc-obs-attribution/summarize_attribution.py \
  long-runs-beta0.95/rollout_daily.parquet msft-A/rollout_daily.parquet msft-B/rollout_daily.parquet
```

## Caveats

- One seed (1729) per arm, from 4,000-update screen runs. #1056's spikes depended
  on data order, so differences of a few hundredths of a degree are not settled.
- The base recipe changed two things at once (state-unit losses and replay), so we
  don't know which one fixed the blow-up.
- The LLC targets still contain tides (#1051), and τ comes from the tidal store.
- A, B and C have no post-training phase; the base @4000 does. Compare A with C, not
  A with the base @4000.
- The 24 LLC origins span under four weeks of 2012, so the LLC numbers are noisy.
- The attribution diagnostics are from observation origins, where there is no
  interior truth: they measure how the forecast behaves, not whether it is right.

## What to port (#1147)

In order:
1. #1037's `snapshot_objective`, the shared core. #1147's `check_m0` compares the port
   against it.
2. The base recipe: the residual head with increment-RMS scaling,
   `forecast_loss_units: state`, snapshot replay, and β₂ = 0.95 (commit 938f7589a
   and #1056).
3. Multi-step fine-tuning as a second stage: `make_stage.py` here, plus the changes
   under `src/samudra/observations/` on this branch (`snapshot.py`, `snapshot_data.py`,
   `state.py`, `config.py`, `train.py`).

## Provenance

All runs are on Beta (four B200s each), container
`ghcr.io/m2lines/ocean-emulator-physicsnemo@sha256:7d78e8fb9592abdf046d88e55004f15cfe34f0c8ee38b17d83e98cc05b6f82c4`.
Paths are under `/projects/ny/lz1955/multiscale/amerose/runs/`. Each run root's
`code/<sha>/` is a `git archive` of the commit that ran.

| Run | Jobs | Code | Run root | Checkpoint (sha256 prefix) | GPU-h |
|---|---|---|---|---|---:|
| Base, mixed | 249899 | 938f7589a | `residual-screen-20261212/mixed-residual-state-replay` | @3000 943718d145a4, @4000 20de53496148 | 21 |
| Base, observations only | 250358 | 938f7589a | `residual-screen-20261212/obs-residual-state-replay` | @3000 77382a74373e, @4000 482bddb77e04 | 13 |
| Arm A | 250381–250386 | 81b87089f | `multistep-finetune-20261215/msft-A-stage{1..6}` | stage 6 98480eedf88e | 60 |
| Arm B | 250393–250398 | 81b87089f | `multistep-finetune-20261215/msft-B-stage{1..6}` | stage 6 52eb656ba000 | 35 |
| Arm C | 250387–250392 | 81b87089f | `multistep-finetune-20261215/msft-C-stage{1..6}` | stage 6 b0fe2779b8ea | 18 |

Stage jobs and their parent checkpoints are listed in
`multistep-finetune-20261215/jobs.tsv`.

| Rollouts | Job | Code | Output |
|---|---|---|---|
| #1074 screen, whole-state and residual heads @3000 | 248592, 248591 | ddbe0d92b | `residual-screen-20261212/rollouts/mixed-{whole,residual}-3000/` |
| Base, mixed @3000 and @4000 | 250342 | 938f7589a | `residual-screen-20261212/rollouts/mixed-residual-state-replay/` |
| Base, observations only @3000 and @4000 | 250840 | 3951a48a5 | `multistep-finetune-20261215/rollouts/twin/` |
| Arms A, B, C | 250842, 250843, 250841 | 3951a48a5 | `multistep-finetune-20261215/rollouts/msft-{A,B,C}/` |
| Attribution, #1056 long runs @10000 and @11000 | 250518 | 3951a48a5 | `attribution-20261215/long-runs-beta0.95/` |
| Attribution, arms A and B | 251497, 251498 | 3951a48a5 | `attribution-20261215/msft-{A,B}/` |

Attribution used white noise of 1 q from `increment_rms_tidal_v1.npz`, seeded per origin.

Every rollout manifest records the same preparation hash (`3fb27c8f…`) and
evaluation code hash (`bf1ec275…`). Each output directory has
`rollout_manifest.json`, `rollout_scores.parquet` and per-shard `scores-part-*.csv.gz`.

To reproduce the tables, run on the Beta login node (standard library only):

```bash
cd /projects/ny/lz1955/multiscale/amerose/runs
python3 multistep-finetune-20261215/summarize_rollouts.py \
  residual-screen-20261212/rollouts/{mixed-whole-3000,mixed-residual-3000,mixed-residual-state-replay} \
  multistep-finetune-20261215/rollouts/{twin,msft-A,msft-B,msft-C}
```

(`summarize_rollouts.py` is this directory's copy.) The stage configs are each
run's `train.yaml`, written by `make_stage.py` from the base run's `train.yaml`.
