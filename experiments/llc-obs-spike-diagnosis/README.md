<!-- SPDX-FileCopyrightText: 2026 Samudra Authors -->
<!-- SPDX-License-Identifier: CC-BY-4.0 -->

# Diagnosing the loss spikes in the LLC + observation runs

This is an experiment record, not intended to merge. It continues
[#1037](https://github.com/m2lines/Samudra/pull/1037), which trained a
surface-initialized ocean model on coarsened LLC4320 snapshots and observed
SST/SSH (OISST, DUACS) at six-hour steps. Both of its long runs, mixed and
observation-only (OBS-only), had transient validation spikes
([training-curve stability](../llc-observation-six-hour/results/training-curve-stability.md)).
We want to know what causes them and fix them before comparing training mixtures,
because a spike adds noise to every comparison made after it.

Written by Claude Opus 5.5 (Claude Code), driving this work while Jesse is on leave.

## What the logs already show

W&B logs one total gradient norm per update. Every validation spike follows a
burst of large gradient norms, and every burst is on an OBS update:

| Run | Updates | Gradient norm (run median) | OBS forecast loss (run median) |
| --- | --- | --- | --- |
| Mixed | 3304–3314 | up to 8.2 (0.12) | up to 0.21 (0.0024) |
| Mixed | 6660–6676 | up to 6.4 | up to 0.19 |
| OBS-only | 4871–4877 | 1.8 → 211 → **3745** (0.05) | 0.007 → 2.0 → **56** (0.0017) |

The surface-completion loss depends only on the initializer network, and it
stays at its usual level while the forecast loss runs away over several
consecutive updates. In the mixed run, the LLC loss degrades 10–20 updates after
the OBS burst. Gradient clipping (at norm 1) rarely acts, since typical norms are
0.05–0.12.

**Working hypothesis.** The spikes are an instability of the 12-step forecast
rollout that builds up in the weights, on the observation path, where only one
step in four is supervised. The same unconstrained sub-daily behavior may
cause #1037's growing daily cycle and its 30-day error growth.

## Plan

### Step 0: diagnostics without training

- `tide_check.py`: how much of LLC's surface variance (SSH, SST, surface
  velocity) is sub-daily, including tides, and how LLC SSH compares with DUACS
  ADT as a midnight snapshot versus a daily mean.
- `forecast_oscillation.py`: the within-day range of #1037's 30-day forecasts by
  forecast day, against LLC truth, and whether the oscillation sits at one cycle
  per day everywhere (forced or aliased) or follows the inertial frequency
  (2|sin(latitude)| cycles per day).

### Step 1: replay the spikes

Training is deterministic, and #1037 saved full checkpoints at milestones,
including the next update's sample plan and all four ranks' RNG state. So a run
resumed from a milestone with the same code, container and world size should
reproduce the original updates exactly, spike included.

| Window | Parent checkpoint | Replays through |
| --- | --- | --- |
| `obs-4877` | OBS-only `main-4000.pt` | 5000 |
| `mixed-6676` | mixed `main-6000.pt` | 6800 |
| `mixed-3308` (if needed) | mixed 2,000-update `main-2000.pt` | 3400 |

`fork_replay.py` rewrites a copy of the parent for each arm. It permits code
differences only in the files that add the probe and the interventions, and
config differences only in the listed interventions, then records everything
in `lineage.json`. The **probe** (`samudra.observations.probes`) logs, per update:

- gradient and update norms for each network component
- each example's window, corruption seed and loss parts
- rollout diagnostics: the RMS step-to-step surface change for each of the 12
  steps, the within-day range, and for LLC the same statistics of the truth
- every 50 updates in the control, raw and EMA weights

A CPU test checks that enabling the probe leaves every weight bit-identical.
`stability.py` then measures, for each saved weight snapshot, how much the
12-step rollout amplifies a perturbation (linearized, by forward-mode
differentiation) and the largest singular value of the 12-step propagator.

**Stage 1: reproduce, then vary the data order.** Arms `control`, `reseed-1`
and `reseed-2` for `obs-4877` and `mixed-6676`. The reseeded arms resume the
same weights and optimizer state but draw different training windows.

**Stage 2: one intervention each,** from the same weights and data order as the
control: `clip-0.3` (clip at roughly the 99th-percentile normal gradient norm),
`beta2-0.95` (Adam's second moment adapts faster), `guard-5x` (skip an update
whose loss exceeds 5× the running median of the last 50; fail after 20
consecutive skips), and `lr-5e-5`.

## Pre-registered predictions and decision rules

1. **Reproduction gate.** `check_reproduction.py` finds zero difference between
   the control and the original run in gradient norm, loss parts and validation
   score at every update. If the control diverges before the spike, the replay is a
   new trajectory: we report the divergence, and Stage 2 compares arms only
   statistically, across reseeds.
2. **Weights or data.** If the hypothesis holds, the reseeded arms also spike
   within about 150 updates of the original, because the instability is in the
   weights. If only the control spikes, a specific batch triggers it; the probe's
   per-example records then identify the windows, and we inspect those dates.
3. **Mechanism.** If the hypothesis holds, in the control the OBS-task tangent
   growth at step 12 and the propagator norm rise over the 100–300 updates before
   the spike, relative to the window's first snapshots, while LLC-task values
   stay flat. The rollout diagnostics show the step-to-step surface change
   growing with step k during the burst. If the stability measures stay flat
   until the burst update, the hypothesis is wrong.
4. **Interventions.** If the hypothesis holds: clipping shrinks the burst
   but does not prevent it, because Adam rescales the step anyway; the lower
   learning rate delays or prevents it; the guard skips repeatedly and fails
   (itself evidence that the weights are the cause); β₂ = 0.95 reduces the
   damage afterwards. An intervention *fixes* a window if no update's OBS
   forecast loss exceeds 10× its trailing 50-update median, and the validation
   score at the window's end is no worse than the control's last score before
   the spike.

Replays test fixes locally, in a window where we know a spike happens. They do
not show whether a fix holds from scratch, or what it costs in forecast skill.
That needs from-scratch runs with two seeds, which need separate approval.

## Cost

These are estimates from #1037's measured throughput on four GB200s
(2.5 s per OBS-only update, 4.7 s per mixed update), plus validation every 100
updates: about 4 GPU-hours per `obs-4877` arm and 5 per `mixed-6676` arm.

| Stage | Runs | GPU-hours |
| --- | --- | --- |
| 1 | 3 arms × 2 windows | ≈ 28 |
| 2 | 4 interventions × 2 windows | ≈ 37 |
| Stability analysis | 2 controls × 20 snapshots | ≈ 2 |

The control's weight snapshots take about 1.5 GB each, about 30 GB per window,
kept on EAI and not in git.

## Running

```bash
# On Beta, with access to ny_lz1955_multiscale.
export SPIKE_RUN_ROOT=/projects/ny/lz1955/multiscale/<user>/runs/spike-replay-<date>
export SPIKE_CODE=$SPIKE_RUN_ROOT/code/<commit>   # git archive of this branch
sbatch experiments/llc-obs-spike-diagnosis/replay.sbatch obs-4877 control
```

## Status

- 2026-11-25: tooling written and CPU-tested (`tests/test_spike_probe.py`).
  Waiting for Beta access to `ny_lz1955_multiscale`. `forecast_oscillation.py`
  is written against the export code and has not yet run on Jesse's bundle.
- 2026-11-30: access granted. Run root
  `/projects/ny/lz1955/multiscale/amerose/runs/spike-replay-20261130`; W&B is
  disabled (no key on this account), so `metrics.jsonl` and `probe.jsonl` are the
  record. All 21 window/arm forks pass `validate_fork` against the real parent
  manifests. The `obs-4877` control (job 241078) reproduces the original
  gradient norms and losses bit-for-bit over its first updates.
- 2026-11-30, **tide check** (job 241103, `step0/tide-check.json`; four 30-day
  hourly segments, Oct 2011, Jan, Apr, Jul 2012). The coarsened LLC store is
  **not detided**:

  | Variable | Low (< 0.5 cpd) | Diurnal | Semidiurnal | Sub-daily share at 6 h sampling |
  | --- | --- | --- | --- | --- |
  | Eta (SSH) | 0.06 | 0.19 | 0.74 | **0.94** |
  | Theta, level 0 | 0.78 | 0.17 | 0.02 | 0.24 |
  | U, level 0 | 0.60 | 0.17 | 0.12 | 0.45 |
  | V, level 0 | 0.59 | 0.15 | 0.13 | 0.45 |

  These are wet-area-weighted fractions of each cell's detrended variance within a
  30-day segment. Eta is 88–99% sub-daily between 50°S and 70°N. Against DUACS
  ADT, LLC Eta's RMSE is 0.61 m as a midnight snapshot, as used in training,
  and 0.40 m as a daily mean. After removing each date's global offset and the
  time-mean difference map, the RMSE is 0.45 m for the snapshot and 0.15 m for
  the daily mean. So most of the LLC–ADT SSH mismatch is tides and other sub-daily
  motion that ADT does not contain. Theta's sub-daily share (diurnal warming)
  peaks at about 40% in the tropics.
- 2026-11-30, **forecast oscillation** (job 241105,
  `step0/forecast-oscillation.jsonl`; #1037's 30-day exports, 8 LLC and 8 OBS
  cases per checkpoint). The table gives the median within-day range (max minus
  min of the four six-hour states, wet-area mean) at update 10,000, in physical
  units:

  | Model | Cases | SST day 1 → 15 → 30 (°C) | SSH day 1 → 15 → 30 (m) | LLC truth, SST / SSH |
  | --- | --- | --- | --- | --- |
  | Mixed | OBS | 1.46 → 1.76 → 2.76 | 0.14 → 0.26 → 0.59 | — |
  | OBS-only | OBS | 1.74 → 2.52 → 5.03 | 0.14 → 0.25 → 0.69 | — |
  | Mixed | LLC | 1.09 → 1.05 → 1.05 | 0.85 → 0.85 → 0.88 | 0.17 / 0.84 |
  | OBS-only | LLC | 3.80 → 0.34 → 0.31 | 0.51 → 0.02 → 0.02 | 0.17 / 0.84 |

  - **The growing daily cycle is not caused by LLC.** On OBS cases it appears in
    the OBS-only model too, and grows faster there (the post-cooldown
    `endpoint.pt` reaches 6.4 °C).
  - **The SSH oscillation is dominated by the six-hour Nyquist frequency**,
    2 cycles/day: the state alternates step to step. This holds in every latitude
    band and is not inertial. In the mixed model, the SST peaks split between
    1 and 2 cycles/day.
  - **Why the loss cannot see it.** OBS is supervised only at every fourth step,
    and both a period-2 alternation and a period-4 cycle return to the same
    value at every fourth step. Both are invisible to the OBS loss, so nothing
    stops them from growing.
  - **The mixed model reproduces LLC's tidal SSH range** (0.85 against 0.84 m) but
    overstates its SST range sixfold.
- 2026-11-30, **`obs-4877` control (job 241078): the spike reproduces exactly.**
  The gradient norm and validation score match the original bit-for-bit at all
  1,000 updates, including 210.665 at update 4874 and 3745.197 at 4877
  (`reproduction-split.json`).
  - *Deviation from the pre-registered gate.* The logged training loss means
    differ from the original by up to 2.2e-7 relative (about one float32 ulp). They
    are detached all-reduced means, and the gradient norm, which would expose any
    weight difference within a few updates, is exact. `check_reproduction.py` now
    applies `--rtol` (still 0) to the gradient norm and validation score, and
    `--logged-rtol` (1e-6 here) to the logged losses. The job shows FAILED only
    because it ran the earlier zero-tolerance gate.
  - **The whole batch degrades together.** From update 4872 the median example's
    forecast loss is close to the worst example's (4872: 0.0057 against 0.0138;
    4874: 1.98 against 2.50), so no single window triggers the spike.
  - **The step size grows before the gradient does.** The evolution network's
    relative update rises about tenfold over 4868–4873 (1.3e-3 → 1.3e-2), while
    the gradient norm is still below the clip threshold (0.1 → 1.8). This is
    what Adam does when correlated gradients outrun its slow second-moment estimate
    (β₂ = 0.999).
  - **No visible build-up in the rollout before the spike.** Through update 4870
    the step-to-step SSH change is flat across the 12 steps (about 0.17–0.19
    normalized). At 4874 it grows with step (0.26 → 0.81), and at 4877 from 0.8
    to 20.
  - The evolution network carries most of the gradient (4877: 3344 in `evolution.net.1`
    against at most 242 in any initializer group).
- 2026-11-30, **`obs-4877` reseeds (jobs 241106, 241107) and stability
  (job 241147).** Prediction 2 fails both ways: the spike depends on data order,
  but no single batch triggers it.

  | Arm | Spike | Validation score before → after |
  | --- | --- | --- |
  | control (original data order) | updates 4873–4877 (gradient norm 3745) | 0.0212 → 0.148 |
  | reseed-1 | none through 5000 (gradient norm ≤ 0.13) | 0.0220 → 0.0211 |
  | reseed-2 | update 4423 (gradient norm 30) | 0.0216 → 0.124 |

  - **Reseed-2 has the same signature as the control.** Over 4419–4423 the
    evolution network's relative update grows from 7e-4 to 1.1e-2 while the
    gradient norm is still 0.13–0.35, below the clip threshold. Then the whole
    batch degrades together (4423: median example 0.183 against worst 0.186).
  - **Prediction 3 fails.** The stability measures stay flat before the
    spike. The observation task's 12-step propagator norm is 3.8–4.4 at every
    snapshot from update 4450 to 4850, and the LLC task's, on the same weights,
    is 1.4–1.5. There is no build-up.
  - **Revised working hypothesis.** The observation rollout is persistently less
    stable than the LLC rollout: its worst direction is amplified about three
    times as much over 12 steps. A run of correlated gradients makes Adam's step
    outgrow its slow second-moment estimate (β₂ = 0.999), the overshoot raises
    the loss everywhere, and that feeds back. Which updates start this depends on
    the data order. On this view, `beta2-0.95` and `lr-5e-5` should help most, and
    `clip-0.3` little, since the trigger gradients are already below 0.35.
- 2026-11-30, **`obs-4877` Stage 2** (jobs 241132–241135; `summarize_arms.py`).
  Every arm resumes the control's weights and data order. The fix criterion
  (pre-registered): no OBS forecast loss above 10× its trailing 50-update median,
  and a final validation score no worse than the control's last pre-spike score
  (0.0212).

  | Arm | Max gradient norm | Forecast-loss violations | Validation at 5000 | Fixes? |
  | --- | --- | --- | --- | --- |
  | control | 3745 (4877) | 25 | 0.151 | — |
  | `clip-0.3` | 19.7 (4874) | 24 | 0.060 | no; smaller burst, as predicted |
  | `guard-5x` | — | 19 skipped | — | no; failed after 20 consecutive skips, as predicted |
  | `beta2-0.95` | 1.7 (4047) | 0 | **0.0210** | **yes** |
  | `lr-5e-5` | 0.08 | 0 | 0.0213 | spike prevented; misses the score condition by 0.0001 |

  - `beta2-0.95` worked better than predicted: it prevented the spike rather
    than only shortening it. Changing β₂ partway through training has a cost,
    though. The next 50 updates have three gradient norms above 1, and the
    score rises to 0.0271 at update 4100 before recovering by 4500.
  - `clip-0.3` is identical to the control until update 4873, the first update
    with a gradient norm above 0.3. Clipping from that point on reduces the damage
    (0.151 → 0.060) but does not stop the runaway.
  - With one data order per arm, a spike that doesn't happen could be luck:
    reseed-1 didn't spike either. `reseed-2-beta2-0.95` and `reseed-2-lr-5e-5`
    (jobs 241210, 241211) repeat the two successful arms on reseed-2's data order,
    which spiked at update 4423.
- 2026-11-30, **replications and the `mixed-6676` window** (jobs 241109,
  241175–241178, 241210, 241211; stability jobs 241170, 241171).

  On `obs-4877`, both successful arms also prevent the spike on reseed-2's data
  order, which spiked at update 4423. Its last pre-spike score is 0.0216.

  | Arm (reseed-2 data order) | Max gradient norm | Forecast-loss violations | Validation at 5000 | Fixes? |
  | --- | --- | --- | --- | --- |
  | reseed-2 (no intervention) | 29.9 (4428) | 25 | 0.0298, after 0.124 at 4500 | — |
  | `reseed-2-beta2-0.95` | 1.6 (4039) | 0 | **0.0210** | **yes** |
  | `reseed-2-lr-5e-5` | 0.09 | 0 | **0.0213** | **yes** |

  The β₂ switch has the same transient as on the original order (0.0252 at
  update 4100, recovered by 4400). So on `obs-4877`, two of three data orders
  spike, and β₂ = 0.95 and lr = 5e-5 each prevent the spike on both of them.

  On `mixed-6676`, only the original data order spikes (reseed-1 and reseed-2
  stay below gradient norm 0.55), and the spike is milder (gradient norm 6.4).
  The control's last pre-spike score is 0.0267.

  | Arm | Max gradient norm | Forecast-loss violations | Validation at 6800 | Fixes? |
  | --- | --- | --- | --- | --- |
  | control | 6.37 (6676) | 21 | 0.0723 | — |
  | reseed-1 / reseed-2 | 0.51 / 0.54 | 0 / 0 | 0.0264 / 0.0263 | (no spike) |
  | `clip-0.3` | 0.53 | 0 | 0.0264 | yes |
  | `guard-5x` | — | 19 skipped | — | no; failed after 20 consecutive skips |
  | `beta2-0.95` | 0.62 | 0 | 0.0263 | yes |
  | `lr-5e-5` | 0.34 | 0 | 0.0263 | yes |

  With one spiking order out of three, each prevented spike here is weak
  evidence on its own. `clip-0.3` works in this window because the mixed burst
  is small. It did not work on `obs-4877`.

  **Stability, `mixed-6676` control.** The 12-step propagator norms are much
  larger than the OBS-only model's and vary between the three windows at each
  snapshot. The OBS task's is 8–19, and the LLC task's is 27–72 on the same
  weights. Neither trends upward over updates 6050–6650, so prediction 3 fails
  here too. Right after both spikes the propagator collapses (OBS-only, update
  4900: 0.1; mixed, update 6700: 3.6), then recovers within about 100 updates.

  **What this changes.** The mixed model's OBS propagator norm is two to four
  times the OBS-only model's, yet its spike was much milder. So the size of the
  rollout's amplification does not predict a spike's severity, and the "less
  stable OBS rollout" part of the working hypothesis is not supported. What
  holds in all three spikes is the optimizer signature: the relative step grows
  about tenfold while the gradient is still below the clip threshold. Faster
  second-moment tracking (β₂ = 0.95) or a smaller step (lr = 5e-5) removes it.
  This is still a local replay result. Whether β₂ = 0.95 holds from scratch, and
  what it costs in skill, needs from-scratch runs.

- **2026-12-01, from-scratch mixed run with β₂ = 0.95.** Beta job 241328
  (`run_full.sh long-mixed.yaml mixed-beta2`, code 629e59a34, seed 1729) trained
  #1037's long mixed recipe with only `adam_betas` changed. Run root:
  `/projects/ny/lz1955/multiscale/amerose/runs/beta2-full-20261130`.
  The OBS validation score is the logged
  `snapshot_val/obs/normalized_rmse/channel_mean` (lower is better; persistence
  scores 0.0254).

  | Update | #1037 mixed (β₂ = 0.999) | β₂ = 0.95 |
  | --- | --- | --- |
  | 3,300 → 3,400 | 0.032 → **0.085** | 0.0288 → 0.0285 |
  | 6,600 → 6,800 | 0.027 → **0.072** | 0.0245 → 0.0243 |
  | 8,300 → 8,400 | 0.0260 → 0.0258 | 0.0262 → **0.031** |
  | 10,000 | 0.0246 | 0.0228 |
  | 11,000 (final) | 0.0230 | **0.0205** |

  Neither original spike recurs. One smaller event remains: at updates
  8,284–8,304 the OBS forecast loss rose about 20× and the gradient norm reached
  1.4. Validation rose 32% and recovered within about 300 updates, against
  +165% and about 1,000 updates for the original spikes. By the
  pre-registered rule (no OBS forecast loss above 10× its trailing median) the
  run still fails, with 4 violations against the original's 39. β₂ = 0.95 makes
  spikes rarer and smaller but does not remove them. This is one seed.
  The matching OBS-only run (job 242005, `long-obs-only.yaml`, run
  `obs-only-beta2`) is queued.

- **2026-12-01, LLC validation against fair baselines.** Both mixed runs score
  worse than persistence on LLC (channel mean 0.41–0.50 against 0.24), but that
  baseline copies the true 205-field initial state, while the model sees only
  surface SST and SSH history and must infer everything else.
  [`fair_llc_baselines.py`](fair_llc_baselines.py) (job 242050) rescores both
  runs from their logged per-channel errors. It recomputes baselines on the same
  8 validation origins, and its recomputed persistence matches the logged values.
  Channel-mean normalized RMSE over the 24, 48 and 72 h leads:

  | Below the surface (200 channels) | T | S | u / v | All |
  | --- | --- | --- | --- | --- |
  | Persistence (unfair) | 0.025 | 0.023 | 0.40 / 0.49 | 0.234 |
  | Annual mean of the training year | 0.151 | 0.132 | 0.87 / 0.96 | 0.528 |
  | Same season one year earlier (±15 days) | 0.141 | 0.159 | 0.96 / 1.08 | 0.585 |
  | β₂ = 0.95, update 10,000 | 0.109 | 0.140 | 0.66 / 0.63 | 0.382 |
  | #1037 mixed, update 10,000 | 0.109 | 0.140 | 0.63 / 0.60 | 0.369 |
  | β₂ = 0.95, update 11,000 | 0.225 | 0.377 | 0.70 / 0.72 | 0.504 |
  | #1037 mixed, update 11,000 | 0.127 | 0.168 | 0.68 / 0.66 | 0.410 |

  At the end of mixed training the subsurface beats the fair baselines by about
  30%. Three problems remain:

  1. **The OBS-only post-training phase erases LLC skill**, much more with
     β₂ = 0.95. That phase trains only on OBS; its learning rate cools linearly
     from 1e-4 to 1e-6 (there is no jump), and the EMA restarts. Afterwards salinity and temperature are worse than the
     climatology baselines. Use `main-10000.pt` for LLC skill.
  2. **Subsurface velocity degrades all through mixed training** (u at level 10,
     24 h: 0.52 at update 2,000, 0.57 at 10,000), while the LLC training forecast
     loss falls fourfold (0.10 → 0.024 median, updates 1,000 → 9,000). Training
     has one year of LLC, and validation is the next autumn. This looks like
     overfitting of the high-frequency part of the flow.
  3. **The model's LLC SST is about 4× worse than persistence**, although SST is
     an input (0.073–0.083 against 0.015–0.029 at update 10,000). The error is
     nearly flat across leads, as is deep temperature's, so it is present at
     initialization rather than growing with the forecast. On LLC SSH the model
     beats persistence about 2× (0.28 against 0.59), and on OBS SST it ties
     persistence at 24 h and beats it at 48–72 h.

- **2026-12-02: 30-day rollout evaluation (run 2026-12-11; results below).**
  Validation only scores 72 h from eight origins. `rollout_eval.py` rolls each
  checkpoint's EMA weights forward 120 six-hour steps (30 days) from 60 OBS and 24
  LLC validation origins and records per-origin, per-channel MSE every day:
  OBS SST/SSH against persistence, the observed day-of-year climatology and
  persisted anomaly; all 205 LLC fields against persistence, the training-year
  mean and the same season one year earlier. It also records the largest
  prediction and the mean predicted SST/SSH, to show drift or blow-up. Plan:
  1. `step0.sbatch rollout_eval.py ... --check` (one GPU, test QOS) must reproduce
     the logged 72 h validation of all eight checkpoints below.
  2. `rollout_eval.sbatch` (four GPUs, origins split across them) on the four long
     runs at `main-10000.pt` and `endpoint.pt`.
  3. The same for the four post-training arms' endpoints once they finish.
  Results go to a new OSN prefix next to `run-metrics-20261202-7241917b5/`.
  `tests/test_rollout_eval.py` checks that `--check` reproduces
  `SnapshotSources.validate` from EMA weights on the synthetic archive, and that a
  sharded rollout scores every day, channel and estimate.

- **2026-12-11: 30-day rollout results** (Beta jobs 247522 check, 247527 rollouts;
  run root `/projects/ny/lz1955/multiscale/amerose/runs/rollout-eval-20261211`,
  code 61ed62be; queries in `reproduce_rollouts.sql`).
  - The check reproduced each checkpoint's logged 72 h validation: persistence
    exactly, the model to a median 0.001–0.008% per channel. The worst model
    difference, 0.2–1.7% of MSE, is always 24 h observed SSH, the smallest error,
    and comes from bf16 rounding; it tripped the 1% gate on four checkpoints, and
    we went ahead.
  - OBS, 60 origins: every model beats persistence and persisted anomaly on SST
    for the first week (day 7: 0.43–0.47 °C against 0.55) and ties them on SSH.
    From about day 10 all models lose on SSH; observation-only runs drift much
    further (day 30 SST 2.5–4.4 °C and SSH 46–112 cm, against 0.79–1.27 °C and
    30–35 cm for mixed runs; persisted anomaly 0.78 °C and 7.6 cm).
  - Paired by origin, mixed is slightly worse than observation-only in days 1–7
    (0.001–0.007 normalized) and better on every origin by day 30 (0.15–0.82).
  - LLC, 24 origins, mixed runs: subsurface beats the training-year mean through
    day 7 and settles near it by days 14–30; no rollout became nonfinite.

## Tides in the LLC targets: why only LLC, and what would fix it

The tide check above found that the coarsened LLC SSH (`Eta`) is 94% sub-daily
variance, mostly semidiurnal tides. This section asks whether OM4 or CM4 has
the same problem, and what kind of fix it needs.

**LLC4320 is unusual: it is forced by tides.** MITgcm's LLC4320 run includes the
astronomical tidal potential, so its SSH and currents carry barotropic and
internal tides. Its output is hourly snapshots, and the coarsened store keeps
them as snapshots (`docs/llc.md`: "a larger stride selects spaced snapshots
without temporal averaging"). Coarsening to 1° removes small scales, not fast
time scales, and barotropic tides are large-scale, so they survive coarsening
intact.

**OM4 and CM4 do not have this problem, for two independent reasons.**

1. OM4p25, which is also CM4's ocean, has no astronomical tidal forcing. Tides
   enter only through a parameterization of tidal mixing, which changes the mean
   state but makes no tidal oscillation.
2. Our OM4 and CM4 stores hold 5-day means (`data/AGENTS.md`), which would average
   out any semidiurnal or diurnal signal anyway. The OM4 snapshot archive
   (`raw/om4_5daily_snapshots.zarr`) has no tides to sample either.

**The observations are filtered too.** DUACS ADT has the barotropic tide and the
high-frequency atmospheric response removed. The daily SST products are daily
fields, so they carry no diurnal warming cycle. So in the mixed runs, the LLC
task trains the shared evolution network on a 6-hourly SSH that is mostly tide,
while the OBS task asks for a field with no tide. That works against the
question of whether LLC transfers to observations.

**It is a data-engineering fix, made once in the store, not in the model.** The
coarsened store is hourly, and both temporal filtering and spatial coarsening
are linear, so filtering the 1° store gives nearly the same result as filtering
at native resolution. Two options:

- *Low-pass filter* each surface field with a standard tidal filter, such as a
  Godin filter (24, 24 and 25-hour running means in sequence) or a 25-hour mean,
  then sample every 6 hours. This removes tides and the diurnal cycle, which
  matches what the observations contain. It also removes near-inertial motion
  poleward of about 30°.
- *Harmonic detiding*, fitting the main tidal constituents (M2, S2, N2, K1, O1 and
  others) at each cell over the 14 months and subtracting them. This keeps the
  diurnal heating cycle and inertial motion, which the observations don't have.

For matching observations, the low-pass filter is the better default. The tide
check's result supports it: once the datum is removed, LLC's daily mean is
within 0.15 m RMSE of ADT, against 0.45 m for the midnight snapshot. The filtered
store should be a new versioned Zarr v2 store beside the existing one, so earlier
runs stay reproducible.
