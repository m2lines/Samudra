<!--
SPDX-FileCopyrightText: 2026 Samudra Authors

SPDX-License-Identifier: CC-BY-4.0
-->

# RFC: a short-range scorecard for the hackathon, and the metrics system behind it

| | |
| --- | --- |
| Status | Draft for review by the metrics lead |
| Authors | Alex Merose, with Claude (Opus 5.5) |
| Date | 2026-12-18 |
| Needed by | 2027-01-08 (API freeze); used at the 2027-01-16 hackathon |

## Summary

On January 16, undergraduate teams will try to improve a Samudra 2 model at forecasting the ocean
about two months ahead. They need a scorecard that tells them, in a few minutes on a free Colab
GPU, whether a change helped and where. The scorecard follows the
[WeatherBench scorecards](https://sites.research.google/gr/weatherbench/scorecards-2020/): rows
are variables, regions, and depth bands; columns are lead times; cells compare a model with a
reference.

This RFC proposes the following, building on the scorecard design already agreed in #986 and the
phase-1 code in #991 and #997:

1. **Hindcasts from many start dates.** This is #986's "phase 2". Short-range skill then has
   hundreds of samples instead of one.
2. **Anomaly correlation (ACC), basins, depth bands, and a Niño 3.4 index score.** None of these
   exist in the code today.
3. **One headline number** for a leaderboard, plus the full scorecard table.
4. **A pure-function design in `samudra.metrics`** that takes forecasts as xarray and never
   touches the aggregators.

Decisions for the reviewer are collected at the [end](#decisions-for-review).

## Context

### The hackathon task

- **Teams start from a Samudra 2 model.** They may change anything: the architecture, the loss,
  the training data window, the rollout length.
- **The target is skill at leads up to about 60 days (12 five-day steps).** Teams are scored on
  global fields and also on ocean basins at depth bands, and on an El Niño index.
- **Teams work mostly in Colab notebooks on a T4 GPU,** so scoring has to be fast and has to
  stream only the data it needs.

### The library refactor

The library refactor (#1088) runs in parallel. Two things in it matter here:

- **`emulator.forecast(...)` returns an `xr.Dataset` in physical units.** That is the only
  interface this design needs from the refactor. Anything that produces the same Dataset can feed
  the scorecard, including today's `samudra eval` output.
- **Aggregators are not touched.** `samudra.aggregator` keeps serving training-time validation and
  `samudra eval` until the new metrics replace them. The scorecard doesn't depend on it.

## What exists today

| Piece | Where | State |
| --- | --- | --- |
| Pure xarray metric kernels (area-weighted mean and RMSE, pentad index, spectra) | `samudra.metrics.kernels` on `main` | Merged; the pattern to build on |
| Scorecard design: window 2015–2022, pentad climatology over 1975–2013, layers 0–700 / 700–2000 / >2000 m, six named regions, two hindcast tiers | #986 decisions comment | Agreed. The regions and hindcasts aren't implemented |
| Phase-1 scorecard: skill vs persistence and climatology, layers, lead bins, physical-bounds gate, Markdown/Parquet output | #991 (draft, CI green, 32 commits behind `main`) | Scores **one long rollout from a single start date** |
| Damped persistence reference, clim + φᵏ(x₀ − clim) | #997 (draft, stacked on #991) | Done. Paper Samudra 2 loses to it below 700 m |
| Basin masks (Atlantic, Pacific, Indian, Southern, Arctic) | OSN `Samudra/basins/` at 1°, ½°, ¼° | Used only by `samudra.viz`. **No 2° masks** |
| Niño 3.4 | `viz/core.py` `step_enso_plots` | In-sample climatology; scores fixed by #1083 (open) |
| ACC | — | Doesn't exist, though the docs claim it does |
| Published training climatology and lag-1 coefficients | #994 | Not published; each user builds them (about an hour at 1°) |

## What the hackathon needs that doesn't exist

| Need | Why |
| --- | --- |
| **Many start dates** | One start date gives one sample of lead-1 skill. Teams need a stable number to compare changes. |
| **ACC** | RMSE rewards smooth, damped forecasts, the "regression to climatology" failure #1009 describes. ACC measures whether the anomaly pattern is right, regardless of amplitude. |
| **Basin by depth band** | Teams should see where a change helps: the Pacific thermocline or the Southern Ocean surface. |
| **A Niño 3.4 score at about 60 days** | ENSO is the most important climate signal at this range. |
| **Speed on a T4** | A team should be able to score a change in minutes, many times a day. |

## Proposal

### Hindcast protocol

A *hindcast* is a forecast started from a past state, so it can be checked against what happened.
The proposal:

| | Proposal |
| --- | --- |
| **Leads** | 1, 2, 4, 8, and 12 steps (5, 10, 20, 40, and 60 days). A model that predicts two steps per call is scored at the same leads. |
| **Dev start dates** | Every 4th step of the validation split, 2013-10 to 2014-10 (about 18 starts), plus starts in 2015–2018 spread across seasons. Teams score on these freely. |
| **Test start dates** | Every 4th step of 2019–2022 (about 70 starts). Organizers score submitted checkpoints on these for the leaderboard. |
| **Initial state** | The true state at the start, with the model's required history (two states for Samudra 2), as in training. |
| **Forcing** | True forcing over the forecast window, as in `samudra eval`. |

**Why split dev and test.** The data is public, so the test set can't be hidden. The split asks
teams to tune on dev starts and keeps the leaderboard honest when organizers score the final
checkpoints.

**Batching.** Start dates are independent, so one batch of the model call holds several start
dates. Training already rolls out batches of independent windows this way
(`BaseModel.forward`); `samudra eval` doesn't, because it runs one start at a time. The
refactor's `Emulator.rollout` takes a batch of initial states.

### Output layout

Forecasts follow the WeatherBench convention, which `samudra.metrics` functions accept directly:

```text
forecast:  (init_time, lead_time, lev, lat, lon)   # or (init_time, lead_time, lev, y, x) on curvilinear grids
truth:     (time, lev, lat, lon)                   # aligned on valid_time = init_time + lead_time
```

### Metrics

All metrics are weighted by `areacello`, the true cell area, and restricted to wet cells. Each is
computed per start date and then averaged over start dates, so a lead's score has one value per
start.

| Metric | Definition | Notes |
| --- | --- | --- |
| **RMSE** | √(Σ w (f − o)² / Σ w) over the cells of a region and band | As in #991, but per start and lead |
| **ACC** | Σ w f′ o′ / √(Σ w f′² · Σ w o′²), with f′ = f − c and o′ = o − c | c is the training-period pentad climatology (#986), not the evaluated period's own. Uncentered, as in WeatherBench. |
| **Bias** | Σ w (f − o) / Σ w | Mean error, signed |
| **Skill** | 1 − MSE_model / MSE_reference | References: persistence, damped persistence, climatology (#991, #997), and the starting model |

<details>
<summary>Worked example: ACC with three cells</summary>

Take three equal-area cells. The climatology is c = (10, 12, 14) °C, the observation is
o = (11, 12, 13), and the forecast is f = (10.5, 12.5, 13.5).

- Anomalies: o′ = (1, 0, −1), f′ = (0.5, 0.5, −0.5).
- Σ f′o′ = 0.5 + 0 + 0.5 = 1.0.
- Σ f′² = 0.75 and Σ o′² = 2.

So ACC = 1.0 / √(0.75 · 2) = 0.82.

The forecast got the warm-west, cool-east pattern right, but it added a spurious warm anomaly in
the middle. Its RMSE is 0.5 °C. A forecast of pure climatology has RMSE 0.82 °C but ACC
undefined (zero anomaly), which is why scorecards report both.

</details>

### Where the scores are reported

**Variables.**
- Sea surface temperature (`thetao` at level 0).
- Sea surface salinity.
- Sea surface height (`zos`).
- Temperature and salinity averaged over each depth band.
- Surface currents (`uo`, `vo` at level 0).

**Regions.**
- Global.
- The five basins from the published masks.
- The six regions #986 agreed on: Gulf Stream, Kuroshio, Agulhas, Malvinas, Niño 3.4, and the
  tropical Pacific.

**Depth bands.**
- #986's 0–700, 700–2000, and >2000 m.
- A 0–300 m band, proposed here, because 60-day skill lives mostly in the upper ocean.

Band means are thickness-weighted, as in #991.

**A Niño 3.4 index score.**
- **The index:** the area-mean SST anomaly over 5°S–5°N, 170°W–120°W. The anomaly is taken
  against the training climatology, not the in-sample climatology `samudra.viz` uses today.
- **The scores:** the index's RMSE, and its correlation across start dates, at each lead.
- **Smoothing:** the standard index uses a three-month running mean, which is longer than a
  60-day forecast. The proposal scores the five-day index, and also its mean over the final 30
  days of the forecast.
- **Curvilinear grids:** select the box with a mask on 2-D latitude and longitude, not by
  slicing 1-D axes, so the same code works on curvilinear grids.

### The scorecard and the headline number

**The scorecard** is a table with one row per (variable, region, band) and one column per lead.
Each cell shows the percent change in RMSE (and, in a second table, the change in ACC) against the
starting Samudra 2 model, colored blue for better and red for worse, as in WeatherBench.

**The headline number** is the geometric mean of the RMSE ratios against the starting model
across all cells, reported as a percent change.
- **Why a geometric mean of ratios:** it doesn't depend on units. It also gives a 10% gain in
  Arctic salinity the same weight as a 10% gain in tropical SST. And it can't be won by
  improving one variable with large errors.
- **A gate on top:** the #991 physical-bounds gate applies too. A model that produces
  non-finite values or temperatures below freezing doesn't place, however good its RMSE.

### Code layout

The scorecard is pure functions over xarray, extending #991's `samudra.metrics.skill` and
`samudra.metrics.scorecard`:

```python
import samudra as sam

forecasts = sam.scorecard.hindcast(emulator, data, starts=sam.scorecard.DEV_STARTS,
                                   leads=[1, 2, 4, 8, 12])         # xr.Dataset (init_time, lead_time, ...)
table = sam.scorecard.score(forecasts, truth=data.truth, climatology=clim,
                            regions=sam.regions.load(grid), bands=sam.scorecard.BANDS)  # tidy DataFrame
sam.scorecard.render(table, reference="samudra2-start")             # the colored scorecard
```

Each step has one job:

- **`hindcast`** is the only function that runs a model.
- **`score`** only computes, so any forecast in this layout can be scored, including other
  groups' models and saved Zarr stores.
- **`render`** only draws.

Following the `samudra.metrics` rule "reduce before you regrid", every reduction happens on the
model's native grid.

### Data the scorecard needs

**1. A published training climatology and lag-1 coefficients** for each track, so teams don't
spend an hour building them. This is #994. The hackathon needs it at the resolution teams train.

**2. Region masks** at the hackathon resolution.
- The basin masks exist at 1°, ½°, and ¼° but not at 2°. The Colab quickstart trains at 2°.
- The six #986 regions need masks made, preferably as one regions store per resolution.

**3. A small scoring bundle.**
- One 1° time step is about 21 MB uncompressed, and the full test window is about 12.5 GB.
- Scoring needs truth only for the start dates' history and their 12-step windows, and only the
  scored variables. A pre-subset store per split (dev, test) at the hackathon resolution would
  be much smaller.
- **Nobody has measured how fast Colab reads from OSN.** That should be measured first, because
  it decides whether the bundle is necessary or just nice to have.

### Cost

The 1° Samudra 2 preset takes about 1.4 TFLOP per model call. Each call predicts two steps, so a
12-step hindcast is 6 calls.

- **Dev set, about 50 starts:** roughly 300 calls, or 1–2 minutes on a T4 by throughput estimate
  (no T4 timing exists yet).
- **At 2°:** about a quarter of that.
- **The real cost is reading data,** which is why the scoring bundle matters.

## Relationship to the rest of the metrics system

**Aggregators.**
- The scorecard doesn't use `samudra.aggregator`, and nothing here changes it.
- #1009 proposes scoring rollout validation with short hindcasts from N start dates. Later, the
  same `hindcast` and `score` functions could replace the aggregator-based rollout validation.
  That would be the first step in retiring aggregators.

**Shared kernels.**
- ACC, the Niño 3.4 index, and region masks belong in `samudra.metrics.kernels` and a small
  `samudra.regions`, so `samudra.viz` can use them too. #1083 already moves the Niño 3.4 scores
  into kernels.

**Probabilistic scores** are out of scope for the hackathon. CRPS and the spread–skill ratio
come with ensembles after the refactor's ensemble work. The `init_time` and `lead_time` layout
leaves room for a `member` dimension.

## Timeline

| By | What |
| --- | --- |
| Dec 23 | Decisions below settled. #991 and #997 rebased onto `main` |
| Dec 30 | ACC, regions, bands, and the Niño index as kernels, with tests. Hindcast runner over today's model API |
| Jan 6 | Climatology, masks, and scoring bundle published at the hackathon resolution. Colab read speed measured |
| Jan 8 | Starting-model scorecard published (dev and test). API frozen together with the refactor |
| Jan 12 | A Colab notebook that scores a checkpoint, and a docs page on reading the scorecard |
| Jan 16 | Hackathon. Organizers score submissions on the test starts |

The hindcast runner first uses today's model API. It moves to `Emulator.rollout` when that lands
(refactor PR 6), so this track never waits on the refactor.

## Decisions for review

1. **Resolution.** Do teams train and score at 2°, as in the Colab quickstart, or 1°? This decides
   which masks and climatology must be published, and the cost of scoring.
2. **Start dates.** Is the dev/test split above right? Should test starts include all seasons
   equally, or oversample the ENSO-active years?
3. **Leads.** Score at 1, 2, 4, 8, and 12 steps, or every step to 12?
4. **Bands.** Add 0–300 m to #986's layers?
5. **ACC.** Use the uncentered definition (WeatherBench), or centered on each map's mean anomaly?
6. **Headline number.** A geometric mean of RMSE ratios over all cells, or a curated subset (SST,
   SSH, upper-ocean heat content, Niño 3.4) that is easier to explain to students?
7. **Reference model.** Is the starting model the paper Samudra 2, or the stronger Δ-norm
   fine-tunes published in December?
8. **#991 and #997.** Land them as they are, then add hindcasts on top? Or fold everything into
   one scorecard PR?
