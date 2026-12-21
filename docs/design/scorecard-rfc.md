<!--
SPDX-FileCopyrightText: 2026 Samudra Authors

SPDX-License-Identifier: CC-BY-4.0
-->

# RFC: a short-range scorecard for the hackathon, and the metrics system behind it

| | |
| --- | --- |
| Status | Draft, revised after the December 18 lab discussion |
| Authors | Alex Merose, with Claude (Opus 5.5) |
| Date | 2026-12-18; revised 2026-12-20 |
| Needed by | 2027-01-08 (API freeze); used at the 2027-01-16 hackathon |

## Summary

On January 16, undergraduate teams will try to improve a Samudra 2 model at forecasting the ocean
two to three months ahead. They need a scorecard that tells them, in a few minutes on a free Colab
GPU, whether a change helped and where.

The scorecard follows the
[WeatherBench scorecards](https://sites.research.google/gr/weatherbench/scorecards-2020/): a
colored grid in which each cell compares a model with a reference at one lead time, blue where the
model is better and red where it is worse. Next to it sit two simpler views: error against lead
time, and a few error maps.

This RFC proposes the following, building on the scorecard design agreed in #986 and the phase-1
code in #991 and #997:

1. **Hindcasts from many start dates,** scored at leads up to 90 days.
2. **A short list of metrics:** RMSE, anomaly correlation (ACC), bias, and skill against
   references. They are reported by ocean basin and depth band, never only as a global mean.
3. **A few climate indices,** led by Niño 3.4, and heat-content drift by basin and depth band.
4. **Three views:** the colored scorecard, error-against-lead curves, and maps.
5. **One headline number** for a leaderboard, over a curated set of rows.
6. **Pure functions in `samudra.metrics`,** with a documented way to add a metric, so hackathon
   teams can contribute metrics as well as models.

Decisions for the reviewer are collected at the [end](#decisions-for-review).

<details>
<summary>What changed in this revision</summary>

- The December 18 lab discussion asked for simple metrics, curves of ACC and RMSE against lead
  time, a few maps, a few indices beyond Niño 3.4 (including sea level), and heat content by
  basin and depth band rather than globally. Each is now in the proposal, and the
  [table of metrics](#metrics-at-a-glance) maps them to the discussion.
- The longest lead is now 18 steps (90 days), for the two-to-three-month range the discussion
  named.
- The scorecard now has a rendering plan: a notebook figure, a self-contained HTML page, and a
  command.
- A new [section on adding a metric](#adding-a-metric).
- Resolution is settled at 2°, which the discussion and the Colab notebook both assume. No 2°
  Samudra 2 model exists yet. The organizers will train several before the hackathon and host
  their checkpoints.
- Colab's read speed from OSN has been measured. It is slow, so the scoring data moves with the
  hackathon data to a host near Colab.
- Out of scope, after the discussion: alternative forcings for the hindcasts, and physical-balance
  diagnostics such as thermal wind.

</details>

## Context

### The hackathon task

- **Teams start from a Samudra 2 model at 2°.** They may change anything: the architecture, the
  loss, the training data window, the rollout length.
- **The target is skill at leads up to about 90 days (18 five-day steps).** Teams are scored by
  basin and depth band, and on a few climate indices.
- **Teams work mostly in Colab notebooks on a T4 GPU,** so scoring has to be fast and its data
  small.
- **Some teams may contribute evaluation code rather than a model.** The lab named metrics it
  wants and lacks the time to build. These make good hackathon tasks if adding a metric is easy.

### The library refactor

The library refactor (#1088) runs in parallel. Three things in it matter here:

- **`emulator.forecast(data, steps, start=...)`** returns one forecast as an `xr.Dataset` in
  physical units, with land as NaN, lined up with the truth. The hindcast runner needs a batched
  form of it: many start dates in one call, from a chosen split.
- **The truth as xarray.** Scoring needs the true fields in the same layout. The data object has
  no public method for that yet; a `data.truth()` method is the likely fix.
- **Aggregators are not touched.** `samudra.aggregator` keeps serving training-time validation and
  `samudra eval` until the new metrics replace them. The scorecard doesn't depend on it.

## What exists today

| Piece | Where | State |
| --- | --- | --- |
| Pure xarray metric kernels: area-weighted mean and RMSE, centered pattern correlation, depth-layer overlap weights, calendar-year block bootstrap, spectra | `samudra.metrics` on `main` | Merged. Its tidy long-format DataFrame (one row per metric, model, layer and period) is the contract to follow |
| Scorecard design: window 2015–2022, pentad climatology over 1975–2013, layers 0–700 / 700–2000 / >2000 m, six named regions, two hindcast tiers | #986 decisions comment | Agreed. The regions and hindcasts aren't implemented |
| Phase-1 scorecard: skill against persistence and climatology, layers, lead bins, physical-bounds gate, Markdown/Parquet output | #991 (draft, behind `main`) | Scores **one long rollout from a single start date** |
| Damped persistence reference, clim + φᵏ(x₀ − clim) | #997 (draft, stacked on #991) | Done |
| Basin masks (Atlantic, Pacific, Indian, Southern, Arctic) | OSN `Samudra/basins/`, at native resolution, 1°, ½° and ¼° | Used only by `samudra.viz`. **No 2° masks** |
| Niño 3.4 | `samudra.viz` | In-sample climatology. #1083 (open) fixes its scores |
| Map figures: bias maps by depth band, snapshot maps, zonal means by basin, Niño 3.4, Gulf Stream | Yuan's paper-figure code (`viz_jupyter/functions.py` in [YuanYuan98/Ocean_Emulator](https://github.com/YuanYuan98/Ocean_Emulator)); part of it is ported to `samudra.viz` | Computing and drawing are mixed in each function, so it can't be reused as is. Its map conventions are the ones to keep ([Maps](#maps)) |
| ACC | — | Doesn't exist. `area_weighted_pattern_corr` correlates full fields, not anomalies |
| Published training climatology and lag-1 coefficients | #994 | Not published |
| A 2° Samudra 2 model | — | Doesn't exist yet. The paper models are 1° and finer. The organizers will train several at 2° before the hackathon and host their checkpoints |
| A Colab notebook that trains at 2° and scores one forecast against persistence | `experiment/hackathon-notebook-preview` | Preview. Its single-start RMSE plot is what the scorecard replaces |

## Proposal

### Metrics at a glance

This table is the list of metrics for review. Each row says what it answers and where it came from.

| Metric | Answers | Reported for | In the headline | Source |
| --- | --- | --- | --- | --- |
| **RMSE** | How far off is the forecast? | Every variable, region, band and lead | Yes, as a ratio to the starting model | #986; lab discussion |
| **ACC** | Is the anomaly pattern right, whatever its size? | Every variable, region, band and lead | No: shown beside RMSE | Lab discussion ("ACC vs RMSE vs prediction lead time") |
| **Bias** | Is the forecast too warm, too salty, too high? | Every variable, region, band and lead; maps | No | #986 |
| **Skill** against persistence, damped persistence and climatology | Does the model beat the simplest forecasts? | Every row | No: the references appear as rows of their own | #991, #997 |
| **Climate indices:** Niño 3.4, plus the [recommended set](#climate-indices) | Does the forecast get the large-scale signals right? | Each index and lead | Yes | Lab discussion ("want a few indices", sea level) |
| **Heat-content drift** by basin and depth band | Is heat appearing or vanishing where it shouldn't? | Each basin, band and lead | Yes (upper bands) | Lab discussion (global totals hide compensating errors) |
| **Physical-bounds gate** | Is the forecast physically possible at all? | Each model | A gate: a model that fails doesn't place | #991 |

### Hindcast protocol

A *hindcast* is a forecast started from a past state, so it can be checked against what happened.

| | Proposal |
| --- | --- |
| **Leads** | 1, 2, 4, 8, 12 and 18 steps (5 to 90 days). A model that predicts two steps per call is scored at the same leads. |
| **Dev start dates** | Every 4th step of the validation split, 2013-10 to 2014-10 (about 18 starts), plus starts in 2015–2018 spread across seasons. Teams score on these freely. |
| **Test start dates** | Every 4th step of 2019–2022 that leaves room for 18 steps (about 70 starts). Organizers score submitted checkpoints on these for the leaderboard. |
| **Initial state** | The true state at the start, with the model's required history (two states for Samudra 2), as in training. |
| **Forcing** | True forcing over the forecast window, as in `samudra eval` and the paper. |

**Why split dev and test.** The data is public, so the test set can't be hidden. The split asks
teams to tune on dev starts, and keeps the leaderboard honest when organizers score the final
checkpoints.

**Batching.** Start dates are independent, so one model call can hold several of them. Training
already rolls out batches of independent windows this way, and the refactor's batched rollout
takes a batch of initial states.

### Output layout

Forecasts follow the WeatherBench convention:

```text
forecast:  (init_time, lead_time, lev, y, x)   # 2-D lat and lon carried as coordinates
truth:     (time, lev, y, x)                   # aligned on valid_time = init_time + lead_time
```

Latitude and longitude are 2-D coordinates, so the same code runs on curvilinear grids.

### Metrics

All metrics are weighted by `areacello`, the true cell area, and restricted to wet cells. Each is
computed per start date and lead, and a lead's score is the mean over start dates.

| Metric | Definition | Notes |
| --- | --- | --- |
| **RMSE** | √(Σ w (f − o)² / Σ w) over the cells of a region and band | As in #991, but per start and lead |
| **ACC** | Σ w f′ o′ / √(Σ w f′² · Σ w o′²), with f′ = f − c and o′ = o − c | c is the training-period pentad climatology (#986), not the evaluated period's own. Uncentered, as in WeatherBench |
| **Bias** | Σ w (f − o) / Σ w | Mean error, signed |
| **Skill** | 1 − MSE_model / MSE_reference | References: persistence, damped persistence, climatology, and the starting model |

<details>
<summary>Worked example: ACC with three cells</summary>

Take three equal-area cells. The climatology is c = (10, 12, 14) °C, the observation is
o = (11, 12, 13), and the forecast is f = (10.5, 12.5, 13.5).

- Anomalies: o′ = (1, 0, −1), f′ = (0.5, 0.5, −0.5).
- Σ f′o′ = 0.5 + 0 + 0.5 = 1.0.
- Σ f′² = 0.75 and Σ o′² = 2.

So ACC = 1.0 / √(0.75 · 2) = 0.82.

The forecast got the warm-west, cool-east pattern right, but it added a spurious warm anomaly in
the middle. Its RMSE is 0.5 °C. A forecast of pure climatology has RMSE 0.82 °C but no ACC at all
(its anomaly is zero), which is why scorecards report both.

</details>

### Where the scores are reported

**Variables.**
- Sea surface temperature (`thetao` at level 0) and sea surface salinity (`so` at level 0).
- Sea surface height (`zos`).
- Temperature and salinity averaged over each depth band.
- Surface currents (`uo`, `vo` at level 0).

**Regions.**
- The five basins from the published masks: Atlantic, Pacific, Indian, Southern and Arctic.
- The six regions #986 agreed on: Gulf Stream, Kuroshio, Agulhas, Malvinas, Niño 3.4, and the
  tropical Pacific. Yuan's paper code uses the same six boxes.
- Global, for field RMSE and ACC only. A global total of heat or salt is never scored, because
  errors of opposite sign in different basins cancel in it.

**Depth bands.**
- #986's 0–700, 700–2000, and >2000 m.
- A 0–300 m band, because skill at these leads lives mostly in the upper ocean.

Band means are thickness-weighted, as in #991.

**Heat-content drift by basin and band.** For each basin and band, the heat content is
H = ρ₀ c_p Σ θ dz · area, with MOM6's constants (`samudra.constants.RHO_0` and `CP_SW`). The drift
error at lead L is the error in how much H changed since the start, t₀:

  [H_forecast(t₀ + L) − H(t₀)] − [H_truth(t₀ + L) − H(t₀)]

It is reported in ZJ, and as the equivalent surface heat flux over the basin in W m⁻², which
students can compare with the forcing. The scorecard shows its mean over starts (a signed drift)
and its RMS.

### Climate indices

Each index is a single number per time: an area mean of an anomaly, against the training
climatology, over a box. The scorecard applies it to forecast and truth, and reports at each lead
its RMSE and its correlation with the truth across start dates. Each index is also scored against
persistence of its starting anomaly, the standard bar at these leads.

Boxes are selected with masks on 2-D latitude and longitude, not by slicing 1-D axes, so the same
code works on curvilinear grids.

| Index | Definition | Why | Recommendation |
| --- | --- | --- | --- |
| **Niño 3.4** | SST anomaly, 5°S–5°N, 170°W–120°W | ENSO is the leading signal at this range | **Headline** |
| **Indian Ocean Dipole** (dipole mode index) | SST anomaly over 10°S–10°N, 50°E–70°E minus that over 10°S–0°, 90°E–110°E | The leading mode of the Indian Ocean; seasonal, peaking in autumn | **Headline** |
| **Equatorial Pacific sea level** | `zos` anomaly, 5°S–5°N, 120°E–80°W | A sea-level index, as the discussion asked. It tracks the Pacific's warm-water volume, which leads ENSO by months | **Headline** |
| **Upper-ocean heat in Niño 3.4** | 0–300 m heat content anomaly in the Niño 3.4 box | The subsurface memory behind ENSO forecasts | Scorecard row |
| **Atlantic Niño** (ATL3) | SST anomaly, 3°S–3°N, 20°W–0° | The Atlantic's equatorial mode | Scorecard row; also the worked example in [Adding a metric](#adding-a-metric) |
| **East–west Pacific sea-level tilt** | `zos` anomaly, western box minus eastern box | The tilt that equatorial sea level alone misses | Hackathon contribution |
| **Gulf Stream path** | Latitude of a chosen SSH contour, 75°W–55°W | Sea level along a western boundary current; poorly resolved at 2° | Hackathon contribution, at 1° |
| PDO, AMV | Leading patterns of North Pacific and Atlantic SST | Monthly to decadal: too slow for 90 days | Not proposed |

**Smoothing.** The standard Niño 3.4 index uses a three-month running mean, longer than most of the
forecast. The proposal scores the five-day index at each lead, and also its mean over the
forecast's final 30 days.

**At 2°.** The Niño 3.4 box spans 5 by 25 cells at 2°. Before the indices are frozen, the 2°
index should be checked against the 1° index over the same years. Coarsening preserves area means,
so the two should agree closely, apart from cells at the box edges.

### The three views

#### The scorecard

The scorecard is a colored grid, as in WeatherBench. It comes in two layouts, both drawn from the
same scores.

- **One model's card,** for a team iterating. Rows are (variable, band) pairs, with one tab per
  region. Columns are leads. Each cell shows the percent change in RMSE against the starting
  model: blue where the team's model is better, red where it is worse, darker for bigger changes.
  A second tab shows the change in ACC.
- **The leaderboard,** for comparing models. Rows are models: the starting model, persistence,
  damped persistence, climatology, and each team. Columns are variables at each lead. This is
  WeatherBench's own layout. With the references as rows, anyone can see at a glance whether the
  starting model beats the simple forecasts, and where it doesn't.

**Noise.** A difference smaller than the variation across start dates isn't a real improvement. A
cell whose 90% interval spans zero is drawn pale. The interval comes from a block bootstrap over
calendar years, which `samudra.metrics` already implements. Blocks are needed because hindcasts
from nearby start dates overlap, so they aren't independent.

**Hover** shows the absolute values behind a cell: both RMSEs, their units, and the interval.

#### Curves

For each headline variable and index: RMSE and ACC against lead time, one line per model, with
persistence and climatology drawn as references. These are the plots the lab discussion asked for
first, because ML students already know how to read them.

#### Maps

Three maps, for SST, SSH and 0–300 m heat content, at 20 days and at the longest lead:

- **An RMSE map** over test starts.
- **A bias map,** the mean error over starts.
- **A skill map,** 1 − MSE_model / MSE_starting model in each cell, colored like the scorecard.

Yuan's paper figures set the conventions to keep: a Robinson projection centered on the Pacific, the
`cmocean` balance colormap for signed fields, symmetric color limits at the 99th percentile shared
by every model in a figure, land in light gray, and the area-weighted RMSE written above each
panel.

### The headline number

**The headline number** is the geometric mean of the RMSE ratios against the starting model over a
curated set of rows, at all leads, reported as a percent change. The set:

- SST, SSH and 0–300 m temperature in each of the five basins;
- heat-content drift in the 0–300 m and 0–700 m bands in each basin;
- the three headline indices.

**Why a geometric mean of ratios.** It doesn't depend on units, it weighs a 10% gain the same
wherever it happens, and it can't be won by improving one variable with large errors.

**Why a curated set.** Every row in it is something a student can name and find on a map. The full
scorecard still shows everything else.

**The gate on top.** The #991 physical-bounds gate applies too. A model that produces non-finite
values or temperatures below freezing doesn't place, however good its RMSE.

### How it is shown

One set of scores feeds three outputs, so a team sees the same thing everywhere:

- **In a notebook,** `render` draws the scorecard, curves and maps as figures, and returns them.
- **As a page,** `render(..., path="scorecard.html")` writes one self-contained HTML file: the
  colored grid with tabs and hover, then the curves and maps. It needs no server. It opens in a
  browser, displays inside Colab, and can be published as the leaderboard.
- **From a terminal,** `samudra scorecard predictions.zarr --out card/` scores a saved hindcast
  and writes the table, the page and the figures.

The page is generated from the tidy table with plain HTML and CSS, so it adds no plotting
dependency. The figures use matplotlib, cartopy and cmocean, which Samudra already requires.

### Code layout

The scorecard is pure functions over xarray, extending #991's `samudra.metrics.skill` and
`samudra.metrics.scorecard`. The names below are proposals:

```python
import samudra as sam

reference = sam.scorecard.reference_products("om4_twodeg")   # climatology, masks, starting model's scores
forecasts = sam.scorecard.hindcast(emulator, data, starts=sam.scorecard.DEV_STARTS,
                                   leads=sam.scorecard.LEADS)  # xr.Dataset (init_time, lead_time, ...)
table = sam.scorecard.score(forecasts, truth=data.truth(), reference=reference)  # tidy DataFrame
sam.scorecard.render(table)                                   # the scorecard, curves and maps
```

Each step has one job:

- **`hindcast`** is the only function that runs a model.
- **`score`** only computes, so any forecast in this layout can be scored, including other
  groups' models and saved Zarr stores.
- **`render`** only draws.

Following the `samudra.metrics` rule "reduce before you regrid", every reduction happens on the
model's native grid.

### Adding a metric

Metrics and indices are plain functions, passed to `score` explicitly. There is no global
registry. They come in two kinds:

- **A field metric** takes a forecast, the truth and cell weights, and reduces over space. It
  returns one value per (start, lead). RMSE, ACC and bias are field metrics.
- **An index** takes one field and returns one value per time. The scorecard applies it to forecast
  and truth, and scores the two series against each other.

The Atlantic Niño, written as an index:

```python
import samudra as sam

def atlantic_nino(sst, area, climatology):
    """ATL3: the area-mean SST anomaly over 3°S–3°N, 20°W–0°."""
    box = sam.regions.box(sst, lat=(-3, 3), lon=(-20, 0))   # a mask from 2-D lat and lon
    return sam.metrics.area_mean(sst - climatology, area.where(box))

indices = {**sam.scorecard.INDICES, "atl3": atlantic_nino}
table = sam.scorecard.score(forecasts, truth=data.truth(), reference=reference, indices=indices)
```

**What a new metric needs to merge:**
- a docstring that says what it measures in physical terms, with a source;
- a test against a case worked by hand, like the ACC example above;
- a test that it ignores land values.

A docs page, "Adding a metric", walks through this example. The hackathon task list names the
metrics the lab wants and hasn't built; the indices marked "hackathon contribution" above are the
first entries.

### Data the scorecard needs

**1. A published training climatology and lag-1 coefficients at 2°** (#994). Without them, every
team spends time building them.

**2. Region masks at 2°.**
- The basin masks exist at native resolution, 1°, ½° and ¼°, but not at 2°. They can be made by
  coarsening the 1° masks if the two grids nest, or else by regridding the native masks.
- The six #986 regions and the index boxes need masks too, preferably in one regions store per
  resolution.

**3. A small scoring bundle.**
- **Colab reads slowly from OSN.** Each request takes 0.4–3.5 s, and the 2° store is thousands of
  small objects. In a rehearsal of the Colab notebook, streaming the first batch of 16 samples
  took over five minutes, while with a local copy the whole notebook ran in about four.
- The hackathon data is moving to a host near Colab, and the scoring bundle should move with it.
  It holds the scored variables over the dev and test windows, packaged as a few large objects.
- The Colab notebook downloads 650 MB for six years of the same variables. By that measure, the
  bundle for 2013–2022 is about 1 GB.

**4. The starting model at 2°.** The organizers will train several Samudra 2 models at 2° and host
their checkpoints. One of them is the starting model: the teams' starting point, and the reference
every cell compares with. Its scorecard on the dev and test starts is published before the
hackathon. The others can appear on the leaderboard as rows of their own, which shows teams how
far a change of loss or architecture moves the scores.

### Cost

At 2°, a Samudra 2 call takes about a quarter of the 1° preset's 1.4 TFLOP. Each call predicts two
steps, so an 18-step hindcast is 9 calls.

- **Dev set, about 50 starts:** about 450 calls, or under a minute on a T4 by a throughput
  estimate. No T4 timing exists yet.
- **The real cost is reading data,** which is why the scoring bundle matters.

## Relationship to the rest of the metrics system

**Aggregators.**
- The scorecard doesn't use `samudra.aggregator`, and nothing here changes it.
- #1009 proposes scoring rollout validation with short hindcasts from many start dates. Later, the
  same `hindcast` and `score` functions could replace the aggregator-based rollout validation.
  That would be the first step in retiring aggregators.

**Shared kernels.**
- ACC, the indices, heat-content drift and region masks belong in `samudra.metrics.kernels` and a
  small `samudra.regions`, so `samudra.viz` can use them too. #1083 already moves the Niño 3.4
  scores into kernels.

## Out of scope

- **Alternative forcings for the hindcasts.** The hindcasts use the data's true forcing, as the
  paper and `samudra eval` do. Forcing choices are a separate line of work.
- **Physical-balance diagnostics,** such as how well a forecast respects thermal-wind balance.
  They are valuable, but they aren't simple metrics for students.
- **Probabilistic scores.** CRPS and the spread–skill ratio come with ensembles, after the
  refactor's ensemble work. The `init_time` and `lead_time` layout leaves room for a `member`
  dimension.
- **Scoring against observations.** `samudra.metrics` already does this for long rollouts.

## Timeline

| By | What |
| --- | --- |
| Dec 23 | Decisions below settled. #991 and #997 rebased onto `main`. The 2° models training |
| Dec 30 | ACC, regions, bands, heat-content drift and the indices as kernels, with tests. The hindcast runner. The 2° Niño 3.4 check |
| Jan 6 | Climatology, masks and scoring bundle published at 2° on the hackathon data host. The HTML page and the command |
| Jan 8 | The 2° checkpoints hosted, and the starting model's scorecard published (dev and test). API frozen together with the refactor |
| Jan 12 | The Colab notebook scores a checkpoint. Docs pages on reading the scorecard and adding a metric. The hackathon task list |
| Jan 16 | Hackathon. Organizers score submissions on the test starts |

## Decisions for review

**Settled since the first draft:**

- **Resolution:** 2°, as in the Colab notebook and the lab discussion.
- **Forcing:** the data's true forcing, as in the paper.
- **Bands:** 0–300 m is added to #986's layers.
- **Headline:** a curated set of rows rather than every cell.

**Open:**

1. **Start dates.** Is the dev/test split right? Should test starts sample all seasons equally, or
   oversample the ENSO-active years?
2. **Leads.** Score at 1, 2, 4, 8, 12 and 18 steps, or at every step to 18?
3. **Indices.** Are Niño 3.4, the Indian Ocean Dipole and equatorial Pacific sea level the right
   three for the headline? This is a question for the lab's ocean scientists.
4. **ACC.** Uncentered (WeatherBench), or centered on each map's mean anomaly?
5. **Starting model.** Which of the hosted 2° models is the reference every cell compares with?
   A strong reference makes gains hard to find. A plain one, such as the preset as is, leaves room
   to improve, and the stronger models still appear on the leaderboard.
6. **#991 and #997.** Land them as they are, then add hindcasts on top? Or fold everything into one
   scorecard PR?
