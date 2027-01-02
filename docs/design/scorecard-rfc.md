<!--
SPDX-FileCopyrightText: 2026 Samudra Authors

SPDX-License-Identifier: CC-BY-4.0
-->

# RFC: a short-range scorecard for Samudra models

| | |
| --- | --- |
| Status | Draft, revised after review |
| Authors | Alex Merose, with Claude (Opus 5.5) |
| Date | 2026-12-18; revised 2026-12-21 |
| First release | By 2027-01-08, for its first use at the 2027-01-16 hackathon |

## Summary

**The scorecard is a standard, reproducible way to measure how well a Samudra model forecasts the
ocean from 5 to 90 days ahead.** Anyone changing a model (its architecture, loss, data or training
schedule) runs the same protocol and gets scores that can be compared with every other model's.
Today, each experiment chooses its own metrics, start dates and baselines, so results from
different experiments rarely line up. The scorecard fixes those choices once, publishes them, and
versions them.

It answers two questions about any change: **did forecasts get better, and where?**

- **Hindcasts.** Forecasts start from many past dates, with the true forcing over each forecast,
  as in the Samudra papers. They're scored at leads from 5 to 90 days.
- **Metrics.** RMSE and anomaly correlation (ACC) against lead time, for each variable, reported
  by ocean basin and depth band rather than only as a global mean.
- **Climate indices.** Niño 3.4, the Indian Ocean Dipole and equatorial Pacific sea level: the
  large-scale signals that dominate this range.
- **Heat content.** Drift by basin and depth band, never only as a global total, which hides
  errors that cancel.
- **Baselines.** Persistence, damped persistence and climatology are scored alongside every model,
  so a score always says whether a model beats the simplest forecasts.
- **Uncertainty.** Each score carries a bootstrap interval, so a reader can tell a real difference
  from noise.
- **Display.** A colored scorecard in the style of WeatherBench, curves against lead time, and a
  map atlas, from one set of scores.

The scoring code takes any forecast laid out as xarray, so it can also score saved forecasts and
models built outside Samudra. Adding a metric or an index is one small function.

**Out of scope:** long rollouts and climate drift, which `samudra eval` covers; alternative
forcings; physical-balance diagnostics such as thermal wind; ensemble scores; and scoring against
observations. Each could be added later as its own view.

**First use.** The scorecard's first release is the evaluation for the January 2027 hackathon,
where teams improve a 2° Samudra 2 model (see [First use](#first-use-the-january-2027-hackathon)).
The design doesn't depend on the hackathon: it runs at any published resolution, and its scores
stay comparable for as long as the protocol version doesn't change.

## Requirements

- **Objective and fixed.** Start dates, leads, regions, climatology and metrics are fixed by a
  versioned protocol, not chosen per experiment.
- **Comparable over time.** Each set of scores records the protocol version, the data version and
  the model checkpoint. Scores from different protocol versions are never compared.
- **Cheap enough for a development loop.** Scoring a 2° model on the development start dates takes
  minutes on one small GPU, such as Colab's T4, and reads little data.
- **Regional.** Every score is available by basin, region and depth band. A global mean alone can
  hide a model that improves one ocean by degrading another.
- **Open to new metrics.** Adding a metric or an index doesn't require changing the scorecard (see
  [Code](#code)).

## Metrics at a glance

| Metric | Answers | Reported for | In the headline |
| --- | --- | --- | --- |
| **RMSE** | How far off is the forecast? | Every variable, region, band and lead | Yes, as a ratio to the reference model |
| **ACC** | Is the anomaly pattern right, whatever its size? | Every variable, region, band and lead | No: shown beside RMSE |
| **Bias** | Is the forecast too warm, too salty, too high? | Every variable, region, band and lead | No |
| **Skill** against persistence, damped persistence and climatology | Does the model beat the simplest forecasts? | Every row | No: the baselines are rows of their own |
| **Climate indices** | Does the forecast get the large-scale signals right? | Each index and lead | Yes |
| **Heat-content drift** | Is heat appearing or vanishing where it shouldn't? | Each basin, band and lead | Yes (upper bands) |
| **Physical-bounds gate** (#991) | Is the forecast physically possible? | Each model | A model that fails isn't ranked |

All metrics are weighted by cell area and restricted to wet cells. ACC uses anomalies from the
training-period climatology (#986), uncentered as in WeatherBench. Each score is computed per start
date and averaged over starts.

**Where scores are reported.**
- **Variables:** surface temperature, salinity and height; temperature and salinity averaged over
  each depth band; surface currents.
- **Regions:** the five basins (Atlantic, Pacific, Indian, Southern, Arctic); the six regions
  agreed in #986 (Gulf Stream, Kuroshio, Agulhas, Malvinas, Niño 3.4, tropical Pacific); and
  global, for field RMSE and ACC only.
- **Depth bands:** 0–300, 0–700, 700–2000, and >2000 m.
- **Heat-content drift:** the error in each basin and band's change in heat content since the
  start, in ZJ and as the equivalent surface heat flux in W m⁻².

## Hindcast protocol

A *hindcast* is a forecast started from a past state, so it can be checked against what happened.

| | Proposal |
| --- | --- |
| **Leads** | 1, 2, 4, 8, 12 and 18 steps (5 to 90 days) |
| **Development start dates** | Every 4th step of 2013-10 to 2014-10, plus starts in 2015–2018 spread across seasons (about 50). Use these freely while developing |
| **Test start dates** | Every 4th step of 2019–2022 (about 70). Reserved for reported results: leaderboards, papers and release notes |
| **Initial state** | The true state, with the model's required history |
| **Forcing** | True forcing over the forecast window, as in `samudra eval` and the papers |

The data is public, so the test start dates can't be hidden. The split is a convention: tune on
the development starts, and report on the test starts. Results tuned on the test starts aren't
comparable with the rest.

**Versioning.** The start dates, leads, regions, climatology and the definitions of the headline
rows make up a protocol version. Changing any of them starts a new version. Adding a metric or an
index that isn't in the headline doesn't.

## Climate indices

Each index is an area mean of an anomaly over a box, scored at each lead by its RMSE and its
correlation with the truth across start dates, and against persistence of its starting anomaly.

| Index | Box | Recommendation |
| --- | --- | --- |
| **Niño 3.4** | SST, 5°S–5°N, 170°W–120°W | Headline: ENSO is the leading signal at this range |
| **Indian Ocean Dipole** | SST, 10°S–10°N, 50°E–70°E minus 10°S–0°, 90°E–110°E | Headline: the Indian Ocean's leading mode |
| **Equatorial Pacific sea level** | `zos`, 5°S–5°N, 120°E–80°W | Headline: it tracks the warm-water volume that leads ENSO |

<details>
<summary>Other candidates</summary>

| Index | Recommendation |
| --- | --- |
| Upper-ocean (0–300 m) heat in the Niño 3.4 box: the subsurface memory behind ENSO | Scorecard row |
| Atlantic Niño (ATL3: SST, 3°S–3°N, 20°W–0°) | Scorecard row |
| East–west Pacific sea-level tilt | Contribution welcome |
| Gulf Stream path (latitude of an SSH contour) | Contribution welcome, at 1° or finer: poorly resolved at 2° |
| PDO, AMV | Not proposed: too slow for 90 days |

The standard Niño 3.4 index uses a three-month running mean. The scorecard scores the five-day
index at each lead, and its mean over the forecast's last 30 days. Before the indices are frozen,
the 2° Niño 3.4 index should be checked against the 1° index.

</details>

## The three views

**The scorecard** is a colored grid, as in WeatherBench. There are two layouts:
- **one model's card,** for someone iterating on a model. Rows are variables and bands, with a tab
  per region; columns are leads. Each cell is the percent change in RMSE against the reference
  model: blue where better, red where worse, darker for bigger changes. A second tab shows ACC.
- **the leaderboard.** Rows are models: the baselines, released checkpoints and submitted models.
  Columns are variables at each lead.

A cell whose 90% interval spans zero is drawn pale, so nobody chases noise. The interval comes
from a paired block bootstrap over start dates. The model's and the reference's scores are
resampled together, so the interval is for their difference. Blocks are runs of consecutive starts
spanning 90 days, the longest lead, so forecasts in one block share little of their verification
period with the next. The test start dates make about 16 blocks, and the development start dates
at least five. The calendar-year bootstrap in `samudra.metrics` doesn't fit here: it is built for
multi-year rollouts, and needs at least five years, one more than the test period has. Hovering
over a cell shows the values behind it.

**Curves:** RMSE and ACC against lead time for each headline variable and index, one line per
model, with persistence and climatology as references.

**The atlas:** RMSE, bias and skill maps for each variable at a few depths and leads, with the
difference from the reference model beside each. The error-map atlas in #920 is the model: shared
color scales clipped at a high percentile, and blue for lower error. The Samudra 2 paper's figures
add a Robinson projection centered on the Pacific and the area-weighted RMSE above each panel.

**Where they appear:** as figures in a notebook, as one self-contained HTML page (no server; it
also serves as the published leaderboard), and from a `samudra scorecard` command that writes both.

## The headline number

The geometric mean of the RMSE ratios against the reference model, over a curated set of rows at
all leads, as a percent change. The set: surface temperature, sea level and 0–300 m temperature in
each basin; heat-content drift in the 0–300 and 0–700 m bands in each basin; and the three
headline indices.

- **Ratios** don't depend on units, and can't be won by improving one variable with large errors.
- **A curated set** keeps every row something a reader can name and find on a map. The scorecard
  still shows everything else.
- The physical-bounds gate applies on top.

The headline is a summary for ranking. Conclusions about a change should come from the full card,
which shows where it helped and where it hurt.

## Reference model

Every cell compares with one reference model, fixed per protocol version and resolution. The
reference should be a plain, reproducible model that is easy to beat in some places and hard in
others: for example, the Samudra 2 preset trained with its published settings. Stronger models
still appear on the leaderboard as rows; they just aren't the yardstick. A second seed of the
reference is scored too, so readers can see how large a difference seed noise alone produces.

## What's needed

| Need | State |
| --- | --- |
| Training climatology and lag-1 coefficients at each resolution | Not published (#994). 2° comes first |
| Basin and region masks | Exist at 1°, ½° and ¼°. 2° to add |
| A small scoring data bundle per resolution | About 1 GB at 2°. Hosted with the training data, near where models are trained: Colab reads slowly from OSN (0.4–3.5 s per request) |
| ACC, the indices, heat-content drift, the start-date bootstrap, the hindcast runner | Not written. Damped persistence and the bounds gate exist in drafts #991 and #997 |
| Batched `forecast` over many start dates, and the truth as xarray | Small additions to the library (#1088) |
| Reference models and published scorecards for released checkpoints | To train and publish |

## Code

<details>
<summary>Code layout (proposed names)</summary>

Pure functions over xarray in `samudra.metrics`, independent of the aggregators:

```python
import samudra as sam

reference = sam.scorecard.reference_products("om4_twodeg")   # climatology, masks, reference scores
forecasts = sam.scorecard.hindcast(emulator, data, starts=sam.scorecard.DEV_STARTS,
                                   leads=sam.scorecard.LEADS)  # (init_time, lead_time, lev, y, x)
table = sam.scorecard.score(forecasts, truth=data.truth(), reference=reference)  # tidy DataFrame
sam.scorecard.render(table)                                   # the scorecard, curves and atlas
```

`hindcast` is the only step that runs a model. `score` only computes, so any forecast in this
layout can be scored, including saved Zarr stores and models from other groups or frameworks.
`render` only draws. Latitude and longitude are 2-D coordinates, so the code also works on
curvilinear grids. Every table records the protocol version, the data version and the checkpoint.

</details>

<details>
<summary>Adding a metric</summary>

Metrics and indices are plain functions, passed to `score` explicitly. A *field metric* reduces a
forecast and the truth over space to one value per start and lead. An *index* turns one field into
one value per time.

```python
def atlantic_nino(sst, area, climatology):
    """ATL3: the area-mean SST anomaly over 3°S–3°N, 20°W–0°."""
    box = sam.regions.box(sst, lat=(-3, 3), lon=(-20, 0))
    return sam.metrics.area_mean(sst - climatology, area.where(box))

table = sam.scorecard.score(forecasts, truth=data.truth(), reference=reference,
                            indices={**sam.scorecard.INDICES, "atl3": atlantic_nino})
```

To merge, a metric needs a docstring saying what it measures in physical terms, with a source; a
test against a case worked by hand; and a test that it ignores land values.

</details>

<details>
<summary>Worked example: ACC with three cells</summary>

Take three equal-area cells. The climatology is c = (10, 12, 14) °C, the observation is
o = (11, 12, 13), and the forecast is f = (10.5, 12.5, 13.5).

- Anomalies: o′ = (1, 0, −1), f′ = (0.5, 0.5, −0.5).
- Σ f′o′ = 1.0, Σ f′² = 0.75 and Σ o′² = 2, so ACC = 1.0 / √(0.75 · 2) = 0.82.

The forecast got the warm-west, cool-east pattern right but added a spurious warm anomaly in the
middle. Its RMSE is 0.5 °C. A forecast of pure climatology has RMSE 0.82 °C and no ACC at all (its
anomaly is zero), which is why scorecards report both.

</details>

## First use: the January 2027 hackathon

The first release is built for a hackathon on January 16, 2027, which also tests whether the
scorecard works for people new to the project.

- **Teams start from a 2° Samudra 2 model** and may change anything: architecture, loss, data
  window, rollout length. They work in Colab notebooks on a T4 GPU, which sets the cost
  requirement above.
- **Teams score themselves on the development start dates.** The organizers score submitted
  checkpoints on the test start dates for the leaderboard.
- **Some teams may contribute evaluation code instead,** which tests how easy it is to add a
  metric.

Before the hackathon, the organizers train about ten 2° models from the Samudra 2 preset as the
first leaderboard rows. They test, alone and in every combination, three choices that each helped
in 1° experiments but have rarely been combined:

| Choice | Off (the preset) | On | Code and experiments |
| --- | --- | --- | --- |
| **Loss** | Dynamic variance-weighted MSE | Δ-norm | #1043; #984, #1000, #1004, #1065 |
| **Steps per call** | 2 in, 2 out | 2 in, 1 out | #969, #1000 |
| **Rollout training** | The preset's rollout | The multi-stage curriculum | #999; #987 |

Three choices, each on or off, make eight models, which show whether the gains add up or get in
each other's way. Three more complete the set: the Perceiver network (#842, #848), with the
preset's settings and with the best combination; and a second seed of the preset. Training each
takes a fraction of a 1° run, because 2° has a quarter of the cells.

| By | What |
| --- | --- |
| Dec 23 | Open questions settled. The organizers' models training |
| Dec 30 | Metrics, indices and the hindcast runner, with tests |
| Jan 6 | Climatology, masks and scoring bundle published at 2°. The HTML page and the command |
| Jan 8 | Checkpoints hosted and their scorecards published. API frozen with the library refactor |
| Jan 12 | The Colab notebook scores a checkpoint. Docs on reading the scorecard and adding a metric |
| Jan 16 | Hackathon. Organizers score submissions on the test start dates |

## Decisions

**Settled:** true forcing; the 0–300 m band; a curated headline; 2° for the first release.

**Open:**
1. **Indices.** Niño 3.4, the Indian Ocean Dipole and equatorial Pacific sea level for the
   headline? A question for ocean scientists.
2. **Reference model.** Which model does every cell compare with? A plain one, such as the
   preset, leaves room to improve; stronger ones still appear on the leaderboard.
3. **Start dates.** Is the development/test split right? Should test starts oversample
   ENSO-active years?
4. **Leads.** 1, 2, 4, 8, 12 and 18 steps, or every step to 18?
5. **#991 and #997.** Land them as they are, then add hindcasts on top, or fold everything into one
   scorecard PR?
6. **The hackathon's models.** Are Δ-norm, 2-in-1-out and the rollout curriculum the right three
   choices to combine?
