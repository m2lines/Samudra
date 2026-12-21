<!--
SPDX-FileCopyrightText: 2026 Samudra Authors

SPDX-License-Identifier: CC-BY-4.0
-->

# RFC: a short-range scorecard for the hackathon, and the metrics system behind it

| | |
| --- | --- |
| Status | Draft, revised after the December 18 lab discussion |
| Authors | Alex Merose, with Claude (Opus 5.5) |
| Date | 2026-12-18; revised 2026-12-21 |
| Needed by | 2027-01-08 (API freeze); used at the 2027-01-16 hackathon, and after it |

## Executive summary

**What we agreed on December 18.**
- Teams improve a 2° Samudra 2 model at forecasting the ocean 5 to 90 days ahead.
- Forecasts are scored from many past start dates, with the true forcing, as in the paper.
- **Metrics:** RMSE and anomaly correlation (ACC) against lead time, per variable, reported by
  ocean basin and depth band, never only as a global mean.
- **Indices:** Niño 3.4, the Indian Ocean Dipole, and equatorial Pacific sea level.
- **Heat content:** drift by basin and depth band, never a global total, which hides
  compensating errors.
- **Display:** a WeatherBench-style colored scorecard, curves against lead time, and a map atlas.
- **Out of scope:** alternative forcings, physical-balance diagnostics such as thermal wind, and
  ensemble scores.

**Lab members' choices, and how they combine.** Before the hackathon, the organizers train and
host about ten 2° models. They test the lab's recent choices one at a time and together:
- the Δ-norm loss;
- predicting one step per call instead of two (2-in-1-out);
- the multi-stage rollout curriculum;
- the Perceiver network.

All of them are scored on the same card, and they appear on the leaderboard
[as rows](#the-organizers-models). Teams then start from one of them.

**Decisions for this meeting.**
1. Are those the right three headline indices?
2. Which model is the reference every score compares with?
3. Are the dev and test start dates right?
4. Are those the right choices to combine?

**Needed by January 8:** a 2° climatology, 2° region masks, a scoring data bundle hosted near
Colab, and the trained models.

## The task

- **Teams start from a 2° Samudra 2 model** and may change anything: architecture, loss, data
  window, rollout length.
- **They work in Colab notebooks on a T4 GPU,** so scoring must take minutes and read little data.
- **Some teams may contribute evaluation code instead,** so adding a metric must be easy
  (see [Code](#code)).

## Metrics at a glance

| Metric | Answers | Reported for | In the headline |
| --- | --- | --- | --- |
| **RMSE** | How far off is the forecast? | Every variable, region, band and lead | Yes, as a ratio to the reference model |
| **ACC** | Is the anomaly pattern right, whatever its size? | Every variable, region, band and lead | No: shown beside RMSE |
| **Bias** | Is the forecast too warm, too salty, too high? | Every variable, region, band and lead | No |
| **Skill** against persistence, damped persistence and climatology | Does the model beat the simplest forecasts? | Every row | No: the references are rows of their own |
| **Climate indices** | Does the forecast get the large-scale signals right? | Each index and lead | Yes |
| **Heat-content drift** | Is heat appearing or vanishing where it shouldn't? | Each basin, band and lead | Yes (upper bands) |
| **Physical-bounds gate** (#991) | Is the forecast physically possible? | Each model | A model that fails doesn't place |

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
| **Dev start dates** | Every 4th step of 2013-10 to 2014-10, plus starts in 2015–2018 spread across seasons (about 50). Teams score on these freely |
| **Test start dates** | Every 4th step of 2019–2022 (about 70). Organizers score submitted checkpoints on these |
| **Initial state** | The true state, with the model's required history |
| **Forcing** | True forcing over the forecast window, as in `samudra eval` and the paper |

The data is public, so the test set can't be hidden. The split asks teams to tune on dev starts,
and keeps the leaderboard honest.

## Climate indices

Each index is an area mean of an anomaly over a box, scored at each lead by its RMSE and its
correlation with the truth across start dates, and against persistence of its starting anomaly.

| Index | Box | Recommendation |
| --- | --- | --- |
| **Niño 3.4** | SST, 5°S–5°N, 170°W–120°W | Headline: ENSO is the leading signal at this range |
| **Indian Ocean Dipole** | SST, 10°S–10°N, 50°E–70°E minus 10°S–0°, 90°E–110°E | Headline: the Indian Ocean's leading mode |
| **Equatorial Pacific sea level** | `zos`, 5°S–5°N, 120°E–80°W | Headline: the sea-level index the discussion asked for. It tracks the warm-water volume that leads ENSO |

<details>
<summary>Other candidates</summary>

| Index | Recommendation |
| --- | --- |
| Upper-ocean (0–300 m) heat in the Niño 3.4 box: the subsurface memory behind ENSO | Scorecard row |
| Atlantic Niño (ATL3: SST, 3°S–3°N, 20°W–0°) | Scorecard row |
| East–west Pacific sea-level tilt | Hackathon contribution |
| Gulf Stream path (latitude of an SSH contour) | Hackathon contribution, at 1°: poorly resolved at 2° |
| PDO, AMV | Not proposed: too slow for 90 days |

The standard Niño 3.4 index uses a three-month running mean. The scorecard scores the five-day
index at each lead, and its mean over the forecast's last 30 days. Before the indices are frozen,
the 2° Niño 3.4 index should be checked against the 1° index.

</details>

## The organizers' models

The lab has several recent choices that each helped in 1° experiments, but they have rarely been
tested together. The organizers train every combination of three of them at 2°, from the Samudra
2 preset:

| Choice | Off (the preset) | On | Code and experiments |
| --- | --- | --- | --- |
| **Loss** | Dynamic variance-weighted MSE | Δ-norm | #1043; #984, #1000, #1004, #1065 |
| **Steps per call** | 2 in, 2 out | 2 in, 1 out | #969, #1000 |
| **Rollout training** | The preset's rollout | The multi-stage curriculum | #999; #987 |

Three choices, each on or off, make eight models. Each choice is then measured alone, with each of
the others, and with both. That shows whether the gains add up or get in each other's way. Three
more runs complete the set:

- **the Perceiver network** (#842, #848), with the preset's settings and with the best
  combination;
- **a second seed of the preset,** so readers can tell a real difference from seed noise.

All eleven go on the leaderboard as rows, next to persistence and climatology. Training each takes
a fraction of a 1° run, because 2° has a quarter of the cells.

## The three views

**The scorecard** is a colored grid, as in WeatherBench. There are two layouts:
- **one model's card,** for a team iterating. Rows are variables and bands, with a tab per region;
  columns are leads. Each cell is the percent change in RMSE against the reference model: blue
  where better, red where worse, darker for bigger changes. A second tab shows ACC.
- **the leaderboard.** Rows are models: the organizers' models, the references and the teams.
  Columns are variables at each lead.

A cell whose 90% interval spans zero is drawn pale, so teams don't chase noise. The interval comes
from a block bootstrap over calendar years, which `samudra.metrics` already implements. Hovering
over a cell shows the values behind it.

**Curves:** RMSE and ACC against lead time for each headline variable and index, one line per
model, with persistence and climatology as references.

**The atlas:** RMSE, bias and skill maps for each variable at a few depths and leads, with the
difference from the reference model beside each. The error-map atlas in #920 is the model: shared
color scales clipped at a high percentile, and blue for lower error. Yuan's paper figures add a
Robinson projection centered on the Pacific and the area-weighted RMSE above each panel.

**Where they appear:** as figures in a notebook, as one self-contained HTML page (no server; it
also serves as the published leaderboard), and from a `samudra scorecard` command that writes both.

## The headline number

The geometric mean of the RMSE ratios against the reference model, over a curated set of rows at
all leads, as a percent change. The set: surface temperature, sea level and 0–300 m temperature in
each basin; heat-content drift in the 0–300 and 0–700 m bands in each basin; and the three
headline indices.

- **Ratios** don't depend on units, and can't be won by improving one variable with large errors.
- **A curated set** keeps every row something a student can name and find on a map. The
  scorecard still shows everything else.
- The physical-bounds gate applies on top.

## What's missing

| Need | State |
| --- | --- |
| Training climatology and lag-1 coefficients at 2° | Not published (#994) |
| Basin and region masks at 2° | Exist at 1°, ½° and ¼° only |
| A scoring data bundle near Colab | Colab reads slowly from OSN (0.4–3.5 s per request). The bundle, about 1 GB, moves with the hackathon data |
| ACC, the indices, heat-content drift, the hindcast runner | Not written. Damped persistence and the bounds gate exist in drafts #991 and #997 |
| Batched `forecast` over many start dates, and the truth as xarray | Small additions to the library refactor (#1088) |
| The organizers' models | To train |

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
layout can be scored, including other groups' models and saved Zarr stores. `render` only draws.
Latitude and longitude are 2-D coordinates, so the code also works on curvilinear grids.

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

## Timeline

| By | What |
| --- | --- |
| Dec 23 | Decisions settled. The organizers' models training |
| Dec 30 | Metrics, indices and the hindcast runner, with tests |
| Jan 6 | Climatology, masks and scoring bundle published at 2°. The HTML page and the command |
| Jan 8 | Checkpoints hosted and their scorecards published. API frozen with the library refactor |
| Jan 12 | The Colab notebook scores a checkpoint. Docs on reading the scorecard and adding a metric |
| Jan 16 | Hackathon. Organizers score submissions on the test starts |

## Decisions for review

**Settled:** 2° resolution; true forcing; the 0–300 m band; a curated headline.

**Open:**
1. **Indices.** Niño 3.4, the Indian Ocean Dipole and equatorial Pacific sea level for the
   headline? A question for the lab's ocean scientists.
2. **Reference model.** Which organizers' model does every cell compare with? A plain one, such as
   the preset, leaves teams room to improve; the stronger ones still appear on the leaderboard.
3. **Start dates.** Is the dev/test split right? Should test starts oversample ENSO-active years?
4. **Choices to combine.** Are Δ-norm, 2-in-1-out and the rollout curriculum the right three?
   Should another lab member's choice replace one?
5. **Leads.** 1, 2, 4, 8, 12 and 18 steps, or every step to 18?
6. **#991 and #997.** Land them as they are, then add hindcasts on top, or fold everything into one
   scorecard PR?
