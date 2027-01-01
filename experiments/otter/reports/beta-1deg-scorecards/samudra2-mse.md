<!--
SPDX-FileCopyrightText: 2026 Samudra Authors

SPDX-License-Identifier: CC-BY-4.0
-->

# Scorecard: forecast-8yr

Track `om4-v2026-09-onedeg-thermo_dynamic_all` · window 2015-2022 · truth `s3://m2lines-pubs/Samudra/v2026-09/om4_onedeg/OM4.zarr` · rollout from 2014-10-20 12:00:00 · champion `samudra2-paper`

## Gate

**FAIL**

| Check | Result | Detail |
|---|---|---|
| finite | pass | every wet cell finite at every step |
| sst_max | pass | warmest 36.72 degC vs truth 35.55 (limit +2) |
| temperature_min | **fail** | coldest -8.77 degC vs truth -2.20 (limit -1); 3.57e-04 of wet area below -2.5 degC on average. Worse than the champion (area below -2.5 degC 0.000357 vs 4.72e-05) |
| salinity_nonnegative | **fail** | freshest -1.614 psu; 3.09e-06 of wet area below 0 on average. Worse than the champion (area below 0 psu 3.09e-06 vs 1.51e-06) |
| no_regression_vs_champion | **fail** | regressed or not finite: bias uo/upper, bias vo/upper, bias vo/intermediate, bias thetao/deep, bias zos/surface |

## Physical plausibility, over the window

| Variable | Max (model / truth) | Min (model / truth) | Unphysical share of wet area | Non-finite share |
|---|---|---|---|---|
| `thetao` | 36.7 / 35.5 | -8.77 / -2.2 | 0.000357 / 0 | 0 |
| `so` | 42.7 / 42.7 | -1.61 / 0.0108 | 3.09e-06 / 0 | 0 |
| `uo` | 1.97 / 2.03 | -1.46 / -1.56 | 0 / 0 | 0 |
| `vo` | 1.49 / 1.55 | -1.53 / -1.64 | 0 / 0 | 0 |
| `zos` | 1.6 / 1.88 | -1.99 / -2.01 | 0 / 0 | 0 |

## Skill by variable and layer

Skill is 1 − MSE_model / MSE_reference: 1 is perfect, 0 matches the reference, negative is worse. Window values weight each calendar year equally, with a 95% calendar-year block-bootstrap interval. Persistence holds the rollout's initial state fixed, so its skill is meaningful only at short leads. Bias is model minus truth, volume-weighted. A variance ratio below 1 means the rollout keeps less deseasonalized variability than the truth. Verdicts compare window values with the champion's, with a paired calendar-year bootstrap at 99%, the level the gate uses.

| Variable | Layer | Skill vs climatology | Skill vs damped persistence | Skill vs persistence, step 1 | Skill vs persistence, steps 2-6 (to 1 mo) | Bias | Anomaly variance ratio (full rollout) | vs champion (skill, bias) |
|---|---|---|---|---|---|---|---|---|
| `thetao` | upper | 0.467 [0.391, 0.563] | 0.409 [0.342, 0.494] | 0.593 | 0.801 | -0.0371 [-0.0491, -0.0243] degC | 0.70 | improvement, improvement |
| `thetao` | intermediate | 0.419 [0.354, 0.504] | 0.187 [0.122, 0.276] | 0.620 | 0.748 | -0.0032 [-0.0051, -0.0015] degC | 0.70 | improvement, improvement |
| `thetao` | deep | 0.382 [0.255, 0.527] | -0.078 [-0.225, 0.111] | 0.477 | 0.626 | 0.0014 [0.0008, 0.0020] degC | 0.80 | improvement, regression |
| `thetao` | full_depth | 0.457 [0.382, 0.552] | 0.372 [0.304, 0.461] | 0.595 | 0.795 | -0.0053 [-0.0071, -0.0034] degC | 0.70 | improvement, improvement |
| `so` | upper | 0.388 [0.321, 0.470] | 0.311 [0.258, 0.378] | 0.435 | 0.668 | 0.0002 [0.0000, 0.0005] psu | 0.61 | improvement, improvement |
| `so` | intermediate | 0.384 [0.302, 0.491] | -0.005 [-0.084, 0.111] | 0.515 | 0.639 | 0.0006 [0.0004, 0.0008] psu | 0.66 | improvement, improvement |
| `so` | deep | 0.458 [0.300, 0.627] | -0.554 [-0.813, -0.216] | 0.385 | 0.537 | 0.0003 [0.0002, 0.0004] psu | 1.00 | improvement, improvement |
| `so` | full_depth | 0.388 [0.318, 0.474] | 0.271 [0.211, 0.347] | 0.438 | 0.666 | 0.0004 [0.0002, 0.0005] psu | 0.62 | improvement, indistinguishable |
| `uo` | upper | 0.454 [0.430, 0.479] | 0.457 [0.430, 0.486] | 0.613 | 0.777 | -0.0002 [-0.0002, -0.0001] m s-1 | 0.66 | improvement, regression |
| `uo` | intermediate | 0.422 [0.400, 0.445] | 0.424 [0.400, 0.452] | 0.538 | 0.776 | 0.0001 [0.0000, 0.0001] m s-1 | 0.65 | improvement, indistinguishable |
| `uo` | deep | 0.176 [0.163, 0.191] | 0.176 [0.163, 0.191] | 0.371 | 0.611 | -0.0001 [-0.0001, -0.0000] m s-1 | 0.46 | improvement, indistinguishable |
| `uo` | full_depth | 0.413 [0.392, 0.437] | 0.416 [0.393, 0.443] | 0.550 | 0.748 | -0.0000 [-0.0001, -0.0000] m s-1 | 0.62 | improvement, improvement |
| `vo` | upper | 0.495 [0.487, 0.503] | 0.496 [0.487, 0.506] | 0.719 | 0.834 | -0.0001 [-0.0001, -0.0000] m s-1 | 0.66 | improvement, regression |
| `vo` | intermediate | 0.473 [0.460, 0.487] | 0.474 [0.460, 0.489] | 0.656 | 0.809 | -0.0001 [-0.0001, -0.0000] m s-1 | 0.64 | improvement, regression |
| `vo` | deep | 0.185 [0.173, 0.198] | 0.185 [0.173, 0.198] | 0.440 | 0.622 | 0.0000 [0.0000, 0.0000] m s-1 | 0.46 | improvement, improvement |
| `vo` | full_depth | 0.447 [0.438, 0.457] | 0.448 [0.437, 0.460] | 0.658 | 0.796 | -0.0000 [-0.0000, -0.0000] m s-1 | 0.62 | improvement, indistinguishable |
| `zos` | surface | 0.325 [0.244, 0.413] | 0.317 [0.242, 0.398] | 0.251 | 0.572 | 0.0031 [0.0027, 0.0035] m | 0.72 | improvement, regression |

## Figures

- `skill-vs-climatology.png`, `skill-vs-damped-persistence.png`, `skill-vs-persistence.png`: skill by depth level (rows) and lead bin or calendar year (columns). Red is better than the reference, blue worse.
- `drift.png`: volume-mean temperature and salinity bias by layer and year, and the warmest surface temperature per step against the truth's.
- `variance.png`: deseasonalized variance ratio and spatial-spread ratio by depth. 1 is right; below 1 is variance collapse, above 1 excess noise.
- `vs-champion.png`: window skill against climatology by variable and layer, candidate beside champion.

Every row behind these is in `scorecard.parquet` (channel and layer scopes; window, year and lead periods).
