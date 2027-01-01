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
| sst_max | **fail** | warmest 37.74 degC vs truth 35.55 (limit +2). Worse than the champion (warmest 37.7 vs 34.9) |
| temperature_min | **fail** | coldest -7.82 degC vs truth -2.20 (limit -1); 1.24e-03 of wet area below -2.5 degC on average. Worse than the champion (area below -2.5 degC 0.00124 vs 4.72e-05) |
| salinity_nonnegative | **fail** | freshest -1.984 psu; 1.23e-05 of wet area below 0 on average. Worse than the champion (area below 0 psu 1.23e-05 vs 1.51e-06) |
| no_regression_vs_champion | **fail** | regressed or not finite: bias uo/upper, bias uo/intermediate, bias uo/full_depth, bias vo/intermediate, bias vo/full_depth, bias zos/surface |

## Physical plausibility, over the window

| Variable | Max (model / truth) | Min (model / truth) | Unphysical share of wet area | Non-finite share |
|---|---|---|---|---|
| `thetao` | 37.7 / 35.5 | -7.82 / -2.2 | 0.00124 / 0 | 0 |
| `so` | 43.1 / 42.7 | -1.98 / 0.0108 | 1.23e-05 / 0 | 0 |
| `uo` | 2.06 / 2.03 | -1.52 / -1.56 | 0 / 0 | 0 |
| `vo` | 1.46 / 1.55 | -1.68 / -1.64 | 0 / 0 | 0 |
| `zos` | 1.61 / 1.88 | -2.15 / -2.01 | 0 / 0 | 0 |

## Skill by variable and layer

Skill is 1 − MSE_model / MSE_reference: 1 is perfect, 0 matches the reference, negative is worse. Window values weight each calendar year equally, with a 95% calendar-year block-bootstrap interval. Persistence holds the rollout's initial state fixed, so its skill is meaningful only at short leads. Bias is model minus truth, volume-weighted. A variance ratio below 1 means the rollout keeps less deseasonalized variability than the truth. Verdicts compare window values with the champion's, with a paired calendar-year bootstrap at 99%, the level the gate uses.

| Variable | Layer | Skill vs climatology | Skill vs damped persistence | Skill vs persistence, step 1 | Skill vs persistence, steps 2-6 (to 1 mo) | Bias | Anomaly variance ratio (full rollout) | vs champion (skill, bias) |
|---|---|---|---|---|---|---|---|---|
| `thetao` | upper | 0.366 [0.217, 0.535] | 0.297 [0.159, 0.465] | 0.669 | 0.843 | -0.0370 [-0.0529, -0.0200] degC | 0.90 | improvement, improvement |
| `thetao` | intermediate | 0.329 [0.207, 0.463] | 0.060 [-0.075, 0.216] | 0.701 | 0.765 | -0.0045 [-0.0083, -0.0011] degC | 0.86 | improvement, indistinguishable |
| `thetao` | deep | 0.244 [-0.010, 0.502] | -0.319 [-0.662, 0.068] | 0.626 | 0.681 | 0.0006 [0.0004, 0.0009] degC | 1.10 | indistinguishable, indistinguishable |
| `thetao` | full_depth | 0.357 [0.212, 0.523] | 0.256 [0.114, 0.426] | 0.671 | 0.834 | -0.0061 [-0.0092, -0.0029] degC | 0.89 | improvement, improvement |
| `so` | upper | 0.276 [0.117, 0.447] | 0.184 [0.036, 0.349] | 0.565 | 0.743 | -0.0022 [-0.0030, -0.0013] psu | 0.87 | indistinguishable, improvement |
| `so` | intermediate | 0.321 [0.178, 0.485] | -0.107 [-0.274, 0.101] | 0.617 | 0.662 | 0.0003 [0.0002, 0.0004] psu | 0.98 | improvement, improvement |
| `so` | deep | 0.371 [0.125, 0.622] | -0.805 [-1.270, -0.233] | 0.584 | 0.614 | 0.0001 [0.0000, 0.0001] psu | 1.41 | improvement, improvement |
| `so` | full_depth | 0.284 [0.130, 0.454] | 0.146 [-0.008, 0.321] | 0.566 | 0.739 | -0.0002 [-0.0002, -0.0001] psu | 0.88 | improvement, improvement |
| `uo` | upper | 0.261 [0.195, 0.333] | 0.264 [0.195, 0.341] | 0.662 | 0.789 | -0.0005 [-0.0007, -0.0004] m s-1 | 0.73 | improvement, regression |
| `uo` | intermediate | 0.250 [0.184, 0.319] | 0.253 [0.184, 0.326] | 0.621 | 0.785 | -0.0003 [-0.0003, -0.0002] m s-1 | 0.72 | improvement, regression |
| `uo` | deep | 0.163 [0.125, 0.205] | 0.163 [0.125, 0.205] | 0.488 | 0.682 | -0.0001 [-0.0001, -0.0000] m s-1 | 0.54 | improvement, indistinguishable |
| `uo` | full_depth | 0.247 [0.184, 0.315] | 0.250 [0.185, 0.321] | 0.619 | 0.770 | -0.0002 [-0.0002, -0.0001] m s-1 | 0.69 | improvement, regression |
| `vo` | upper | 0.296 [0.256, 0.338] | 0.298 [0.256, 0.342] | 0.769 | 0.840 | 0.0000 [-0.0000, 0.0000] m s-1 | 0.70 | improvement, indistinguishable |
| `vo` | intermediate | 0.323 [0.288, 0.362] | 0.324 [0.288, 0.364] | 0.744 | 0.826 | -0.0001 [-0.0001, -0.0000] m s-1 | 0.67 | improvement, regression |
| `vo` | deep | 0.175 [0.148, 0.204] | 0.175 [0.148, 0.204] | 0.594 | 0.696 | -0.0001 [-0.0001, -0.0000] m s-1 | 0.55 | improvement, indistinguishable |
| `vo` | full_depth | 0.287 [0.250, 0.326] | 0.289 [0.250, 0.330] | 0.734 | 0.815 | -0.0001 [-0.0001, -0.0000] m s-1 | 0.66 | improvement, regression |
| `zos` | surface | -0.154 [-0.544, 0.234] | -0.167 [-0.552, 0.214] | 0.249 | 0.622 | 0.0023 [0.0018, 0.0028] m | 0.97 | indistinguishable, regression |

## Figures

- `skill-vs-climatology.png`, `skill-vs-damped-persistence.png`, `skill-vs-persistence.png`: skill by depth level (rows) and lead bin or calendar year (columns). Red is better than the reference, blue worse.
- `drift.png`: volume-mean temperature and salinity bias by layer and year, and the warmest surface temperature per step against the truth's.
- `variance.png`: deseasonalized variance ratio and spatial-spread ratio by depth. 1 is right; below 1 is variance collapse, above 1 excess noise.
- `vs-champion.png`: window skill against climatology by variable and layer, candidate beside champion.

Every row behind these is in `scorecard.parquet` (channel and layer scopes; window, year and lead periods).
