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
| sst_max | **fail** | warmest 39.80 degC vs truth 35.55 (limit +2). Worse than the champion (warmest 39.8 vs 34.9) |
| temperature_min | **fail** | coldest -10.97 degC vs truth -2.20 (limit -1); 2.69e-03 of wet area below -2.5 degC on average. Worse than the champion (area below -2.5 degC 0.00269 vs 4.72e-05) |
| salinity_nonnegative | **fail** | freshest -2.912 psu; 1.86e-05 of wet area below 0 on average. Worse than the champion (area below 0 psu 1.86e-05 vs 1.51e-06) |
| no_regression_vs_champion | **fail** | regressed or not finite: skill_vs_climatology uo/upper, skill_vs_climatology uo/intermediate, skill_vs_climatology uo/deep, skill_vs_climatology uo/full_depth, skill_vs_climatology vo/upper, skill_vs_climatology vo/intermediate, bias vo/intermediate, skill_vs_climatology vo/deep, bias vo/deep, skill_vs_climatology vo/full_depth, bias vo/full_depth, skill_vs_climatology thetao/upper, skill_vs_climatology thetao/full_depth, skill_vs_climatology so/upper, skill_vs_climatology so/full_depth, skill_vs_climatology zos/surface |

## Physical plausibility, over the window

| Variable | Max (model / truth) | Min (model / truth) | Unphysical share of wet area | Non-finite share |
|---|---|---|---|---|
| `thetao` | 39.8 / 35.5 | -11 / -2.2 | 0.00269 / 0 | 0 |
| `so` | 61.9 / 42.7 | -2.91 / 0.0108 | 1.86e-05 / 0 | 0 |
| `uo` | 1.94 / 2.03 | -1.54 / -1.56 | 0 / 0 | 0 |
| `vo` | 1.6 / 1.55 | -1.63 / -1.64 | 0 / 0 | 0 |
| `zos` | 2.23 / 1.88 | -2.34 / -2.01 | 0 / 0 | 0 |

## Skill by variable and layer

Skill is 1 − MSE_model / MSE_reference: 1 is perfect, 0 matches the reference, negative is worse. Window values weight each calendar year equally, with a 95% calendar-year block-bootstrap interval. Persistence holds the rollout's initial state fixed, so its skill is meaningful only at short leads. Bias is model minus truth, volume-weighted. A variance ratio below 1 means the rollout keeps less deseasonalized variability than the truth. Verdicts compare window values with the champion's, with a paired calendar-year bootstrap at 99%, the level the gate uses.

| Variable | Layer | Skill vs climatology | Skill vs damped persistence | Skill vs persistence, step 1 | Skill vs persistence, steps 2-6 (to 1 mo) | Bias | Anomaly variance ratio (full rollout) | vs champion (skill, bias) |
|---|---|---|---|---|---|---|---|---|
| `thetao` | upper | -0.196 [-0.592, 0.220] | -0.326 [-0.710, 0.101] | 0.578 | 0.765 | -0.0437 [-0.0649, -0.0231] degC | 0.99 | regression, improvement |
| `thetao` | intermediate | -0.263 [-0.639, 0.125] | -0.769 [-1.221, -0.268] | 0.566 | 0.644 | 0.0053 [0.0036, 0.0068] degC | 1.13 | indistinguishable, indistinguishable |
| `thetao` | deep | -0.533 [-1.175, 0.103] | -1.675 [-2.590, -0.674] | 0.452 | 0.550 | -0.0014 [-0.0023, -0.0005] degC | 1.74 | indistinguishable, indistinguishable |
| `thetao` | full_depth | -0.215 [-0.611, 0.198] | -0.406 [-0.806, 0.039] | 0.576 | 0.752 | -0.0053 [-0.0090, -0.0019] degC | 1.02 | regression, improvement |
| `so` | upper | -0.274 [-0.689, 0.140] | -0.435 [-0.848, -0.006] | 0.463 | 0.640 | -0.0022 [-0.0037, -0.0010] psu | 0.97 | regression, improvement |
| `so` | intermediate | -0.291 [-0.699, 0.164] | -1.105 [-1.634, -0.450] | 0.462 | 0.511 | 0.0017 [0.0011, 0.0023] psu | 1.47 | indistinguishable, improvement |
| `so` | deep | -0.068 [-0.525, 0.392] | -2.062 [-2.967, -0.973] | 0.381 | 0.458 | -0.0000 [-0.0001, -0.0000] psu | 2.17 | indistinguishable, improvement |
| `so` | full_depth | -0.275 [-0.690, 0.144] | -0.519 [-0.955, -0.055] | 0.463 | 0.633 | 0.0002 [0.0001, 0.0003] psu | 1.01 | regression, improvement |
| `uo` | upper | -0.023 [-0.132, 0.091] | -0.017 [-0.131, 0.102] | 0.583 | 0.689 | -0.0002 [-0.0004, -0.0000] m s-1 | 0.62 | regression, indistinguishable |
| `uo` | intermediate | -0.103 [-0.231, 0.024] | -0.098 [-0.230, 0.035] | 0.491 | 0.676 | -0.0001 [-0.0002, -0.0001] m s-1 | 0.61 | regression, indistinguishable |
| `uo` | deep | -0.272 [-0.430, -0.116] | -0.272 [-0.430, -0.116] | 0.354 | 0.572 | -0.0000 [-0.0001, 0.0000] m s-1 | 0.52 | regression, indistinguishable |
| `uo` | full_depth | -0.072 [-0.190, 0.051] | -0.068 [-0.189, 0.060] | 0.519 | 0.666 | -0.0001 [-0.0001, -0.0000] m s-1 | 0.60 | regression, indistinguishable |
| `vo` | upper | -0.023 [-0.121, 0.070] | -0.020 [-0.120, 0.076] | 0.692 | 0.758 | 0.0003 [0.0001, 0.0005] m s-1 | 0.61 | regression, indistinguishable |
| `vo` | intermediate | -0.020 [-0.115, 0.075] | -0.018 [-0.115, 0.078] | 0.624 | 0.724 | -0.0003 [-0.0003, -0.0002] m s-1 | 0.57 | regression, regression |
| `vo` | deep | -0.269 [-0.420, -0.120] | -0.269 [-0.419, -0.120] | 0.454 | 0.590 | 0.0002 [0.0002, 0.0003] m s-1 | 0.53 | regression, regression |
| `vo` | full_depth | -0.055 [-0.159, 0.046] | -0.053 [-0.158, 0.051] | 0.637 | 0.725 | 0.0001 [0.0001, 0.0001] m s-1 | 0.58 | regression, regression |
| `zos` | surface | -1.228 [-2.163, -0.335] | -1.254 [-2.169, -0.362] | 0.236 | 0.561 | 0.0017 [0.0013, 0.0022] m | 1.17 | regression, indistinguishable |

## Figures

- `skill-vs-climatology.png`, `skill-vs-damped-persistence.png`, `skill-vs-persistence.png`: skill by depth level (rows) and lead bin or calendar year (columns). Red is better than the reference, blue worse.
- `drift.png`: volume-mean temperature and salinity bias by layer and year, and the warmest surface temperature per step against the truth's.
- `variance.png`: deseasonalized variance ratio and spatial-spread ratio by depth. 1 is right; below 1 is variance collapse, above 1 excess noise.
- `vs-champion.png`: window skill against climatology by variable and layer, candidate beside champion.

Every row behind these is in `scorecard.parquet` (channel and layer scopes; window, year and lead periods).
