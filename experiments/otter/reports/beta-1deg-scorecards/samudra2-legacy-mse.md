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
| sst_max | pass | warmest 36.07 degC vs truth 35.55 (limit +2) |
| temperature_min | **fail** | coldest -6.39 degC vs truth -2.20 (limit -1); 2.98e-04 of wet area below -2.5 degC on average. Worse than the champion (area below -2.5 degC 0.000298 vs 4.72e-05) |
| salinity_nonnegative | **fail** | freshest -1.598 psu; 3.43e-06 of wet area below 0 on average. Worse than the champion (area below 0 psu 3.43e-06 vs 1.51e-06) |
| no_regression_vs_champion | **fail** | regressed or not finite: bias uo/intermediate, bias vo/upper, bias vo/intermediate, bias vo/full_depth, bias thetao/deep, bias zos/surface |

## Physical plausibility, over the window

| Variable | Max (model / truth) | Min (model / truth) | Unphysical share of wet area | Non-finite share |
|---|---|---|---|---|
| `thetao` | 36.1 / 35.5 | -6.39 / -2.2 | 0.000298 / 0 | 0 |
| `so` | 42.7 / 42.7 | -1.6 / 0.0108 | 3.43e-06 / 0 | 0 |
| `uo` | 1.83 / 2.03 | -1.54 / -1.56 | 0 / 0 | 0 |
| `vo` | 1.53 / 1.55 | -1.68 / -1.64 | 0 / 0 | 0 |
| `zos` | 1.67 / 1.88 | -2 / -2.01 | 0 / 0 | 0 |

## Skill by variable and layer

Skill is 1 − MSE_model / MSE_reference: 1 is perfect, 0 matches the reference, negative is worse. Window values weight each calendar year equally, with a 95% calendar-year block-bootstrap interval. Persistence holds the rollout's initial state fixed, so its skill is meaningful only at short leads. Bias is model minus truth, volume-weighted. A variance ratio below 1 means the rollout keeps less deseasonalized variability than the truth. Verdicts compare window values with the champion's, with a paired calendar-year bootstrap at 99%, the level the gate uses.

| Variable | Layer | Skill vs climatology | Skill vs damped persistence | Skill vs persistence, step 1 | Skill vs persistence, steps 2-6 (to 1 mo) | Bias | Anomaly variance ratio (full rollout) | vs champion (skill, bias) |
|---|---|---|---|---|---|---|---|---|
| `thetao` | upper | 0.474 [0.397, 0.571] | 0.417 [0.349, 0.503] | 0.611 | 0.810 | -0.0346 [-0.0428, -0.0246] degC | 0.72 | improvement, improvement |
| `thetao` | intermediate | 0.447 [0.389, 0.523] | 0.226 [0.170, 0.304] | 0.628 | 0.740 | 0.0064 [0.0042, 0.0084] degC | 0.69 | improvement, indistinguishable |
| `thetao` | deep | 0.356 [0.221, 0.510] | -0.123 [-0.281, 0.078] | 0.473 | 0.597 | -0.0011 [-0.0015, -0.0007] degC | 0.82 | improvement, regression |
| `thetao` | full_depth | 0.467 [0.393, 0.562] | 0.383 [0.316, 0.472] | 0.612 | 0.802 | -0.0036 [-0.0044, -0.0026] degC | 0.71 | improvement, improvement |
| `so` | upper | 0.383 [0.316, 0.467] | 0.305 [0.252, 0.374] | 0.426 | 0.678 | 0.0006 [-0.0003, 0.0016] psu | 0.62 | improvement, improvement |
| `so` | intermediate | 0.456 [0.395, 0.538] | 0.113 [0.061, 0.192] | 0.531 | 0.629 | 0.0006 [0.0004, 0.0009] psu | 0.61 | improvement, improvement |
| `so` | deep | 0.451 [0.293, 0.621] | -0.573 [-0.830, -0.239] | 0.374 | 0.501 | 0.0001 [0.0000, 0.0001] psu | 1.00 | improvement, improvement |
| `so` | full_depth | 0.396 [0.330, 0.479] | 0.280 [0.224, 0.351] | 0.430 | 0.675 | 0.0003 [0.0001, 0.0006] psu | 0.62 | improvement, indistinguishable |
| `uo` | upper | 0.469 [0.445, 0.497] | 0.472 [0.446, 0.503] | 0.606 | 0.777 | -0.0000 [-0.0001, 0.0000] m s-1 | 0.66 | improvement, indistinguishable |
| `uo` | intermediate | 0.434 [0.413, 0.457] | 0.437 [0.413, 0.463] | 0.534 | 0.764 | -0.0001 [-0.0002, -0.0001] m s-1 | 0.65 | improvement, regression |
| `uo` | deep | 0.160 [0.145, 0.177] | 0.160 [0.145, 0.177] | 0.358 | 0.575 | -0.0000 [-0.0000, 0.0000] m s-1 | 0.45 | improvement, indistinguishable |
| `uo` | full_depth | 0.424 [0.403, 0.449] | 0.427 [0.403, 0.455] | 0.542 | 0.739 | -0.0000 [-0.0001, -0.0000] m s-1 | 0.62 | improvement, indistinguishable |
| `vo` | upper | 0.506 [0.497, 0.517] | 0.507 [0.497, 0.521] | 0.721 | 0.833 | 0.0002 [0.0002, 0.0002] m s-1 | 0.66 | improvement, regression |
| `vo` | intermediate | 0.481 [0.469, 0.494] | 0.482 [0.469, 0.496] | 0.650 | 0.804 | 0.0002 [0.0002, 0.0002] m s-1 | 0.64 | improvement, regression |
| `vo` | deep | 0.170 [0.157, 0.184] | 0.170 [0.157, 0.184] | 0.440 | 0.598 | 0.0000 [0.0000, 0.0000] m s-1 | 0.45 | improvement, improvement |
| `vo` | full_depth | 0.454 [0.444, 0.465] | 0.455 [0.444, 0.468] | 0.658 | 0.791 | 0.0001 [0.0001, 0.0001] m s-1 | 0.61 | improvement, regression |
| `zos` | surface | 0.386 [0.324, 0.459] | 0.379 [0.322, 0.445] | 0.148 | 0.591 | 0.0058 [0.0050, 0.0067] m | 0.73 | improvement, regression |

## Figures

- `skill-vs-climatology.png`, `skill-vs-damped-persistence.png`, `skill-vs-persistence.png`: skill by depth level (rows) and lead bin or calendar year (columns). Red is better than the reference, blue worse.
- `drift.png`: volume-mean temperature and salinity bias by layer and year, and the warmest surface temperature per step against the truth's.
- `variance.png`: deseasonalized variance ratio and spatial-spread ratio by depth. 1 is right; below 1 is variance collapse, above 1 excess noise.
- `vs-champion.png`: window skill against climatology by variable and layer, candidate beside champion.

Every row behind these is in `scorecard.parquet` (channel and layer scopes; window, year and lead periods).
