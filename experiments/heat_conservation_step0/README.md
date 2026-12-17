# Step 0 of the heat-conservation direction: what the stored OM4 data allow

The plan has three stages:

- **Level A:** close the global heat budget inside the model, with `HeatBudgetClosure`.
- **Level C:** a redistribution head that conserves heat and obeys a maximum principle.
- **Data-error term:** for whatever the stored data don't close themselves.

Before training any of these, we checked three things about the 1° v2026-09 OM4 store.

All runs were on Empire AI Beta, on the full record: 4744 steps, 1958–2022.

| Step | Script | Slurm job | Output |
| --- | --- | --- | --- |
| 0c true cell volumes | `partial_volumes.py` (run locally); the same algorithm now ships as `python -m samudra.conservation geometry` | | `vol_onedeg.npz` (not committed) |
| 0a budget decomposition | `conservation_step0.py budget` | 252605 | `cons0_budget.json` (series removed) |
| 0b maximum principle | `conservation_step0.py maxprin`, stride 13 (365 step pairs) | 252606 | `cons0_maxprin.json`; `cons0_flags.npz` kept on Beta |
| flux-area check | `flux_area_check.py` | 252611 | in this README |

`submit_step0.sh` submits the 12-step test (`cons0_test.sh`) and then both checks.

## 0c. True volumes

The store's volume, areacello × ocean_fraction × dz, counts every wet bottom cell at its level's full thickness. That gives 1.476e18 m³, 10.6% more than OM4's native ocean (#973).

To fix this, every native 1/4° wet cell is binned into the 1° cell that contains its centre. Each native cell then contributes area × clip(deptho − top, 0, dz) to each level. This gives 1.3356e18 m³; the native ocean holds 1.3351e18 m³.

The 5728 store-wet cells that receive no native centre hold 0.036% of the volume. They keep the store's volume.

The store/true ratio by level:

| Level | 15 | 16 | 17 | 18 |
| --- | --- | --- | --- | --- |
| Store/true | 1.07 | 1.26 | 1.73 | 3.81 |

## 0a. The stored data close their own heat budget

The budget residual for each step is

    r_t = [H(t) − H(t−1)] − F·Δt

Here H is ρ₀c_p Σ θV, with ρ₀c_p = 1035 × 3992. F is Σ hfds × areacello × ocean_fraction_0. "+geo" adds geothermal heating: hfgeou integrated over the native grid gives 34.2 TW, which is 1.079 ZJ/yr. The flux is taken at t−1 (the starting state's time, which is what the closure layer can see).

| Weighting | Mean residual (ZJ/yr), t−1 + geo | Largest 8-year drift (ZJ) | Lag-1 autocorrelation |
| --- | --- | --- | --- |
| True volumes | **+0.009** | 2.6 | −0.26 |
| Store volumes | −0.46 | 8.2 | −0.23 |
| areacello × dz on wet cells (the earlier diagnostic's) | −0.21 | 18.3 | +0.57 |

With true volumes, the residual is the same in every decade, between −0.1 and +0.08 ZJ/yr.

The residual telescopes: its variance ratio at 8 years is 0.006, against 1 for a random walk. No step is a spike above 5 robust z-scores.

The midpoint flux alignment, the mean of the flux at t−1 and at t, fits best:

- slope 1.001;
- correlation 0.995;
- per-step std 13 ZJ/yr-equivalent, against 30 for the t−1 alignment.

Across 8 years, the jitter adds at most 2.6 ZJ, about 5e-4 °C over the whole ocean.

**The earlier "−10.2 ZJ/yr OM4 residual" was a bug in that diagnostic.** It integrated hfds over areacello × wet, which counts the land part of 35,300 partial coastal cells. Here are the integrals in ZJ/yr:

| Period | Over areacello × wet | Over areacello × ocean_fraction | Partial cells' land part |
| --- | --- | --- | --- |
| Whole record | 12.58 | 1.07 | 11.51 |
| 2014–2022 | 20.57 | 8.68 | 11.88 |

For 2014–2022, 8.68 + 1.08 (geothermal) = 9.76 ZJ/yr, which matches OM4's heat gain of 9.8 ZJ/yr.

The model-error numbers from that diagnostic are unaffected, because they compare the model's heat change with the store's. That includes the constant excess of +7.1 ZJ/yr for EP → snap back.

**Consequence.** With true volumes, the global heat budget has no constant data error. The budget for `HeatBudgetClosure` is therefore the flux plus geothermal heating: offset 1.079 + 0.009 = 1.088 ZJ/yr. The robust-PCA data-error term isn't needed for global heat. What remains is the per-step jitter, which cancels over time, and local mismatches (0b).

Salt is weaker. With true volumes, total salt jumps in the first three steps of 1958 (spin-up) and then wanders with lag-1 0.74. It needs its own look, together with the pending freshwater-flux fix.

## 0b. OM4's next temperatures mostly stay within their neighbours' range

A conserving redistribution head, whose weights are doubly stochastic in volume, can only produce temperatures within the range of a cell's neighbours. The check counts how often OM4 itself steps outside that range.

The thresholds:

- by more than 1e-3 °C;
- after a generous surface allowance (a step's whole surface flux put into the top 100 m).

The stencil is rh cells horizontally and rv levels vertically.

| Stencil (rh, rv) | Share outside, all levels | Surface level, after allowance | Worst level below 300 m | p99 exceedance at 900 m (°C) |
| --- | --- | --- | --- | --- |
| 1, 1 | 1.76% | 1.98% | 0.36% | 0.18 |
| 2, 1 | 0.58% | 0.75% | 0.18% | 0.18 |
| 5, 1 | 0.13% | 0.18% | 0.06% | 0.10 |
| 2, 2 | 0.45% | 0.37% | 0.16% | 0.06 |
| 5, 2 | 0.10% | 0.09% | 0.05% | 0.04 |
| 8, 2 | 0.05% | 0.05% | 0.03% | 0.016 |

A head that reaches about 5 cells and 2 levels in a step agrees with OM4 in 99.9% of cells. That reach would come from substeps of a 1-cell stencil. The remaining cells are what `cons0_flags.npz` maps: candidates for a Huber term rather than a hard constraint.
