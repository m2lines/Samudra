<!--
SPDX-FileCopyrightText: 2026 Samudra Authors

SPDX-License-Identifier: CC-BY-4.0
-->

# Physically impossible values in IAP's 0.5° temperature and salinity

Samudra's observation pipeline (#955) uses IAP's gridded ocean temperature and salinity as monthly targets. It reads the 0.5° monthly product that IAP publishes in its `CZ16_v0` folders. This report shows the product contains values seawater can't have, and gives the evidence that they are errors in the product. Examples are water at −11 °C and salinity of 55 g/kg. It also shows that IAP's maintained 1° products don't have the worst of them, and sketches what Samudra should do.

This is an experiment record, not code to merge. Discussion is in issue #1053. The scripts are in `scripts/`. Written by Claude Code (Claude Opus 5.5).

## Background

IAP is the Institute of Atmospheric Physics, Chinese Academy of Sciences. Its ocean group (Cheng et al.) maps in-situ profiles onto global monthly grids: Argo floats, CTDs, XBTs and others. Where profiles are sparse, as along coasts, under sea ice and in the deep ocean, the mapped value comes mostly from the method rather than from nearby measurements.

Samudra's copy is `s3://m2lines-pubs/Samudra/v2026-07/obs/argo-iap.zarr`, built by `data/ocean_preprocessing/obs_preprocessing/prepare.py` from IAP's files:

- temperature: `CZ16_v0_IAP_Temperature_0p5_gridded_1month_netcdf/IAP_05_2000m_temperature_year_YYYY_month_MM.nc`
- salinity: `CZ16_v0_IAP_Salinity_0p5_gridded_1month_netcdf/IAP_05_2000m_salinity_year_YYYY_month_MM.nc`

Both come from `http://www.ocean.iap.ac.cn/ftp/cheng/`, on a 0.5° grid with 41 levels from 1 to 2000 m. IAP labels the temperature "Ocean temperature (C)" and the salinity "Absolute Salinity (g/kg)".

`src/samudra/observations/prepare.py` then turns each month into training targets:

- it converts salinity to practical salinity;
- it integrates heat content over 0–700 m and 700–2000 m;
- it interpolates to Samudra's depths;
- it regrids conservatively onto the 1° model grid.

None of these steps checks whether values are physically possible.

## Method

All counts cover 1993–2014 (264 months, 1.65 billion grid values with both temperature and salinity).

- **Temperature check.** Compare each value with the freezing point of seawater at that cell's salinity and pressure, using the TEOS-10 standard (`gsw.t_freezing(SA, p, 0)`). For full-strength seawater at the surface the freezing point is about −1.9 °C. It falls by about 0.75 °C per 1000 dbar of pressure.
- **Salinity check.** Count values above 41, 42.5 and 45 g/kg, by region.

## Results

### Temperature below freezing

| Below freezing by | Values | Share of all values |
| --- | --- | --- |
| 0.1–0.3 °C | 8,836,744 | 0.54% |
| 0.3–1 °C | 2,370,661 | 0.14% |
| 1–3 °C, and more than 3 °C | 112,495 | 0.007% |

The two kinds behave differently, so the report treats them separately.

**Gross errors**, more than 1 °C below freezing:
- They appear in 13,376 of IAP's 167,934 ocean columns in at least one month.
- 97% are in the top 200 m, along coasts, in ice-covered seas and around Antarctica.
- About 2,600 lie at 800–1,600 m, including spots in the western Mediterranean and the Red Sea. For example, IAP has −8.7 °C at 1,600 m off southeast Spain (37°N, 0.5°W) in November 2015, and −6 °C at 800 m in the Red Sea in April 2015. Water at those depths is about 13 °C and above 20 °C.

**Small mismatches**, 0.1–1 °C below freezing:
- They cover the Arctic and the Southern Ocean, in many columns in most months.
- 41,083 columns have only small mismatches in some month.

![Figure 1](https://github.com/user-attachments/assets/c7a9208f-d11b-4865-8ab2-891581102f51)

*Figure 1 (`plot_errors.py`). A, B: in how many months each column has a value more than 1 °C below freezing (A), or only 0.1–1 °C below (B), on a log scale. C: James Bay surface temperature minus the freezing point, June 1994. Water along the coast reads −9 to −10.9 °C next to cells at +1 to +2.6 °C, and the coldest value is −11.4 °C at 5 m. D: the highest absolute salinity in each column of the Laptev Sea, March 2000, reaching 55.0 g/kg by the Lena delta.*

### Salinity far above any sea's

| Region | Values above 41 | above 42.5 | above 45 | Highest |
| --- | --- | --- | --- | --- |
| Persian Gulf | 89 | 1 | 0 | 42.8 |
| Red Sea | 970 | 0 | 0 | 41.9 |
| Mediterranean | 860 | 168 | 26 | 52.8 |
| Arctic, north of 65°N | 346 | 120 | 41 | 55.0 |
| elsewhere | 141 | 53 | 13 | 50.8 |

The Red Sea and Persian Gulf values are plausible: real open water there reaches about 41–42 g/kg, and coastal Gulf water exceeds 45 (ESSD 16, 1703, 2024). The others aren't:

- **Mediterranean:** real water is below about 40 g/kg.
- **Arctic:** river-fed shelf seas are fresher than the open ocean, not saltier.
- **Amazon mouth:** 50.8 g/kg in February 1999. That's one of the freshest places in the ocean.

## Are these errors in the product?

For the gross errors, yes. Six independent lines of evidence support it:

1. **Physics.** Liquid seawater can't stay far below its freezing point. The largest supercooling measured with modern instruments is 0.037 °C, in an Arctic polynya (Skogseth et al. 2009). IAP's values are up to 11 °C below freezing.
2. **IAP's own input QC.** It rejects any profile measurement colder than −2 °C. The IAPv4 paper (Cheng et al. 2024, *ESSD* 16, 3517, Sect. 2.2) lists among gross errors "measurements cooler than −2 °C". So −11 °C can't come from an accepted observation; IAP's mapping produced it.
3. **IAP documents the likely mechanism.** The same paper (Sect. 2.7) says: "in marginal sea areas with complex topography, 1° × 1° × Δz grid boxes … near coasts and islands typically cover both ocean and land areas but are assigned to represent land or ocean only. Thus, the gridded ocean temperature datasets are subjected to errors from inaccurate land–sea attribution." Its introduction says in-situ products "do not fully resolve the polar regions, shallow waters, and regions with complex topography". Its conclusion says "the high latitudes where sea ice occurs are not well sampled and need more attention." The gross errors cluster in exactly those places.
4. **Standard QC limits.** Argo's real-time regional range test rejects Red Sea temperatures below 21.7 °C and Mediterranean temperatures below 10 °C (Coriolis implementation of Argo real-time QC). IAP has −6 °C at 800 m in the Red Sea and −8.7 °C at 1,600 m in the western Mediterranean.
5. **IAP's newer products disagree** (next section). In June 1994, James Bay's coldest value is −11.4 °C in CZ16_v0 0.5°, but −1.4 °C in both IAPv3 1° and IAPv4.2 1°.
6. **Samudra didn't introduce them.**
   - `argo-iap.zarr` matches IAP's NetCDF files value for value (`scripts/check_store_matches_source.py`).
   - Every later step in Samudra averages with non-negative weights, so none can produce a value outside the range of its inputs.
   - The freezing point is close to linear in salinity, so averaging water above freezing gives water above freezing.

For the small mismatches the case is weaker. IAP maps temperature and salinity as separate products. Near the freezing point, a pair that is each within its own uncertainty can still sit a few tenths of a degree below freezing. These may be acceptable noise rather than errors, and this report doesn't claim otherwise.

No published report of these specific cells has turned up in our search.

## IAP's newer products

IAP's server also carries maintained 1° products: IAPv3 (`CZ16_v3_IAP_Temperature_gridded_1month_netcdf`), IAPv4.2 (`IAPv4.2_IAP_Temperature_gridded_1month_netcdf`, 119 levels to 6000 m), and salinity v2.2 (`IAP_Salinity_v2.2_gridded_1month_netcdf`, plus a practical-salinity edition `IAP_Salinity_psu_v2.2_gridded_1month_netcdf`).

| Product, June 1994 | James Bay, coldest | Values below −2.5 °C, global | Coldest, global |
| --- | --- | --- | --- |
| CZ16_v0 0.5° (Samudra's) | −11.38 °C | 897 | −11.38 °C |
| IAPv3 1° | −1.42 °C | 279 | −4.11 °C |
| IAPv4.2 1° | −1.44 °C | 673 | −4.83 °C |

| Product, March 2000 | Laptev Sea, saltiest | Values above 42.5, global | Saltiest, global |
| --- | --- | --- | --- |
| CZ16_v0 0.5° (Samudra's) | 55.0 g/kg | 64 | 55.0 g/kg |
| salinity v2.2 1° | 36.7 g/kg | 2 | 44.2 g/kg |

Salinity v2.2 removes the Laptev Sea error. Both of its values above 42.5 are at the Amazon mouth (1.5–2.5°N, 48°W), where CZ16_v0 also reads 50.8 g/kg in February 1999. A fresh river plume reading as hypersaline in two products suggests a shared problem in IAP's mapping at that coast. The v2.2 absolute-salinity files store `_FillValue` as the bytes `b'999'`, which xarray doesn't decode, so `compare_versions.py` masks 999 by hand.

![Figure 2](https://github.com/user-attachments/assets/a146f423-0251-44f0-9817-022a4e2312a6)

*Figure 2 (`compare_versions.py`). James Bay surface temperature, June 1994, in each of IAP's temperature products. The salinity row (Laptev Sea, March 2000) is in [this comment](https://github.com/m2lines/Samudra/issues/1053#issuecomment-7296716870).*

The newer products remove the James Bay error, but they aren't clean. IAPv4.2 still has 673 values below −2.5 °C in June 1994, as cold as −4.8 °C, mostly at the surface of the East Siberian Sea (70–80°N, 150–180°E). Switching products would shrink the problem but not remove the need for a check.

## Coordinates

| Product | Latitudes | Longitudes |
| --- | --- | --- |
| CZ16_v0 0.5° | −89.5 to 90.0 | 0.5 to 360.0 |
| IAPv4.2 1° | −89.5 to 89.5 (centres) | 0.5 to 359.5 (centres) |
| IAPv3 1° | −89.5 to 89.5 | 1.0 to 360.0 |

On a regular 0.5° grid, cell centres run from −89.75 to 89.75. So CZ16_v0's labels can't be centres; they look like each cell's north and east edges. If Samudra builds source-cell bounds by treating them as centres, every IAP cell sits a quarter cell (about 28 km) north and east of where it belongs. This should be settled before any regeneration. IAPv3's longitudes have the same edge-like pattern.

## Temperature definition

IAPv4's heat-content formula uses "the conservative temperature calculated from in situ temperature" (Cheng et al. 2024, Sect. 2.7). That suggests IAP's gridded temperature is in-situ temperature, not potential temperature, though the paper doesn't say so for the gridded files directly. Samudra's model variable `thetao` is potential temperature. They differ by about 0.08 °C at 1000 m and 0.15 °C at 2000 m (TEOS-10, for 3–4 °C water), so this matters for the 700–2000 m targets.

## What this does to Samudra

- **Training targets.** The prepared IAP months feed the monthly temperature and salinity loss (`monthly_ts`) and the reconstruction loss in `samudra.observations`. These are squared errors, so the gross errors likely dominate what the violations contribute: one cell 6 °C off weighs as much as 900 cells 0.2 °C off. The 1° training archive has 0.6% of its temperature values more than 0.1 °C below freezing, the coldest by 5.1 °C, and 12 salinity values above 42.5.
- **Normalization statistics.** These include the bad values; we haven't measured the shift.
- **Evaluation.** `samudra.metrics` scores OM4 emulators' heat content against `argo-iap.zarr`, and observation-model evaluation uses the prepared targets. A model that is right at these cells is scored as wrong.
- **Unmeasured.** No trained model has been compared on cleaned targets, so the effect on skill is unknown.

## Options

1. **Switch to IAP's maintained products**, IAPv4.2 temperature and salinity v2.2. This removes the worst errors and gives proper cell-centre coordinates. It changes the grid to 1° and the depths to IAPv4's levels, so preparation and its tests need updating.
2. **Mask gross errors at ingest, whichever product we use.** Set to missing any value more than 1 °C below the freezing point, and any salinity outside a regional range. Argo's real-time QC uses such ranges, e.g. at most 41 g/kg in the Red Sea and 40 g/kg in the Mediterranean; a flat 42.5 limit would mask real Persian Gulf water. Masking keeps the existing rules for missing data, so no values are invented.
3. **Decide on the small mismatches.** Leave them, mask them, or raise temperature to the freezing point. Masking at 0.1 °C would remove polar data from many columns in most months.
4. **Settle the coordinate and temperature-definition questions** before regenerating, so the archive is rebuilt once.

## Reproduce

The scripts need `xarray`, `zarr<3`, `s3fs`, `gsw`, `matplotlib` and `cartopy`. By default they read the public OSN store; pass `--store` to use a local copy, which is much faster.

```bash
cd reports/iap-data-errors/scripts
python scan_freezing.py --maps freezing_maps.npz          # table and per-column counts
python plot_errors.py --maps freezing_maps.npz            # Figure 1
python scan_salinity.py                                   # salinity table
python check_store_matches_source.py --netcdf IAP_05_2000m_temperature_year_1994_month_06.nc \
    --variable temp --month 1994-06                       # store equals IAP's file
python compare_versions.py --temperature "..." --salinity "..."   # Figure 2; see its docstring
```

The full scans read all 264 months, about 22 GB. From a local copy on Torch's data transfer node, each scan takes 10–20 minutes.

## Sources

- Cheng, L., et al. (2024). IAPv4 ocean temperature and ocean heat content gridded dataset. *Earth System Science Data* 16, 3517–3546. https://doi.org/10.5194/essd-16-3517-2024
- Li et al. (2023). A global gridded ocean salinity dataset with 0.5° horizontal resolution since 1960 for the upper 2000 m. *Frontiers in Marine Science*. https://doi.org/10.3389/fmars.2023.1108919
- Skogseth, R., Nilsen, F., and Smedsrud, L. H. (2009). Supercooled water in an Arctic polynya: observations and modeling. *Journal of Glaciology* 55(189), 43–52. https://www.cambridge.org/core/services/aop-cambridge-core/content/view/396F0FCB0B58EE1C379CD415DD590BE5/S0022143000200051a.pdf
- Coriolis. Argo data management: implementation of Argo real-time quality controls, v1.1. https://archimer.ifremer.fr/doc/00383/49438/67595.pdf
- The physical and biogeochemical parameters along the coastal waters of Saudi Arabia during field surveys in summer, 2021. *Earth System Science Data* 16, 1703 (2024): "the maximum salinities within the gulf exceed 45 and are found along the Saudi Arabian, Bahraini and Qatari coastal areas." https://doi.org/10.5194/essd-16-1703-2024
- IOC, SCOR and IAPSO (2010). The international thermodynamic equation of seawater – 2010 (TEOS-10). https://www.teos-10.org/
- IAP data server: http://www.ocean.iap.ac.cn/ftp/cheng/
