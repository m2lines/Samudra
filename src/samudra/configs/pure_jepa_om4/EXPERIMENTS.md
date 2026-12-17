<!--
SPDX-FileCopyrightText: 2026 Samudra Authors

SPDX-License-Identifier: CC-BY-4.0
-->

# Pure JEPA experiments (1-degree OM4), 2026-10-18 .. 2026-11-02

Handoff record for the pure-JEPA line of work. The goal: find out whether a
**pure** JEPA (dynamics only in the latent, loss only in latent space, decoder
trained on detached latents) can emulate the 1-degree ocean stably, and iterate
architectures until one is stable and competitive with Samudra.

All runs are seed 15, 20 epochs, 2 GPUs, same data split, and scored with the
same held-out 1990–1997 scorecard (`samudra jepa evaluate`, `scorecard.yaml`) unless
noted. The runs were made with a set of standalone campaign scripts, not with
this package. `samudra.jepa` is a clean port of the pure-JEPA path of those
scripts; see [What was not ported](#what-was-not-ported).

This record ends on 2026-11-02. The campaign scorecard also holds later runs
(PJ4ND, PJ10, PJ10R, PJ10H) that are not written up here.

## Provenance

Everything below was run on NYU Torch. Paths in this document are relative to
two directories that are not public (ask the author of this pull request for access):

* `<campaign>`: the campaign directory `jepa/campaigns/jepa_native1deg_2026-10-18`
  in the author's scratch space. It holds the scripts (`scripts/`), run configs
  (`configs/<RUN>_s15.json`), checkpoints (`results/<RUN>_s15/best.pt`), the
  recorded scorecard (`results/scorecard.json`) and the prepared cache (`cache/`).
  Sibling campaign directories are written `<campaigns>/<name>`.
* `<om4_1deg>/OM4.zarr`: the 1-degree OM4 store the runs used, created
  2025-11-26 with conservative regridding and no spatial filter.

## Setup

* **Data**: OM4 1 degree (`<om4_1deg>/OM4.zarr`). 77 anomaly
  fields (uo, vo, thetao, so at 19 levels + zos) from a 73-pentad training climatology, divided by the
  channel's training std; forcing = tauuo, tauvo, hfds anomalies. Cache: `<campaign>/cache`
  (same format as `samudra jepa prepare`, so it can be reused directly).
* **Split** (`data.yaml`): train 1975-01-03 .. 2013-10-05 minus 1989-09-15 .. 1999-04-18 (2129 frames);
  checkpoint selection on a free run over 2013-10-10 .. 2014-10-05 (mean decoded field error at 40/90/180/360 d);
  holdout 1990-01-13 .. 1997-12-29 (582 frames).
* **Scorecard metrics** (lower is better unless noted):
  * *8-yr map*: SST mean-map MAE [°C] over the holdout free run. Climatology scores 0.157 here, so a
    model relaxing to climatology looks good: **do not headline it alone**.
  * *SST 40 d / 1 yr*: 4-degree pooled SST RMSE [°C] over 28 quarterly starts 1990-01 .. 1996-10.
  * *yr1 → yr7*: yearly SST mean-map MAE of the free run (drift).
  * *heat trend*: total ocean heat content trend [ZJ/yr], truth −1.08.
  * *placement*: Σ over depth bands (0–650, 650–2000, 2000+ m) of |model − truth| heat trend [ZJ/yr].
  * *var SST/uv/zos*: year-7 within-year variance ratio model/truth on 4-degree pooled means (1 = right).
  * *+1 W/m² response*: share of the extra heat (+97.4 ZJ by 2022-12-24) that appears in the decoded
    ocean in a 2014-10-20 .. 2022-12-24 free run with hfds + 1 W/m² on every wet cell (`scorecard.yaml: response`).

Validation of the port. `samudra jepa evaluate` on the campaign checkpoints of PJ8L, PJ4 and PJ9R
reproduces the recorded scorecard. This was first checked on 2026-11-02 and again on 2026-11-28, after the
package was moved onto the then-current `main` (187a0c0f): the 8-yr and yearly SST maps, every short-lead
metric and the selection score agree to 6 decimals, and the heat trend, heat placement and salt placement to
1e-7. The +1 W/m² response of PJ9R is 33.5 ZJ against the recorded 33.4 ZJ (expected 97.7 vs 97.4 ZJ, from
the spherical-area difference noted under [What was not ported](#what-was-not-ported)). The cache preparation
was checked on 2026-11-28 by recomputing five of the 77 fields (thetao_0, so_10, uo_3, vo_18, zos) and two
forcings (hfds, tauuo) from the OM4 store: anomalies and climatologies are bit-identical to the campaign
cache, and the split, calendar, masks and geometry are equal.

## Reference rows

| model | 8-yr map | SST 40 d | SST 1 yr | yr1 → yr7 | heat trend | placement | var SST / uv / zos |
| --- | --- | --- | --- | --- | --- | --- | --- |
| climatology | 0.157 | 0.542 | 0.563 | 0.24 → 0.26 | −0.35 | — | 0 |
| persistence | 0.415 | 0.495 | 0.699 | — | — | — | — |
| held-out Samudra (v2 recipe, same split) | 0.217 | — | 0.512 | — | +7.3 | — | — |
| N1 (grid-state 1° JEPA, conservative fluxes) | 0.142 | 0.228 | 0.304 | 0.14 → 0.22 | −1.71 | 3.38 | 0.84 / 0.69 / 0.46 |
| N1NJ (N1 without JEPA loss) | 0.141 | 0.228 | 0.306 | 0.13 → 0.22 | −1.71 | 0.71 | 0.79 / 0.69 / 0.45 |

N1-family models carry the grid fields in the state and conserve heat exactly (trend −1.71 is set by the
forcing + training-period residual). They are not pure JEPAs; they are here as the bar to beat.
N1NJ ≈ N1 shows the JEPA latent loss adds nothing to a grid-state model at 1 degree.

## Pure JEPA runs

| run | change | 8-yr map | SST 40 d | SST 1 yr | yr1 → yr7 | heat trend | placement | var SST / uv / zos | verdict |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| N1PJ | first pure JEPA: unnormalized smooth-L1 latent loss, VICReg on predicted latents | 2588 | 0.53 | 1.40 | diverged | — | — | — | **failed** (best epoch 1) |
| **PJ1** | round-1 fixes (see below), 36-step BPTT | 0.258 | 0.269 | 0.346 | 0.16 → 0.46 | +2.84 | 10.99 | 0.59 / 0.25 / 0.24 | first stable; drifts |
| PJ2 | PJ1 with 128 channels, encoder 192×2 | — | — | — | — | — | — | — | = PJ1 at epoch 8, cancelled |
| **PJ3** | PJ1 + 72-step (1-yr) BPTT | 0.149 | 0.259 | 0.333 | 0.16 → 0.23 | −5.29 | 5.98 | 0.72 / 0.29 / 0.22 | drift fixed |
| **PJ4** | PJ1 + replay (cap 1 yr) | 0.150 | 0.257 | 0.331 | 0.15 → 0.23 | −2.89 | 3.73 | 0.72 / 0.31 / 0.32 | drift fixed, cheaper |
| PJ4X | PJ4 + train on 2014-10 .. 2022-12 too | 0.146 | 0.256 | 0.321 | 0.15 → 0.22 | −7.93 | 7.40 | 0.72 / 0.33 / 0.33 | small SST gain, heat worse |
| PJ5 | PJ4 + layer heat/salt loss 1.0 (frozen decoder) | 1.148 | 0.426 | 0.587 | 0.34 → 2.02 | +7.80 | 27.75 | 0.31 / 0.27 / 0.14 | **failed**: latent collapse |
| PJ6 | PJ3 + replay + layer heat/salt 1.0 | 0.782 | 0.486 | 0.709 | 0.40 → 1.22 | +4.70 | 6.22 | 0.11 / 0.17 / 0.07 | **failed**: latent collapse |
| PJ7 | PJ5 + stochastic latent (8 AR(1) noise ch, 2 members, CRPS) | 0.660 | 1.717 | 2.140 | 0.68 → 1.07 | −5.49 | 8.90 | 21 / 11 / 28 | **failed**: far too noisy |
| PJ7B | PJ7 + learnable noise gain (init 0.1) | 0.623 | 1.850 | 2.013 | 0.77 → 1.15 | −2.38 | 1.84 | 17 / 7 / 11 | **failed**; line closed |
| PJ8 | 72-step BPTT + replay cap 1 yr | 0.153 | 0.262 | 0.341 | 0.16 → 0.25 | −0.54 | 1.56 | 0.80 / 0.31 / 0.33 | good |
| **PJ8L** | 72-step BPTT + replay cap 2 yr | **0.138** | 0.261 | 0.335 | 0.16 → 0.21 | −1.06 | **1.47** | 0.73 / 0.32 / 0.36 | **best overall** |
| PJ9 | PJ1 + per-step heat-budget loss 0.1 + heat response 0.1 | — | — | — | — | — | — | — | latent collapsed (spread 0.44 → 0.16); not scored |
| **PJ9R** | PJ1 + heat response 0.1 only | 0.225 | 0.271 | 0.344 | 0.16 → 0.39 | +4.35 | 10.77 | 0.58 / 0.26 / 0.24 | right heat gain, PJ1 drift |

Flow decoders (post hoc, frozen JEPA; one sample, 1990s):

| run | base | 8-yr map | SST 1 yr | var SST / uv / zos | note |
| --- | --- | --- | --- | --- | --- |
| PJ1F | PJ1, flow trained at lead 0 on true frames | 0.264 | 0.368 | 0.65 / 0.46 / 0.35 | learns reconstruction residual only |
| PJ1FL | PJ1, lead-aware flow on PJ1's own free-run states | 0.252 | 0.386 | 0.78 / 0.51 / 0.60 | more variability, small skill cost |
| PJ3FL | PJ3, lead-aware | 0.149 | 0.373 | 0.88 / 0.65 / 0.68 | |
| PJ4FL | PJ4, lead-aware | 0.143 | 0.371 | 0.89 / 0.61 / 0.74 | best variability of any pure JEPA |

### What each round fixed

* **N1PJ → PJ1** (diagnosis in `<campaign>/scripts/diag_pure.py`): N1PJ had (1) temporal collapse — teacher latent
  spread 0.051 → 0.0125 because an unnormalized loss rewards a static latent; (2) lossy encoding —
  decoding the true latent was worse than persistence; (3) latent norm blow-up past ~16 steps. PJ1 fixes:
  per-pixel channel layer norm on all latents (`model.latent_norm`), latent MSE normalized by the teacher's
  one-step change (`loss.latent_metric: normalized_mse`), VICReg on the online encoder of true frames
  (`loss.vicreg_std_target: 0.3`), a bigger readout decoder (192×4). These are the package defaults.
* **Drift** (PJ1 yearly map 0.16 → 0.46): fixed equally by 1-year BPTT (PJ3) and replay (PJ4); combining
  them with a 2-year replay cap (PJ8L) is best on the 8-yr map and on heat placement.
* **Heat losses through the frozen decoder at weight 1.0** (PJ5, PJ6) collapse the latent (temporal std
  0.54 → 0.2) and ruin the model. The per-step heat-budget term (PJ9) also collapses it, even at 0.1.
  The forcing-perturbation heat-response term (PJ9R) is ~free for the latent.
* **Stochastic latent** (PJ7, PJ7B): CRPS training over-disperses (spread/error ~1.7–1.8) and the mean
  path collapses when noise is zeroed (PJ7Z, the zero-noise variant of PJ7: 8-yr map 1.07, variability 0.04). Use a deterministic latent +
  flow decoder for variability instead.

## Other findings

* **Century stability** (2 cycles of 1975–2022 forcing, ~96 yr from truth; `<campaign>/scripts/long_stability.py`):
  every pure JEPA tested stays bounded for 95 years; grid-state N1 and N1SNC (a stochastic N1 with one-year
  replay and without exact heat/salt conservation) blow up after year ~50.
  Years 30+ SST map error: PJ8L 0.326, PJ3 0.451, PJ4 0.600, PJ1 1.013 (climatology 0.292).
  So pure JEPAs are stable but settle into a slightly wrong climate.
* **Selection does not rank long-run quality**: PJ3's selection score is worse than PJ1's, but its
  multi-year drift is far smaller. Always run the free-run scorecard.
* **Heat response** (`<campaigns>/heat_response_2026-10-20/`, +1 W/m² everywhere, 2014-10-20 .. 2022-12-24; expected
  +97.4 ZJ): N1 97.4 (100 %, exact by construction), PJ1 7.3 (7.5 %), PJ4 3.2 (3.3 %), PJ3 2.3 (2.3 %),
  PJ8L 0.6 (0.6 %), PJ9R 33.4 (34 %); Samudra v2 ~6.4 ZJ (separate pipeline, `v2_response.py`).
  Learned models largely ignore the surface heat signal; longer-horizon training makes the response
  smaller (PJ8L's right 1990s heat trend is climatology-following, not forced). PJ9R learns the
  from-truth per-step gain (0.167 vs 0.163 ZJ/step expected) but the response leaks after the 6-month
  training window (cumulative share after year 1 → 8: 84, 65, 54, 49, 46, 42, 39, 36 %), and hfds × 1.1
  gives 166 % (it learned the area-mean response, not local integration).
* **Global heat drift is bookkeeping, not skill** (`<campaign>/scripts/budget_test.py`): pinning the total decoded
  heat to the surface budget fixes the trend (−1.70) but changes SST skill by < 0.002 °C. The remaining
  heat error is vertical/meridional placement (mid-depth −2.3 vs −0.4 ZJ/yr for PJ4).
* **2014–2022 vs published Samudra v2** (`<campaigns>/figure_sets/pj3_pj4_vs_v2_eval2014_2022`): SST mean-map MAE
  v2 0.288 / PJ4 0.266 / PJ3 0.226; all three miss the 0–700 m warming; pure JEPAs are too smooth
  (surface EKE ratio 0.35–0.43 vs v2 0.62) — the flow decoders fix most of that (0.63–0.69).
  In one free run over 1975–2022, PJ8L tracks OM4 upper heat at 65–75 % through 2013, then flat 2013–22.
* **Replay helps short range only a little**: 2-yr forecasts from 24 OM4 starts 2015–2020,
  PJ4 vs PJ1 SST −4 / −3 / −6 % at 90 d / 1 yr / 2 yr; the large gains appear after year 2.
* **Readout floor**: decoding the *true* latent keeps ~70–85 % of within-year variance; about 2/3 of the
  floor error is sub-4-degree, but deep T, mid/deep S and SSH large-scale structure are under-encoded in the
  latent itself, which a better decoder cannot fix (`<campaign>/scripts/diag_floor.py`).

## Open problems and next steps

1. **Heat response without losing PJ8L's drift control**: PJ9R recipe on the PJ8L base (72-step BPTT +
   2-yr replay + `loss.heat_response`), and spatially varying dF so the model learns local integration.
2. **Heat placement / budget**: a low-dimensional conserved "ledger" of heat/salt per level × latitude band
   carried next to the latent, with transports predicted from detached latent features and a readout
   projection (design: `<campaign>/LEDGER_DESIGN_2026-10-20.md`; its first step L0, an evaluation-only
   check that shifts the total heat onto the surface-flux budget, is done).
3. **Variability**: lead-aware flow decoder on PJ8L (not yet run); Gulf Stream EKE still below v2 and deep
   EKE too uniform.
4. **Seeds**: every number above is seed 15; seed noise is unmeasured for the pure JEPAs (on the 4-degree
   JEPAs it was about ±0.12 on the map metric).
5. Never-run configs: PJ5H / PJ6H (layer heat/salt at weight 0.1 instead of 1.0), PJ9S (heat terms 1.0).

## What was not ported

The package keeps the pure-JEPA path only. Left in the campaign scripts:

* grid-state N1 models (anchor head, conservative face fluxes, learned loss weights) and their tables;
* stochastic-latent training (noise channels, members, CRPS) — PJ7/PJ7B, a closed line;
* the per-step heat-budget loss (PJ9) — needs the training-period global heat residual table and collapsed
  the latent;
* the flow decoders (`<campaign>/scripts/train_flowdec.py`, `eval_flowdec.py`), century runs (`long_stability.py`),
  budget/floor diagnostics, and the 2014–22 figure sets.

Small numerical differences from the campaign: physics losses use spherical cell areas
(R² Δλ² cos φ) instead of the OM4 geometry table (< 0.3 % different), and the campaign checkpoints carry
extra unused heads (5.59 M parameters) that the package model does not have.

The training loop differs from the campaign's in three places, so a run retrained with the package will not
repeat a campaign run bit for bit:

* The optimizer holds the trainable parameters only. On more than one GPU the campaign scripts also applied
  weight decay (1e-4) to the EMA teacher, because gradient averaging gave it a zero gradient. The recorded
  runs used two GPUs, so their teachers had it.
* The random stream of the heat-response perturbations is seeded per epoch, so a resumed run draws what the
  uninterrupted run would; the campaign scripts reseeded it from the start on every resumption. Epoch 1 is unchanged.
* A resumed run must keep `epochs`. The campaign scripts accepted a change, but the restored cosine schedule
  kept its old period and the learning rate rose again.

## Reproduce

```bash
# with the campaign cache no prepare step is needed
DATA="--data.data_location <om4_1deg>/OM4.zarr --data.cache_dir <campaign>/cache"
torchrun --standalone --nproc_per_node 2 -m samudra.jepa train pure_jepa_om4/pj8l.yaml $DATA --output_dir runs
samudra jepa evaluate pure_jepa_om4/scorecard.yaml $DATA --checkpoints '{"PJ8L": "runs/PJ8L/best.pt"}' --output runs/scorecard.json
```

Runs need ~26 GB per GPU on two GPUs (PJ1) to ~45 GB (72-step); `docs/torch.md` covers Slurm on Torch.
The package's training loop has only been smoke-tested: no run in the tables above was retrained with it.
