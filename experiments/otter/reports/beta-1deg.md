<!--
SPDX-FileCopyrightText: 2026 Samudra Authors

SPDX-License-Identifier: CC-BY-4.0
-->

# Otter at 1°: better short-term forecasts, worse long rollouts

We trained the Otter port in this folder (a Swin transformer shaped as a U-Net; see the [README](../README.md)) at
1° on OM4, with the same data and the same base-plus-fine-tune recipe as Samudra 2, and scored both on an 8-year
forecast. These are single-seed results from Empire AI Beta, run on 2026-12-29 and 2026-12-30.

**In short:**

- **Short term, Otter is better.** Its one-step validation loss, over every start date in the validation years, is
  19% lower than Samudra 2's (0.373 against 0.458). In the one 8-year forecast, its temperature and salinity errors
  are about 10% lower at 5 days and at 1 month, and still 4–7% lower over the first year.
- **Long term, Otter is worse.** Its error grows faster with lead time. Over the 8 years it has higher RMSE on all 17
  variable-and-layer rows: 9% for full-depth temperature, 8% for salinity, 16–18% for upper-ocean currents and 31%
  for sea surface height. It is still 10% better than published Samudra 2 on temperature.
- **The long-term loss isn't a drift in the mean.** Both models cool the upper ocean by about 0.06 °C over 8 years.
  Otter's fields keep more of the ocean's variability (anomaly variance ratio 0.89 against 0.70, where 1 is right),
  and RMSE penalizes variability that is out of place more than it penalizes smoothness.
- **Otter's own token grid (patch 3) is clearly worse** than patch 2 on every measure.
- **The choice between the two MSE losses doesn't matter.** Samudra 2 scores within 1–2% with either.

## The question

Can a different network family beat Samudra 2's ConvNeXt U-Net at the same budget? Otter is a recent
atmosphere model that trains in about the compute Samudra trains in. This run asks how its architecture does on the
ocean, with the same data, target and training schedule as Samudra 2, judged by the same scorecard.

## What was compared

Each run trains in two phases: a **base** run of 70 epochs on 8-step rollouts, then a **fine-tune** of 36 epochs on
rollouts that lengthen from 12 to 64 steps (60 days to 320 days), at learning rate 1e-5. The checkpoint kept from
each phase is the one with the lowest 1-year rollout RMSE on the validation years. The kept fine-tuned model then
forecasts 8 years from 2014-10-20, and the forecast is scored.

```mermaid
flowchart LR
    A["Base: 70 epochs,<br/>8-step rollouts"] --> B["Fine-tune: 36 epochs,<br/>12 → 64-step rollouts"]
    B --> C["8-year forecast<br/>from 2014-10-20"]
    C --> D["Scorecard,<br/>2015–2022"]
```

| | Otter, patch 2 | Otter, patch 3 | Samudra 2 (`mse`) | Samudra 2 (`legacy_mse`) |
| --- | --- | --- | --- | --- |
| Network | Swin U-Net, 2 × 2-cell tokens, width 720 | Swin U-Net, 3 × 3-cell tokens, width 512 | ConvNeXt U-Net | ConvNeXt U-Net |
| Parameters, forward FLOPs per step | 80.9 M, 1.37 T | 77.4 M, 0.44 T | 83.9 M, 1.44 T | 83.9 M, 1.44 T |
| Loss | `mse` (mean over wet cells) | `mse` | `mse` | `legacy_mse` (mean over all cells) |
| Optimizer | Muon + AdamW, lr 3e-4, weight decay 0.1, 3-epoch warmup | same | Adam, lr 6e-4 | Adam, lr 6e-4 |
| Precision | bf16 | bf16 | fp32 | fp32 |
| Base + fine-tune time on 4 B200 GPUs | 5.4 h + 12.2 h | 5.8 h + 17.8 h | 4.0 h + 10.8 h | (from an earlier experiment) |

Everything else is shared: OM4 v2026-09 at 1° with the `thermo_dynamic_all` variables, two input states, training on
1975 to September 2013 and validating on October 2013 to October 2014, 4 B200 GPUs, an EMA of the weights with decay
0.999, gradient clipping at 1.0, and the same target: each step predicts the change from the newest input,
scaled per channel by the typical size of a 5-day change (`increments` scaled by `increment_rms`). The batch size is
not shared; see [the next section](#how-otter-and-samudra-2-differ).

The patch-3 arm reproduces Otter's own token grids and depth at a third of the FLOPs. Patch 2 keeps 2 × 2 cells per
token, which matters along coastlines. Both set drop-path to 0, since the trainer couldn't yet run blocks that skip
themselves on several GPUs. Neither uses Otter's date embedding: the data loader used here can't supply the date,
and Samudra 2 has no date input either (the forcing carries the seasonal cycle).

The fourth column is the control from an earlier experiment. The Otter runs used `mse`, while that control used
`legacy_mse`, so Samudra 2 was rerun with `mse` to compare like with like. The third column is that rerun.

## How Otter and Samudra 2 differ

"Samudra 2" and "Otter" each name several models, and the two runs compared here differ in more than the network.
This section lists every difference, so the results can be read in context.

### Which models the names mean

| Name in this report | What it is | Full-depth `thetao` RMSE, 2015–2022 |
| --- | --- | --- |
| **Published Samudra 2** | The checkpoint from Dheeshjith et al. (`samudra2-paper` on OSN), trained on the older `om4_onedeg_v3` store. It takes two states and predicts the next **two** (10 days per call), as full normalized states, not changes. Loss: a variance-weighted MSE whose channel weights adapt during training (`dynamic`, capped at 20). Rollouts of 4 calls (8 steps, 40 days) for 70 epochs, with no fine-tune. | 0.230 |
| **Samudra 2 control** (`legacy_mse`) | The same ConvNeXt U-Net, retrained on OM4 v2026-09 in an earlier experiment with the recipe described below. It takes two states and predicts **one** step's change, scaled per channel (the Δ-norm 2→1 recipe). Its loss averages over every cell, land included. | 0.188 |
| **Samudra 2** (`mse`), the comparison here | That control rerun with `mse`, which averages over wet cells only, as the Otter runs do. | 0.190 |
| **Published Otter** | An atmosphere model trained on ERA5 at 1.5° in 6-hour steps. Width 2304, 16 heads, 1, 4, 1, 4 and 1 Swin blocks over five stages, plus a date embedding. Trained with Muon in fp16 on a latitude-weighted RMSE: one-step first, then rollouts of 4 to 12 steps. | — |
| **Otter, patch 2**, the comparison here | The port in this folder, sized to about Samudra 2's parameters and FLOPs. It takes the Samudra 2 control's data, target and loss, but keeps Otter's optimizer and bf16 precision. | 0.206 |
| **Otter, patch 3** | Otter's own token grids and depth, at width 512. | 0.284 |

The rest of this section compares the two rows marked as the comparison here.

### The networks

Both are U-Nets: they process the ocean at several resolutions, halving the grid on the way down and doubling it on
the way up, with skip connections between matching levels. They differ in what one layer does and in which
resolutions they work at.

| | Otter, patch 2 | Samudra 2 |
| --- | --- | --- |
| Basic layer | Self-attention within windows of tokens, then a SwiGLU feed-forward layer (a Swin block is two of each, the second with its windows shifted by half) | A ConvNeXt-style block: two full 3 × 3 dilated convolutions that double the channels, each followed by BatchNorm and an activation, then a 1 × 1 projection, added back to the block's input |
| Finest grid a layer works on | **2°.** A 2 × 2 strided convolution turns each 2 × 2 patch of 1° cells into a token, and a 2 × 2 transposed convolution and a 3 × 3 convolution map tokens back to cells. Nothing else touches the 1° grid. | **1°.** A full block runs at 1° on the way down and on the way up. |
| Levels and widths | 2° and 4°, width 720 at both | 1°, 2°, 4°, 8° and about 16° at the middle, widths 280, 380, 480, 520 and 520 |
| Blocks | 1 Swin block at 2° down, 4 at 4°, 1 at 2° up: 12 attention layers in all | 1 block per level down and up, plus the middle block: 9 in all |
| Reach of one block | Each attention layer sees a window of 15 × 15 tokens, 30° at 2° and 60° at 4°. The block's second, shifted layer reaches half a window beyond that. | Two 3 × 3 convolutions with dilation 1, 2, 4, 8 and 8 by level: about 5° at 1°, 18° at 2°, 68° at 4°, 264° at 8°, and the whole globe at the middle |
| Knows where it is | Yes: Fourier features of each token's latitude and longitude are added to it | No: a convolution treats every place alike, so location reaches it only through the inputs and land mask |
| Land | Attention skips tokens with no ocean cell | Land cells are filled with 0 and convolved like ocean |
| Poles | Blocks attention between the Arctic and Antarctic rows that a shifted window wraps together | Circular padding in longitude, like Otter |
| Normalization, activation | LayerNorm, SwiGLU (expansion 8/3) | BatchNorm, GELU capped at 10 |
| Dropout | 0.1 after attention and in the feed-forward layers | None |
| Parameters, forward FLOPs per step | 80.9 M, 1.37 T | 83.9 M, 1.44 T |
| Precision | bf16 autocast | fp32 |
| Training time per base epoch on 4 B200 GPUs | 4.6 min | 3.4 min |

Three differences stand out as possible causes of the results:

- **Otter knows where it is; Samudra 2 doesn't.** Position features let Otter learn place-specific behavior, which
  could help one-step forecasts. They could also let errors grow in ways a translation-invariant convolution can't.
- **Otter never works at 1°.** Its finest layers see 2° tokens, while Samudra 2 runs full blocks at 1°. That may
  matter along coasts and for narrow currents, and those are where its errors grow most: upper-ocean currents and
  sea surface height.
- **Dropout.** Otter trains with dropout 0.1 and runs without it, so its long rollouts run a slightly different
  network from the one trained. Samudra 2 has no dropout.

### Training

| | Otter, patch 2 | Samudra 2 |
| --- | --- | --- |
| Base: data, target, loss, rollout length, epochs, checkpoint selection | Same: OM4 v2026-09 at 1°, scaled increments, `mse` over wet cells, 8-step rollouts, 70 epochs, lowest 1-year rollout RMSE | Same |
| Base: samples per update | **16** (4 per GPU × 4 GPUs) | **32** (4 per GPU × 4 GPUs × 2 accumulated batches) |
| Base: updates per epoch | about twice Samudra 2's | — |
| Optimizer | Muon (momentum 0.95) on the 2-D weight matrices (attention, feed-forward and position layers); AdamW (β 0.9, 0.95) on convolutions, norms and biases. Muon's step is scaled so one learning rate serves both. | Adam (β 0.9, 0.999) |
| Weight decay | 0.1, on every parameter | 0 |
| Base learning rate | Peak 3e-4: linear warmup from 3e-5 over 3 epochs, then cosine decay | Peak 6e-4: cosine decay from the first epoch |
| Gradient clipping, EMA | Global norm 1.0, EMA decay 0.999 | Same |
| Fine-tune | 36 epochs from the base run's EMA weights with a fresh optimizer; rollouts lengthening 12, 16, 24, 32, 48, 64 steps every 6 epochs; 32 samples per update (2 per GPU × 4 GPUs × 4 accumulated); constant learning rate 1e-5; EMA decay 0.99 | Same, except the optimizer (Adam, no weight decay) |

The fine-tunes match except for the optimizer. Samudra 2's `cosine_with_tail` schedule runs from 1e-5 to a tail of
1e-5, so it is constant too. The base runs differ in four ways at once: optimizer, weight decay, learning rate
schedule and batch size.

### What to try next

Each of these would remove one difference:

| To test | Change | What it would tell us |
| --- | --- | --- |
| Is the recipe or the network behind the results? | Train Otter with Samudra 2's recipe: Adam, lr 6e-4 with cosine decay, no weight decay, 32 samples per update, fp32 or bf16 | Whether the short-term gain survives without Muon, and whether the long-term loss goes away |
| The same, from the other side | Train Samudra 2 with Otter's recipe: Muon + AdamW, weight decay 0.1, warmup, 16 samples per update, bf16 | Whether the recipe alone gives Samudra 2 the short-term gain |
| Does position knowledge hurt long rollouts? | Otter with `position_scales: 0` | Whether location features trade long-term stability for short-term skill |
| Does working at 1° matter? | The `samudra_swin` arm in this folder: Samudra 2's U-Net with Swin blocks added at 2° and 4° | Whether attention helps when the network also has 1° convolutions |
| Dropout | Otter with `dropout: 0` | Whether the train/eval mismatch adds rollout error |
| Long-horizon selection | Select checkpoints on a longer validation rollout | Whether a better 8-year checkpoint already exists in these runs |

## How it was scored

The scorecard compares the forecast with OM4 over 2015–2022, weighting each calendar year equally. For each variable
it reports, by depth layer (upper, intermediate, deep and full depth):

- **RMSE**, volume-weighted, in physical units.
- **Skill against climatology**: 1 − MSE / MSE of the day-of-year climatology. 1 is perfect, 0 is no better than
  the climatology, and negative is worse.
- **Anomaly variance ratio**: the forecast's variance after removing the seasonal cycle, over the truth's. Below 1
  means the forecast is smoother than the ocean.
- **RMSE by lead time** (5 days, to 1 month, to 3 months, to 1 year) and **by calendar year**.
- A **physical-plausibility gate**: finite values, the warmest and coldest temperatures, and negative salinity.

The 8-year forecast starts from a single date. So for the short term, the one-step validation loss is the better
evidence: it averages over every start date in the validation year. Both models predict the same scaled target with
the same `mse` loss, so their validation losses are directly comparable.

## Results

### Short term: Otter is better

| | Otter, patch 2 | Samudra 2 (`mse`) | Otter, patch 3 |
| --- | --- | --- | --- |
| One-step validation loss, best epoch (base) | **0.373** | 0.454 | — |
| One-step validation loss, best epoch (fine-tune) | **0.373** | 0.458 | 0.482 |
| 1-year rollout RMSE on validation, best (fine-tune) | 0.268 | **0.266** | 0.312 |

The 1-year rollout score is a mean over channels of normalized RMSE, the metric each run selected checkpoints by.

In the 8-year forecast, Otter p2's RMSE relative to Samudra 2 (`mse`) by lead time:

| Lead | `thetao` full depth | `thetao` upper | `so` full depth | `uo` upper | `zos` |
| --- | --- | --- | --- | --- | --- |
| 5 days | −10% | −10% | −12% | −6% | 0% |
| 6 days to 1 month | −10% | −11% | −12% | −3% | −6% |
| 1 to 3 months | −5% | −6% | −9% | +6% | −6% |
| 3 months to 1 year | −4% | −6% | −7% | +7% | −6% |

Otter's advantage is largest in the first month and in temperature and salinity. Its upper-ocean currents fall
behind after the first month.

### Long term: Otter's error grows faster

8-year RMSE, 2015–2022 (lower is better; in brackets, a 95% calendar-year bootstrap interval):

| | Otter, patch 2 | Samudra 2 (`mse`) | Otter vs Samudra 2 | Otter, patch 3 | Samudra 2 (`legacy_mse`) |
| --- | --- | --- | --- | --- | --- |
| `thetao` full depth (°C) | 0.206 [0.176, 0.234] | 0.190 [0.172, 0.205] | +9% | 0.284 | 0.188 |
| `thetao` upper (°C) | 0.497 | 0.456 | +9% | 0.683 | 0.453 |
| `so` full depth (psu) | 0.036 | 0.033 | +8% | 0.048 | 0.033 |
| `uo` upper (m s⁻¹) | 0.041 | 0.035 | +16% | 0.048 | 0.035 |
| `vo` upper (m s⁻¹) | 0.038 | 0.032 | +18% | 0.046 | 0.032 |
| `uo`, `vo` deep | | | about 0% | | |
| `zos` (m) | 0.060 | 0.046 | +31% | 0.084 | 0.044 |

Published Samudra 2 scores 0.230 °C on full-depth `thetao`, so all but patch 3 beat it.

The intervals overlap because the years differ from each other far more than the models do. Pairing the models year
by year removes that. Otter p2's RMSE relative to Samudra 2 (`mse`), by calendar year:

| | 2015 | 2016 | 2017 | 2018 | 2019 | 2020 | 2021 | 2022 | Mean [95%] |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `thetao` full depth | −4% | −3% | 0% | +3% | +7% | +10% | +16% | +22% | +6% [+1, +13] |
| `so` full depth | −7% | −3% | +1% | +3% | +6% | +9% | +15% | +22% | +6% [0, +12] |
| `uo` upper | +8% | +10% | +13% | +15% | +17% | +18% | +21% | +26% | +16% [+12, +20] |
| `zos` | −5% | −1% | +7% | +16% | +28% | +39% | +53% | +69% | +26% [+9, +44] |

Otter starts ahead in temperature, salinity and sea surface height and falls behind steadily, by about 3–4 points a
year for temperature and 10 for sea surface height. The currents are behind from the first year.

Skill against climatology over the 8 years, full depth (`zos`: surface):

| | Otter, patch 2 | Samudra 2 (`mse`) | Otter, patch 3 |
| --- | --- | --- | --- |
| `thetao` | 0.36 | 0.46 | −0.22 |
| `so` | 0.28 | 0.39 | |
| `uo` | 0.25 | 0.41 | |
| `zos` | −0.15 | 0.33 | |

### Why: variability, not drift

A forecast's error can grow because its mean drifts away from the truth's, or because its patterns do. The mean
isn't the difference here. The volume-weighted bias of upper-ocean temperature, by year:

| | 2015 | 2016 | 2017 | 2018 | 2019 | 2020 | 2021 | 2022 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Otter, patch 2 (°C) | 0.000 | −0.006 | −0.023 | −0.036 | −0.046 | −0.056 | −0.063 | −0.067 |
| Samudra 2, `mse` (°C) | −0.007 | −0.016 | −0.029 | −0.034 | −0.042 | −0.051 | −0.055 | −0.062 |

Both cool by about the same amount. What differs is how much variability each keeps. Over the whole forecast, after
removing the seasonal cycle, Otter keeps 89% of the true variance of full-depth temperature and Samudra 2 keeps 70%
(salinity: 88% and 62%; currents: 69% and 62%; sea surface height: 97% and 72%). Otter's spatial spread of
upper-ocean temperature grows slowly to 1% above the truth's, while Samudra 2's stays at the truth's.

So Samudra 2 forecasts a smoother ocean than the real one, and Otter a more realistic amount of variability. Once a
forecast has lost track of where the eddies and fronts are, RMSE favors the smooth one. This is the "double
penalty": a feature in the wrong place is counted wrong twice, where it is and where it should be.

<details>
<summary>A worked example of the double penalty</summary>

Take two grid cells. The truth has a warm anomaly of +1 °C in the first and 0 in the second.

- A sharp forecast puts the anomaly in the wrong cell: 0 and +1. Its errors are −1 and +1, so its MSE is
  (1 + 1) / 2 = 1.
- A smooth forecast spreads it out: +0.5 and +0.5. Its errors are −0.5 and +0.5, so its MSE is
  (0.25 + 0.25) / 2 = 0.25.
- Forecasting no anomaly at all (0 and 0) has errors −1 and 0, an MSE of 0.5.

The sharp forecast has the right variance and the worst score. The smooth one has half the variance and the best.

</details>

This doesn't make Otter's long forecasts good: its skill against climatology is lower, and for sea surface height
it is worse than climatology. Variability in the right amount but in the wrong place is still error. But it does
say that the gap is about where features go, not about a model running warm or cold.

### Physical plausibility

All three fail the plausibility gate, as the earlier Samudra 2 controls did.

| | Otter, patch 2 | Samudra 2 (`mse`) | Otter, patch 3 | Truth |
| --- | --- | --- | --- | --- |
| Warmest surface temperature (°C) | 37.7 (fails) | 36.7 | 39.8 (fails) | 35.6 |
| Coldest temperature (°C) | −7.8 | −8.8 | −11.0 | −2.2 |
| Wet area below −2.5 °C, mean | 0.12% | 0.04% | 0.27% | 0 |
| Wet area below 0 psu, mean | 0.0012% | 0.0003% | 0.0019% | 0 |

Otter is worse at the warm end and has three times Samudra 2's area of water too cold to exist.

### Patch 3

Otter's own token grid, at a third of the FLOPs, is worse than patch 2 on every measure: 37% higher 8-year RMSE,
worse than climatology for temperature, and the most unphysical extremes. It also wasn't cheaper here. Its base run
took 5.8 h against patch 2's 5.4 h, and its fine-tune 17.8 h against 12.2 h, so its FLOPs saving didn't turn into
time on these GPUs.

### The two MSE losses

Samudra 2 trained with `mse` (the mean over wet cells) and with `legacy_mse` (the mean over all cells, land
included) scores within 1–2% on every row, which is inside the run-to-run noise measured earlier (2–3% for
temperature and salinity). The loss difference between the Otter runs and the earlier control explains none of
the gap.

## Caveats

- **One seed each.** The thermodynamic gap at 8 years (6–9%) is two to three times the run-to-run noise we have
  measured, and the year-by-year pairing excludes zero, but a second seed would firm it up.
- **The network isn't the only difference.** Otter trained with its own optimizer (Muon + AdamW, weight decay 0.1),
  half the batch per update in its base run, a warmup and in bf16; Samudra 2 with Adam in fp32. Any of these could
  contribute to both the short-term gain and the long-term loss. [How Otter and Samudra 2
  differ](#how-otter-and-samudra-2-differ) lists them all.
- **The lead-time table comes from one forecast start.** The one-step validation loss, over many starts, supports the
  short-term advantage, but the lead-time numbers beyond one step rest on a single initial state.
- **Checkpoints were selected by 1-year rollout RMSE.** On that metric the two are tied after fine-tuning (0.268
  against 0.266), so selection doesn't favor either. But a model selected on 1-year error isn't optimized for 8.

## What it suggests

- For short-term forecasts, Otter's network and recipe together are better here, by a wide margin: 19% in one-step
  loss. Which of the two is responsible is open.
- The long-term loss looks like a problem of where features go, not of conservation or drift. Things to try:
  longer fine-tuning rollouts, a longer rollout in checkpoint selection, or an ensemble or probabilistic objective,
  which rewards variability placed with the right uncertainty rather than penalizing it twice.
- The table in [What to try next](#what-to-try-next) lists one run per difference. The first two, swapping the
  recipes, would say the most.

## Runs and provenance

Code: branch `experiment/otter-beta-1deg` at 560d9f6c7 for the Otter runs; the Samudra 2 `mse` rerun used
`samudra2-mse-1deg-*-control-661aa661e` (the earlier control's code with `--loss=mse`). All on Empire AI Beta, B200
GPUs; W&B group `otter-1deg`. The scorecards are in [beta-1deg-scorecards/](beta-1deg-scorecards/).

| Run | Base | Fine-tune | Forecast | Score |
| --- | --- | --- | --- | --- |
| Otter, patch 2 | 264850 | 264851 | 264852 | 265986 |
| Otter, patch 3 | 264853 | 264854 | 264855 | 266312 |
| Samudra 2, `mse` | 265591 | 265592 | 266420 | 266436 |

A scoring job exits with an error when the plausibility gate fails, so Slurm lists all three as failed; each wrote
its scorecard. Training used about 70 GPU-hours for Otter p2, 94 for p3 and 59 for the Samudra 2 rerun.
