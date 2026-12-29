<!--
SPDX-FileCopyrightText: 2026 Samudra Authors

SPDX-License-Identifier: CC-BY-4.0
-->

# Can an LSTM beat Samudra 2? A pre-registration

*Draft for review, 2026-12-22. Written by Claude Code (Claude Opus 5.5). This is an experiment record on
`experiment/lstm-vs-samudra2`, not intended to merge. It stacks on the unmerged scorecard (#991, #997), so every arm
is scored by the same code. This copy, on `experiment/lstm-registries`, runs the same arms through Samudra's type
registries (#1126, #1127, #1128): each question's code is a plugin, and every arm is a config (see Code).*

## The question

**Can a recurrent network score better on our 8-year metrics than Samudra 2, and than the residual models?**
We fix the metrics, the baselines and the rule for a win here, before any results.

A recurrent network, such as an LSTM, carries a *hidden state* from one step to the next. Samudra 2 sees only its
two newest input states. The question splits in two, and we test the halves separately:

- **Q1, memory.** Does adding a hidden state to a Samudra U-Net improve its 8-year rollout? The architecture stays the
  same; only the memory changes.

  Why memory could help at all: the physics is Markovian, so a model that saw the *full* ocean state would need
  only the newest one. That is why the base recipe takes 2 inputs and predicts 1. But Samudra sees a reduced
  state: 1° averages of 5 variables on 19 levels, with no sea ice, no sub-grid eddies and no state finer than a
  5-day mean. The dynamics of a reduced state aren't Markovian. The Mori–Zwanzig formalism shows that the
  unresolved part acts as a memory term. A hidden state is one way to learn that term. Q1 asks whether it is
  worth learning at the 1° scale.
- **Q2, backbone.** Can a modern LSTM-family network replace the ConvNeXt U-Net outright?

## What the literature says

Two reviews informed this design: one on modern LSTMs and spatiotemporal forecasting, one on NeuralHydrology. The
points that shaped it:

- **No one has used an xLSTM, Vision-LSTM or minLSTM backbone for a global weather, climate or ocean emulator.**
  This would be new.
- **Recurrent models lose on gridded weather benchmarks.** In OpenSTL (NeurIPS 2023), the best WeatherBench models
  have no recurrence. At 5.625°, temperature MSE is 1.105 for SimVPv2, against 1.251 for the best recurrent model
  and 1.521 for ConvLSTM, at about 17x the FLOPs. This prior is against Q2.
- **The closest precedent is DLWP-HPX** (Karlbauer et al., JAMES 2024). It is a U-Net with a ConvGRU at each decoder
  level, and the GRU was "the final significant improvement" to its skill. But it resets the state to zero every
  24 h to keep it from exploding. No one has shown a recurrent state that stays stable over a 598-step free run.
  This is Q1's main risk, and its main novelty.
- **NeuralHydrology's LSTMs** don't run free over their own predictions. Each prediction re-warms the network over
  a year of observed forcing, starting from zero state. That trick can't rebuild deep-ocean memory, so we can't
  copy it. Some of their lessons do transfer, and we use them:
  - pooled training conditioned on static inputs;
  - a per-cell variance-normalized loss, which Samudra 2's loss already resembles;
  - seed ensembles;
  - mixing true and predicted inputs during training, with a flag marking which is which;
  - slow memory carried in one state and handed to a faster model (their multi-timescale and handoff LSTMs).
- **Memory is learned only within the training rollout.** The library already supports recurrent emulators:
  `RolloutState.memory`, and the `RecurrentEmulator` demo in `tests/test_extending_demos.py`. The `Rollout`
  objective starts each training sample's memory from `start()`, so a network trained on 4-step rollouts learns
  about 20 days of memory at most. To learn seasonal or longer memory, training needs long rollouts, such as the
  12→64-step fine-tune ladder from #1007, or stored states with a burn-in period (as in R2D2).

## Code

Each question has one module, a *plugin*: it defines networks and registers the
model type that composes them, so the stock `samudra train` runs every arm.

| Plugin | Network | Model type | Arms |
| --- | --- | --- | --- |
| (none) | the control's U-Net | `samudra` | `control` |
| `memory.py` (Q1) | `UNetWithMemory`: the control's U-Net with memory cells at its skip merges | `unet_memory` | `mem`, `reset` |
| `backbone.py` (Q2) | `LatentLSTM`: an encoder, a forcing encoder, an LSTM processor and a decoder | `latent_lstm` | `latent`, `markov`, `anchored` |
| `samudra_latent.py` (Q2b) | `RolledUNet`: the control's U-Net split into encoder and decoder, with a processor | `rolled_unet` | `rolled`, `markov` (`rolled_markov.yaml`) |

`backbone.py` also registers the anchored arm's objective, `consistent_rollout`.

A network is a plain module that computes one call. It takes the memory the
last call returned, or `None` to start fresh, and returns its output and new
memory. No plugin defines an emulator. Every arm runs the same one,
`common.Recurrent`, which `common.RecurrentConfig` builds around the model's
network: each model type only overrides `build_network`. The arms of a question
differ only in their model's fields, such as `carry`, whether memory carries
from call to call.

An arm is a config: a stage file (`configs/train.yaml` for base training,
`configs/finetune.yaml` for the fine-tune) and a model file,
`configs/models/ARM.yaml`. The stage files list the plugins, so the
experiment's directory goes on the import path:

```bash
PYTHONPATH=experiments/lstm-vs-samudra2 samudra train \
    experiments/lstm-vs-samudra2/configs/finetune.yaml \
    --model=@experiments/lstm-vs-samudra2/configs/models/mem.yaml \
    --model.init_from=CONTROL/saved_nets/ema_ckpt.pt --experiment.name=NAME ...
```

Arms whose latent carries across the rollout also take an objective file,
`configs/objectives/checkpointed.yaml` (or `anchored.yaml` for the anchored arm).
`arms.sh` holds that table for the launchers: `launch.sh` (Q1 fine-tunes from the control), `launch_scratch.sh` (Q1 base and fine-tune), `launch_q2.sh` (Q2 and, with `SCRIPT=samudra_latent.py`, Q2b) and `smoke.sh`.

A memory arm starts from the control's weights through `model.init_from`,
because they lack its cells. The control fine-tunes the stock way
(`resume_ckpt_path` with `finetune: true`).

`forecast.py` runs any trained arm from its run's saved `config.yaml`, which
records the model type, its fields and the plugin that registered it
(`plugin_sources`). With `--state-stats`, the model's `observe` logs its state.
`launch_forecast.sh` submits forecasts on Beta.

Tests follow the same line. `test_common.py` checks the carry contract once,
with a stub network, and that each plugin's model builds its network inside
`common.Recurrent`; each plugin's tests check only its network's properties,
and train and forecast one arm end to end on the mock data. Checkpoints keep
the layout they had before the plugins (`network.samudra.*`, `network.cells.*`
and so on), but every run above was trained at the commits its result records,
on `experiment/lstm-vs-samudra2`; that branch remains their record.

## Baselines

All at 1°, on OM4 v2026-09, scored the same way. Retraining is noted where needed.

| Baseline | Source |
| --- | --- |
| Samudra 2 (paper) | `m2lines-pubs/Samudra/models/samudra2-paper/onedeg/`; rollout and scorecard already published |
| Residual 2→2 (Yuan) | #998; rollout to be located |
| Residual 2→1 + FT (fine-tuned, EP→snap back) | Beta fine-tunes; rollout to be located |

## Arms

**Q1, memory.** We put recurrent state into the residual 2→1 recipe (2 input states, 1 predicted change per call)
and compare it with the same recipe without memory, trained by the same code on the same data.

| Arm | What it is | What it isolates |
| --- | --- | --- |
| Q1-control | The recipe as is | |
| Q1-mem | A min-gated ConvGRU at each decoder stage of the U-Net (DLWP-HPX style), carried through the whole rollout with no reset. State lives only at the coarse levels: at 1/8 resolution it's 64x cheaper than at full. | Memory |
| Q1-reset | Q1-mem's network, with its state reset every call | Extra parameters without memory. Q1-mem has to beat this too. |

Q1-mem and Q1-reset train with the long-rollout ladder from #1007. Otherwise the memory can't span more than the
training window.

Each arm trains in two stages, as the control did: a base run (70 epochs of 8-call rollouts, `configs/train.yaml`),
then the long-rollout fine-tune (`configs/finetune.yaml`) from its own base weights. The primary comparison trains
the memory arms this way, with memory from the start. A secondary comparison adds the memory cells late: it
fine-tunes each arm from the control's base weights, which is cheaper but lets the network learn its features
without memory first.

**Q2, backbone.** Each arm is matched in parameter count and GPU-hours with Samudra 2.

| Arm | What it is |
| --- | --- |
| Q2-xlstm | An xLSTM-UNet: Vision-LSTM blocks (mLSTM scanning over space in four directions, wrapping longitude and masking land) replace the ConvNeXt blocks. The mLSTM state also carries across time steps. |
| Q2-convlstm | A classic recurrent forecaster: stacked min-gated ConvLSTMs (MinConvLSTM, 2025) over a downsampled grid, with a decoder. |

pLSTM, a natively 2-D LSTM, is a stretch goal and is left out of this round.

**Fairness rules for every arm:**
- At evaluation, an arm starts from the same two true states that Samudra 2 gets, plus the forcing. A longer
  warm-up on true data would hand the recurrent arms information Samudra 2 never sees; if we try it, it is a
  separately labelled secondary result.
- Same data for every arm: OM4 v2026-09 as it is today. We don't wait for the fix to the forcing leak (future
  states leaking into the forcings) or the other open data fixes. If a fix lands, it applies to every arm and
  control alike, and we retrain the ones we compare.
- Same splits as the paper: train 1975-01-03 to 2013-10-05, validate to 2014-10-05, test rollout 2014-10-20 to
  2022-12-24 (598 steps).
- Same tuning budget for each new arm: a learning-rate sweep of 3 short runs. The baselines are already tuned.
- One seed per arm. If a win's margin is inside the bootstrap interval, we run a second seed before calling it.

## Metrics, fixed in advance

**Primary: the 8-year free run (2015–2022)**, scored by:

1. **The scorecard** (#991 with #997): skill against climatology and damped persistence for 17 rows (temperature,
   salinity, u and v in 4 layers each, plus sea surface height), bias, the anomaly variance ratio, and the gate on
   physical bounds. Each row compares with each baseline, paired by calendar year.
2. **Heat-content trend** against OM4 for 0–700 m, 700–2000 m and full depth (ZJ/yr), as on slide 4.
3. **Temporal temperature variance by depth**: pattern correlation and amplitude ratio against OM4, as on slide 5.
4. **Against observations** (`samudra.metrics`): SST against OISST, velocity and eddy kinetic energy against DUACS,
   and heat content against ARGO-IAP.

**Secondary:** the 200-year drift test with repeated 1990–1999 forcing (slide 6), for arms that are stable over 8
years. The 2-month scorecard (#1089) is included if it's implemented by then.

**What counts as a win.** An arm *outperforms* a baseline if all of these hold:

- **(a) Gate:** it passes every gate check the baseline passes.
- **(b) Skill:** across the 17 rows and the two references, it has more paired-interval wins than losses.
- **(c) Heat content:** its trend error is no larger than the baseline's for 0–700 m and for full depth.
- **(d) Stability:** it is stable for all 8 years.

Every number is reported, not just the verdict.

## Predictions, written before the results

- Q1-mem beats Q1-control on intermediate and deep skill against damped persistence, and on the variance ratio,
  where Samudra 2 is weakest. The biggest risk is the state blowing up after a few years, as DLWP-HPX's would without
  its daily reset.
- Q1-reset will roughly match Q1-control. If Q1-mem's gains also show up in Q1-reset, they come from parameters,
  not memory.
- Both Q2 arms lose on upper-ocean skill (the OpenSTL prior). Q2-xlstm comes closer than Q2-convlstm, because its
  spatial scans give global context in each step.

## Steps

1. **Code.** The emulator classes, plus a long-rollout or burn-in training option if needed. Library changes go in a
   mergeable feature PR. Checks run on the laptop.
2. **Preflight.** A one-epoch, 1-GPU debug run of each arm at 1° on Beta, to measure memory and time per epoch. From
   that, a GPU-hour estimate for approval.
3. **Training**, with approval, Q1 first. Q1 is the cleaner question, and it decides how much memory matters before
   we spend on Q2.
4. **Scoring and report** in `reports/`, on the experiment PR.

## Decisions from review

- **Base recipe for Q1:** residual 2→1. Physics is Markovian, so 2 in and 1 out is the principled design. Memory is
  then tested as an explicit addition, not smuggled in through a longer input window.
- **Data fixes:** we start now, on today's data; see the fairness rules.
- **Scorecard:** it stays unmerged for now. Experiment branches stack on #991 and #997.
- **Training route:** the memory arms train with memory from the start (base run, then fine-tune). That answers the
  modeling question. Adding memory to the control's trained weights is a secondary result.
