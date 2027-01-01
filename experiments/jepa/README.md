<!--
SPDX-FileCopyrightText: 2026 Samudra Authors

SPDX-License-Identifier: Apache-2.0
-->

# Pure JEPA on the plugin API

This is an experiment record, not intended to merge. It rebuilds the pure JEPA of #1047 from that pull request's
design and its record of runs (`src/samudra/configs/pure_jepa_om4/{README,EXPERIMENTS}.md` on its branch), on today's
`main`. #1047 added a separate `samudra.jepa` package with its own `samudra jepa` command. Here the model is a plugin:
one module, `jepa.py`, that registers a model and an objective. Training and evaluation use the stock
`samudra train` and `samudra eval`. No library code changed. The point is to find out what the library makes hard for a model that doesn't predict
in physical space. Comments in `jepa.py` marked `Library gap:` show where it did.

## The method

A JEPA (joint-embedding predictive architecture) learns dynamics in a representation rather than in the data. In a
**pure** JEPA ocean emulator the free rollout lives only in a learned latent, the only dynamics loss is in that latent,
and physical fields come from a readout that never shapes the representation.

Write $x_t$ for the normalized ocean state at time $t$ (77 fields: `uo`, `vo`, `thetao`, `so` at 19 levels, and
`zos`), $f_t$ for the forcing (`tauuo`, `tauvo`, `hfds`), and $n(\cdot)$ for a per-pixel layer norm over latent
channels, which keeps every latent on the same fixed-norm shell. Four networks take part:

- the **encoder** $E$ maps a state to a latent map, $z_t = n(E(x_t))$, 48 channels at 1°;
- the **teacher** $T$ has the encoder's architecture and is never trained. After each optimizer step it moves toward
  the encoder, $T \leftarrow \tau T + (1-\tau) E$ with $\tau = 0.995$. Its latents of true states, $\hat z_t =
  n(T(x_t))$, are the dynamics targets;
- the **predictor** $P$, a U-Net at 1°, 2° and 4°, advances the latent one five-day step:
  $z_{t+1} = n\big(z_t + s\, H(P(z_{t-1}, z_t, f_{t-1}, f_t, g, c_{t+1}))\big)$, where $g$ is sin and cos of latitude
  and longitude, $c_{t+1}$ is sin and cos of the day of the year of the predicted step, $s = 0.25$, and the 1x1 head
  $H$ starts at zero, so an untrained model predicts a latent that doesn't change;
- the **readout** decoder $D$ maps latents back to fields.

A training sample is two true states and the $K$ states after them. The rollout starts from the encoder's latents of the
two true states and runs freely for $K$ steps, with gradients through every step. The loss is

$$
\mathcal L = \mathcal L_\text{latent} + \mathcal L_\text{readout} + \mathcal L_\text{var} + 0.1\,\mathcal L_\text{cov}.
$$

- $\mathcal L_\text{latent} = \frac{1}{K u}\sum_{k=1}^{K}\big\langle (z_{t+k} - \operatorname{sg}\hat z_{t+k})^2
  \big\rangle$, where $\langle\cdot\rangle$ is the area-weighted mean over ocean cells and channels, $\operatorname{sg}$
  stops the gradient, and $u = \operatorname{mean}_k \langle(\hat z_{t+k} - \hat z_{t+k-1})^2\rangle$ is the teacher's own
  one-step change. Dividing by $u$ is what kept #1047's first stable model (PJ1) from collapsing to a latent that
  doesn't move: such a latent would make an unnormalized loss small.
- $\mathcal L_\text{readout}$ is the configured field loss (`loss: mse`, the wet-cell MSE) of $D(\operatorname{sg}\hat
  z)$ against the true states, on every sixth state. Because the teacher's latents carry no gradient, this loss trains
  the decoder and nothing else.
- $\mathcal L_\text{var}$ and $\mathcal L_\text{cov}$ are VICReg (Bardes et al. 2022) on the online encoder's latents of
  true states at different times: at each ocean pixel each channel's standard deviation across samples must reach 0.3,
  and the channels' covariance is pushed toward diagonal. They keep the representation informative, not only
  predictable.

A forecast encodes the two initial states, advances the latents, and decodes each new latent into fields. The decoded
fields are output only; they never re-enter the model.

## How it maps onto the library

The route is the stock command line with `plugins: [jepa]`. Nothing needed a standalone script.

| Piece | Where it lives | Library seam |
| --- | --- | --- |
| Encoder, teacher, predictor, readout | `JEPANetwork` | Samudra's U-Net (`UNetBackboneConfig`) with its middle block replaced through `unet.middle.block`; ConvNeXt blocks from the same `create_block` for the encoder and decoder |
| The latent free run | `PureJEPA`, an `Emulator` | `start` encodes the history into latents carried in `RolloutState.memory`; `predict` advances them and decodes; `inputs = ("time",)` supplies the calendar |
| Network and emulator | `PureJEPAConfig` | `register_model`; `build_network(spec)` and `build_emulator` |
| Latent loss, readout, VICReg, teacher update | `PureJEPAObjective` | `register_objective`; `loss` reports each term as a declared metric; `after_batch` moves the teacher when `progress.optimizer_stepped` |
| Optimizer, schedule, clipping, curriculum | config | `adamw`, `cosine_with_tail`, `grad_clip`, `steps` |
| Checkpoint selection, eval, forecasts | unchanged | rollout validation, `samudra eval` and `Emulator.forecast` run the latent free run through `start` and `step` without knowing it is one |

Inference fits without any friction. Training fits as a custom objective. Of the three workarounds it needed before
the 0.6 API, one remains (below).

## The arms

Both arms are #1047's network and loss on the official v2026-09 1° OM4 data, with the Python loader, seed 15.

| Arm | Config | Training rollout | In #1047's record (1990s holdout, its own split) |
| --- | --- | --- | --- |
| PJ3 (main) | `configs/pj3.yaml` | 72 steps (one year) | the simplest recipe that fixed PJ1's drift: yearly SST map error 0.16 → 0.23 over seven years; 8-year SST map MAE 0.149 °C |
| PJ1 (ablation) | `configs/pj1.yaml` | 36 steps (half a year) | first stable pure JEPA, but drifts: 0.16 → 0.46; 8-year map 0.258 °C |

The arms differ only in `steps` (`test_jepa.py` checks this). #1047's best model, PJ8L, adds a replay buffer of the
model's own free-run states to PJ3. The plugin API can't express replay (see the gaps), so PJ3 is the main arm. It
scores close to PJ8L in #1047's record (8-year map 0.149 against 0.138 °C).

Shared settings, matched to #1047 where the library allows: a global batch of 4 (`batch_size: 2` per GPU on 2 GPUs);
about 20,000 training windows (7 epochs of the whole split, against #1047's 20 epochs of 1,000 windows); AdamW at 3e-4
with weight decay 1e-4, cosine down to 1e-5; gradient clipping at 1; gradient checkpointing of every rollout step;
bfloat16 on CUDA; no EMA of the weights for evaluation. The checkpoint is chosen on a free run over the validation year,
2013-10 to 2014-10, the year #1047 selected on, scored at 360 days.

### Where it departs from #1047

- **Data.** #1047 trained on anomalies from a seasonal climatology, with statistics fitted on its training years, built
  by a `prepare` step. This plugin trains on the library's normalized fields, with the released means and stds, so the
  encoder also has to represent the seasonal cycle. It uses the bundled preset's split (train 1975-01 to 2013-09,
  validate 2013-10 to 2014-10, evaluate 2014-10 to 2022-12) rather than holding the 1990s out, so its numbers compare
  with Samudra's, not with #1047's tables.
- **Forcing.** #1047's predictor saw the forcing at both input times and at the predicted time. Here it sees the forcing
  at the input times only.
- **Readout loss.** The library's wet-cell MSE, in units of each field's standard deviation, rather than #1047's
  area-weighted MSE in units of each field's typical one-step change.
- **Network.** Samudra's blocks rather than #1047's: ConvNeXt blocks with two full 3x3 convolutions and instance norm,
  rather than depthwise blocks with GroupNorm, and the U-Net's 4° middle is 192 channels wide, not 384. Parameter
  counts and results won't match #1047's bit for bit.
- **Scoring.** #1047's held-out 1990s scorecard and its +1 W/m² heat-response test are not ported. `samudra eval` gives
  the standard eight-year metrics.

## Commands

From the repository root, with `DATA` a local copy of `Samudra/v2026-09/om4_onedeg/` and this directory on the import
path so `plugins: [jepa]` resolves:

```bash
export PYTHONPATH=experiments/jepa
C=experiments/jepa/configs

# Train (2 GPUs for the global batch of 4); PJ1 is the same with pj1.yaml.
uv run torchrun --standalone --nproc_per_node=2 -m samudra.train $C/pj3.yaml \
    --experiment.data_root $DATA

# The eight-year free run from 2014-10, decoded from the latent.
uv run samudra eval $C/eval.yaml --experiment.data_root $DATA \
    --ckpt_path .LOCAL/pure_jepa_pj3/saved_nets/best_validation_ckpt.pt \
    --experiment.name pure_jepa_pj3_eval

# The contract tests (toy sizes, the repository's mock data).
uv run pytest experiments/jepa/test_jepa.py -m "not cuda and not manual"
```

With its whole batch of 4 on one GPU, #1047 needed 45 GB for 36-step rollouts and 85 GB for 72-step rollouts with
replay, hence 2 per GPU here. Each
72-step sample reads 74 states of 80 channels at 1° through the Python loader, which #1047 avoided with a
memory-mapped cache, so expect the loader, not the GPU, to set the pace.

## Library gaps this experiment shows

Updated for the 0.6 API.

Still open:

- **An objective can only roll out through `Emulator.step`, which decodes to fields at every step.** The latent rollout
  calls the network's latent step directly (the same function `predict` uses), so training skips the per-step decode,
  and the objective applies the emulator's precision itself (`with emulator.autocast()`).
- **The trainer's EMA is not a module anyone can run, and the objective can't see it.** A JEPA's teacher is exactly an
  EMA of the encoder, so the network keeps a second EMA copy and updates it by hand.
- **A step's forcing is at the input times only.** #1047's predictor also saw the forcing over the step it predicts.
- **An objective can't ask for a particular window of truth.** Replay (#1047's PJ4 and best model, PJ8L) restarts
  rollouts from the model's own stored states and needs the true states that follow each one. The replay experiment
  (#1142) shows the same gap.
- **A split is one interval, and normalization comes from the released statistics.** There is no way to hold a decade
  out of training, or to train on anomalies from a climatology fitted on the training split, as #1047's `prepare` step
  did.
- **An epoch is every window of the split.** There is no batches-per-epoch setting outside `debug`, so #1047's epochs
  were rescaled by hand.
- **`plugins:` takes an importable module name, not a path.** An experiment directory needs `PYTHONPATH`.
- **Typing: `Emulator.for_data` returns an `Emulator`, and `ObjectiveConfig.build` an objective over any emulator.**
  `build_emulator` narrows with an `isinstance`, and the objective config's `build` needs a `type: ignore[override]`.
  #1185 fixes both.

Resolved by the 0.6 API:

- *`after_batch` ran after every micro-batch and didn't say whether the optimizer stepped.* It now gets
  `progress.optimizer_stepped`, so the teacher moves once per optimizer step and gradient accumulation works (the test
  covers accumulation 1 and 2).
- *Loss terms had nowhere to go.* The objective declares `metric_names`, and the latent, readout and VICReg terms reach
  the logger as `train/batch/<term>`, where `validation_score` could select on them.
- *Grids reached a model as 1-D axes.* The predictor's position features now come from each cell's center in the step's
  geometry (`ctx.geometry.lat`, `.lon`), so they are right on a curved grid; and the loss's area weights come from
  `ctx.geometry.mean` rather than the data source.
- *Every model inherited `BaseModelConfig`'s U-Net settings.* They now live on `SamudraConfig`, so `pure_jepa` no longer
  refuses them; it declares the one it uses (`pad`).
- *The network chose its own precision.* Precision is the emulator's (`model.precision: bf16`).

## Verdict

A pure JEPA fits the Emulator/Objective/Trainer design better than expected. The emulator's memory carries the latent,
so inference, checkpoint selection on free runs, `samudra eval` and forecasts work unchanged. That is the part a
separate package used to own. With the 0.6 API, training fits as a custom objective with one strain left: it reaches
past `Emulator.step` to the network for a rollout that stays in the latent. The teacher update and the loss terms, the
other two strains, now use the library's own seams (`optimizer_stepped` and declared metrics). Two pieces of #1047
still don't fit: replay, because an objective can't ask the loader for the truth that follows a stored state, and
target-time forcing, because steps don't carry it.

