<!--
SPDX-FileCopyrightText: 2026 Samudra Authors

SPDX-License-Identifier: CC-BY-4.0
-->

# A conditional diffusion Samudra

Samudra forecasts the ocean deterministically: from one state it predicts one next state. This experiment turns
Samudra into a generative model. The network becomes a *denoiser* of the next step's increment, and at every
forecast step the emulator draws an increment by running a short sampling loop, then adds it to the state. The model
is new and deliberately simple. It is one standalone script, `diffusion.py`, written on Samudra's plugin API, and it
changes nothing in `samudra`. Its design draws on lessons from #895, a much larger diffusion campaign
(latent diffusion, observations, replay, decoders), but it ports none of that code. This is an experiment record, not
intended to merge.

It has two aims. One is to show how a researcher writes a generative emulator on today's `main`, including the case
where the procedure at inference (an iterative sampler) differs from the one in training (one denoising call). The
other is to find out exactly what the library makes hard. The script marks each such place with a `# Library gap:`
comment, and [the list below](#library-gaps-this-experiment-shows) collects them.

## The method

### What is generated: the scaled increment

Both arms use the Δ-norm 2→1 setup. The model sees two input states, $x_{t-1}$ and $x_t$, normalized per channel,
plus the forcing, and predicts one five-day step. It doesn't predict the state $x_{t+1}$ itself. Instead it predicts
the increment in units of each channel's typical one-step change $q_c$ (the increment RMS, from
`OM4_increment_rms.zarr`):

$$
y = \frac{x_{t+1} - x_t}{q}, \qquad x_{t+1} = x_t + q \odot y .
$$

`model.target: {type: increments, scale: increment_rms}` sets this up for both arms. The diffusion model generates
$y$ conditioned on $c = (x_{t-1}, x_t, f_t)$. Its clean training target is `target.encode(history, label)`, which is
$y$ for the true next state. By construction every channel of $y$ has an RMS near 1, so the data's standard
deviation is $\sigma_\text{data} = 1$. EDM needs that number, and the Δ-norm scaling supplies it for every channel,
from surface velocity to deep salinity, with no per-channel tuning.

### EDM preconditioning

The model is EDM (Karras et al. 2022). A noisy sample is $x = y + \sigma n$, with $n \sim \mathcal N(0, I)$. The
denoiser $D$ estimates $y$ from $x$, the noise level $\sigma$ and the conditioning. It wraps the network $F$:

$$
D(x; \sigma, c) = c_\text{skip}(\sigma)\, x + c_\text{out}(\sigma)\, F\big(c_\text{in}(\sigma)\, x,\ c_\text{noise}(\sigma),\ c\big),
$$

$$
c_\text{skip} = \frac{\sigma_\text{data}^2}{\sigma^2 + \sigma_\text{data}^2}, \quad
c_\text{out} = \frac{\sigma\,\sigma_\text{data}}{\sqrt{\sigma^2 + \sigma_\text{data}^2}}, \quad
c_\text{in} = \frac{1}{\sqrt{\sigma^2 + \sigma_\text{data}^2}}, \quad
c_\text{noise} = \tfrac14 \ln \sigma .
$$

These coefficients give $F$ an input and a training target of unit variance at every noise level. At $\sigma = 0$,
$c_\text{skip} = 1$ and $c_\text{out} = 0$, so $D$ returns its input exactly. A test checks this with `torch.equal`.

**Why EDM, not v-prediction.** The two are close relatives. v-prediction is EDM's preconditioning written in a
variance-preserving parameterization. EDM was the better fit here for three reasons:

- It parameterizes by $\sigma$ directly. Its sampler is an ODE in $\sigma$, with a published schedule and a
  second-order (Heun) solver that is accurate in 10–20 steps. With v-prediction we would also have to choose a
  discretization of the noise schedule and a solver.
- With $\sigma_\text{data} = 1$ from the Δ-norm scaling, every coefficient above is fixed. There is no schedule to
  tune.
- #895 used EDM preconditioning and Heun sampling, so its lessons about step counts and calibration carry over.

### The loss

Noise levels in training are log-normal, $\ln \sigma \sim \mathcal N(P_\text{mean}, P_\text{std}^2)$ with EDM's
$P_\text{mean} = -1.2$ and $P_\text{std} = 1.2$. EDM weights the squared error by
$\lambda(\sigma) = 1 / c_\text{out}^2$:

$$
\mathcal L = \mathbb E_{\sigma, y, n}\ \lambda(\sigma)\, \big\| D(y + \sigma n; \sigma, c) - y \big\|^2
= \mathbb E\ \Big\| F(\cdot) - \frac{y - c_\text{skip}\, x}{c_\text{out}} \Big\|^2 .
$$

The second form follows by substituting $D$. It has unit weight, so the objective passes $F$ and the *effective
target* $(y - c_\text{skip} x) / c_\text{out}$ to the configured loss. With `loss: mse`, the library's per-channel
MSE over wet cells, that is EDM's loss over ocean only. Land cells of $x$ and $y$ are zero.

Training is one denoising call per sample, at a single random $\sigma$. It never runs the sampler, so a training step
costs one network call, as the control's does (plus the activation recompute). That is the main difference from
#895, which trained through its sampler with a CRPS loss: 210–240 denoiser calls per example
([physical-state plan](https://github.com/m2lines/Samudra/blob/codex/diffusion-interior-beta/docs/experiments/diffusion-interior-beta/physical-state-diffusion-plan.md)).

### The denoiser: Samudra's U-Net

$F$ is the stock Samudra network, built from the same `unet:` config as the control, with two changes:

- **The noisy increment is an input.** The U-Net's input stacks the history, $c_\text{in} x$ and the forcing by
  channel. That adds 77 input channels at 1° (`build_network` gets `prog_channels + out_channels`).
- **The noise level enters every norm.** $c_\text{noise}$ is embedded as EDM's networks do it, with sinusoidal
  features and a two-layer MLP (width 64). Each of the U-Net's 18 InstanceNorms is then followed by a per-channel
  scale and shift from that embedding, $y = (1 + \gamma) \odot \mathrm{norm}(h) + \beta$ with
  $[\gamma, \beta] = W e + b$. This is EDM's adaptive normalization. $W$ and $b$ start at zero.

Noise-level conditioning has to reach deep layers. An input channel holding $\sigma$ enters only once, at full
resolution. The norms see it at every scale, down to the 11 × 22 middle block. The model refuses batch norm, which
would mix samples at different noise levels in training and average over noise levels at evaluation. InstanceNorm
normalizes each sample by itself. At 1° the denoiser has 87.44 M parameters and the control 83.84 M: the extra
input channels add about 1.7 M and the conditioning about 1.9 M.

### The sampler, inside `predict`

At inference the emulator's `predict` integrates EDM's probability-flow ODE,
$\frac{dx}{d\sigma} = \frac{x - D(x; \sigma, c)}{\sigma}$, from $\sigma_\text{max} = 80$ down to 0. It uses
$N$ = `sampling_steps` noise levels on Karras's schedule,

$$
\sigma_i = \Big(\sigma_\text{max}^{1/\rho} + \tfrac{i}{N-1}\big(\sigma_\text{min}^{1/\rho} - \sigma_\text{max}^{1/\rho}\big)\Big)^{\rho},
\quad i = 0, \dots, N-1, \qquad \sigma_N = 0,
$$

with $\sigma_\text{min} = 0.002$ and $\rho = 7$. It starts from $x_0 = \sigma_0 n$ and takes Heun steps (EDM's
Algorithm 1):

$$
d_i = \frac{x_i - D(x_i; \sigma_i)}{\sigma_i}, \quad \tilde x = x_i + (\sigma_{i+1} - \sigma_i)\, d_i, \quad
x_{i+1} = x_i + (\sigma_{i+1} - \sigma_i)\,\frac{d_i + d'_i}{2}, \quad d'_i = \frac{\tilde x - D(\tilde x; \sigma_{i+1})}{\sigma_{i+1}},
$$

except on the last step to $\sigma_N = 0$, which is the Euler step alone. $N$ levels cost $2N - 1$ denoiser calls:
35 at the default 18, and 15 at 8. The sampler is deterministic given $n$. All randomness is in the initial noise.
The tests compare two Heun steps with a hand computation, exactly.

`step` then adds $q \odot x_N$ to $x_t$ through the target, as it does for any emulator. Each rollout step draws
fresh noise, and each trajectory feeds back its own samples. Nothing feeds back an ensemble mean. `forecast`,
rollout validation and `samudra eval` all call `step`, so they all sample, with no change to them.

**Land.** The initial noise is zeroed on land, and $D$ zeroes land in its output. Every update to a land cell is
then zero, so the denoiser never sees noise on land. Land in the prediction is the newest input's land value, as for
the control. A test checks both this and that changing the noise on land changes nothing.

**Randomness.** Noise comes from torch's random state. Training seeds it from `experiment.rand_seed`, and the library
seeds its own rollouts (validation, `samudra eval`) and restores the state afterwards. The ensemble script seeds it
with `--seed` before its rollout, which makes an evaluation's members reproducible.

**Activation checkpointing.** The U-Net's own checkpointing (`checkpointing: all`) recomputes single blocks in the
backward pass, after the call's noise level has been unset. So the diffusion model refuses it, and
`checkpoint_unet` recomputes each whole U-Net call instead, with the embedding as an input.

## Lessons from #895, and how this design uses them

#895 ([PR](https://github.com/m2lines/Samudra/pull/895), branch `codex/diffusion-interior-beta`) is a long diffusion
campaign. Its reports are under
[docs/experiments/diffusion-interior-beta/](https://github.com/m2lines/Samudra/tree/codex/diffusion-interior-beta/docs/experiments/diffusion-interior-beta).
Five findings shaped this experiment.

1. **Predicting a residual kept rollouts finite. Predicting the state directly did not.** At matched training
   counts, the residual package scored 1.22 at day 30 and 1.79 at day 365 (climatology-normalized blended RMSE). The
   direct model scored 1.47 at day 30 and 64,472 at day 365, with SST errors of 88,000 °C. The residual package also
   had a latent bound, so the comparison doesn't isolate residual prediction
   ([matched early report](https://github.com/m2lines/Samudra/blob/codex/diffusion-interior-beta/docs/experiments/diffusion-interior-beta/scratch-replay-early-paired.md)).
   *Here:* both arms generate the scaled increment, never the state.
2. **More sampling steps make samples smoother and ensembles narrower, and don't always improve the score.** Going
   from 16 to 128 Heun steps barely moved the ensemble-mean RMSE (SST 1.242 → 1.241 °C). It cut SST spread from 0.55
   to 0.36 °C and made the fair CRPS 6.4% worse. 32 steps captured most of the solver's improvement
   ([grain diagnostics](https://github.com/m2lines/Samudra/blob/codex/diffusion-interior-beta/docs/experiments/diffusion-interior-beta/grain-diagnostics.md)).
   *Here:* the default is EDM's 18 levels. The cheaper arm samples the same checkpoint with 8, and a 32-level
   evaluation checks convergence. The ensemble scores report CRPS and spread, not only RMSE. #895 trained through its
   sampler, so a different step count at inference was a different model. This experiment trains only the
   denoiser, and the sampler is an ODE solver for it, so changing the step count at inference is legitimate here.
3. **The ensembles were underdispersed.** The final report says underdispersion persists. Early validation
   spread/RMSE was 0.91 for SST and 0.87 for SSH, with 74% and 78% coverage of nominal 90% intervals
   ([final report](https://github.com/m2lines/Samudra/blob/codex/diffusion-interior-beta/docs/experiments/diffusion-interior-beta/scratch-replay-final.md),
   [matched early report](https://github.com/m2lines/Samudra/blob/codex/diffusion-interior-beta/docs/experiments/diffusion-interior-beta/scratch-replay-early-paired.md)).
   *Here:* the ensemble evaluation reports a spread/skill ratio per variable. The deterministic ODE sampler is the
   simplest choice. If this model is underdispersed too, EDM's stochastic sampler (Algorithm 2, with "churn") is the
   first knob to add.
4. **Rollouts diverged over a year even when day 30 was good, and drifting conditioning was implicated.**
   Short-horizon consistency losses optimized well but left annual error growing about 42-fold
   ([timestep results](https://github.com/m2lines/Samudra/blob/codex/diffusion-interior-beta/docs/experiments/diffusion-interior-beta/timestep-results.md)).
   Frozen-checkpoint probes showed the denoiser making an almost-correct day-365 SST field worse (0.43 → 1.00 °C RMSE)
   when it was conditioned on the drifted latent, and better (0.23 °C) with the initial one
   ([coastal and latent diagnostics](https://github.com/m2lines/Samudra/blob/codex/diffusion-interior-beta/docs/experiments/diffusion-interior-beta/coastal-decoder-results.md)).
   *Here:* there is no latent. The denoiser is conditioned on normalized physical states, the same inputs the
   control reads. Checkpoints are selected by a one-year rollout, and the eight-year `samudra eval` is part of the
   protocol.
5. **Filling land didn't fix the coast.** Filling land with the nearest wet values before the first convolution
   barely helped (same coastal report). *Here:* land stays zero in the history and in the noisy increment, as in the
   stock model.

## The arms

Both arms use the samudra_om4 preset's data and U-Net. The data is 1° OM4 v2026-09 with two input states and one
five-day output per call (`configs/data.yaml`). The network is the ConvNeXt U-Net with widths 280, 380, 480 and 520,
InstanceNorm, and bfloat16 (`configs/unet.yaml`). Both train for 70 epochs at batch size 4, one step per sample, at
a learning rate of 6e-4 with cosine decay, with an EMA of the weights (0.999). Data loads through the Python loader,
since the Rust loader rejects the derived `hfds_anomalies`.

| Arm | Train config | Model | Objective | Calls per forecast step |
| --- | --- | --- | --- | --- |
| Control | `configs/train_control.yaml` | `type: samudra` (`configs/models/control.yaml`) | wet-cell MSE on the scaled increment | 1 |
| Diffusion | `configs/train_diffusion.yaml` | `type: samudra_diffusion` (`configs/models/diffusion.yaml`) | EDM denoising, through wet-cell MSE | 35 (18 levels) |
| Diffusion, 8 levels | (the diffusion checkpoint) | `--model.sampling_steps=8` | — | 15 |

The control trains one step per sample, like the diffusion arm, so the two differ by the generative head and not by
rollout training. A multi-step control would be a stronger baseline, and a separate question. The third row isn't
trained. It is the diffusion checkpoint sampled with fewer levels.

**Validation cost.** Both stock validations call `step`, so for the diffusion arm they run the whole sampler. Each
epoch's one-step validation is about 19 batches × 35 calls, and the one-year rollout validation is 72 × 35 = 2,520
calls at batch 1. That is of the same order as the epoch's training, about 700 batches of one call each plus the
backward pass. These are call counts, not measured times. The `denoising_validation` callback adds the
denoising loss at $\sigma \in \{0.1, 1, 10\}$, at one call per level and batch. It is a cheap view of what training
optimizes, but the checkpoint can't select by it (see the gaps).

## Running it

The diffusion types are a plugin. `configs/train_diffusion.yaml` and `configs/eval.yaml` list it under `plugins:`, so
run with this directory on the import path. `DATA` is a local copy of `s3://m2lines-pubs/Samudra/v2026-09/om4_onedeg/`,
with `OM4_increment_rms.zarr` (see `docs/data.md` for `rclone`).

```bash
cd experiments/diffusion
export PYTHONPATH=$PWD
DATA=/path/to/om4_onedeg

# Train each arm.
samudra train configs/train_control.yaml --experiment.data_root=$DATA
samudra train configs/train_diffusion.yaml --experiment.data_root=$DATA

# Score each as an ensemble through the validation year (2013-10 to 2014-10): 72 five-day calls.
# Writes ensemble_scores_m<M>.csv to the eval's output directory.
python diffusion.py configs/eval.yaml --experiment.data_root=$DATA --members 1 --steps 72 \
  --experiment.name=diffusion-control-eval --ckpt_path=.LOCAL/diffusion-control/saved_nets/ema_ckpt.pt
for LEVELS in 18 8 32; do  # 32 checks that 18 has converged
  python diffusion.py configs/eval.yaml --experiment.data_root=$DATA --members 8 --steps 72 \
    --experiment.name=diffusion-edm-eval-n$LEVELS --model=@configs/models/diffusion.yaml \
    --model.sampling_steps=$LEVELS --ckpt_path=.LOCAL/diffusion-edm/saved_nets/ema_ckpt.pt
done

# The eight-year rollout from 2014-10 (about 600 calls) samples one trajectory, as for any model.
samudra eval configs/eval.yaml --experiment.data_root=$DATA \
  --experiment.name=diffusion-control-8yr --ckpt_path=.LOCAL/diffusion-control/saved_nets/ema_ckpt.pt
samudra eval configs/eval.yaml --experiment.data_root=$DATA --model=@configs/models/diffusion.yaml \
  --experiment.name=diffusion-edm-8yr --ckpt_path=.LOCAL/diffusion-edm/saved_nets/ema_ckpt.pt
```

Both arms are scored from the latest EMA weights (`ema_ckpt.pt`). The best checkpoint the trainer saves is chosen by
one sampled trajectory's rollout RMSE, which is a noisy score for a generative model.

`diffusion.py` reports, per variable (averaged over its levels) and over every lead, in normalized units and
area-weighted over ocean:

- **RMSE**: of the ensemble mean. For one member, that member's RMSE.
- **spread**: the root of the mean unbiased variance across members.
- **spread/skill**: $\sqrt{(M+1)/M}\cdot\text{spread}/\text{RMSE}$, which is 1 in expectation for a reliable
  ensemble of $M$ members (Fortin et al. 2014). Below 1 the ensemble is overconfident.
- **CRPS**: the fair CRPS (Ferro 2014). For one member it is the absolute error, so the control compares directly.

Tests, on toy sizes and the root suite's cached mock OM4 data:

```bash
OMP_NUM_THREADS=2 uv run pytest experiments/diffusion -m "not cuda and not manual"
```

They check that:

- at $\sigma = 0$ the denoiser returns its input on ocean;
- the schedule runs from $\sigma_\text{max}$ to $\sigma_\text{min}$, then 0;
- two Heun steps match a hand computation exactly;
- one sampler step from zero noise is the denoiser at $\sigma_\text{max}$, added to the newest state;
- a seed repeats a sample, and another seed gives a different one;
- land keeps the newest input, and noise on land changes nothing;
- the plugin trains from a config through `plugins:`, moves its conditioning off zero, writes the denoising
  validation, runs both stock validations and `forecast` through the sampler, and scores a two-member ensemble.

## Library gaps this experiment shows

Revised in January 2027 against `main` after 0.6.0rc0 (the port was written in December 2026).

**Still open**

- **`ObjectiveConfig.build` returns `Objective[ModelBatch]`**, whose emulator defaults to `Emulator`. The denoising
  objective is an `Objective[ModelBatch, DiffusionEmulator]` (#1182), so the config's `build` needs a
  `type: ignore[override]`. Returning `Objective[ModelBatch, Any]` would fix it.
- **One-step validation can't be swapped or made cheaper.** The trainer always adds it, and it runs the whole
  sampler, 35 network calls per batch. An objective's `validate` adds metrics beside it but doesn't replace it.
- **Metrics only validation has.** The denoising loss at fixed noise levels is a validation metric; reporting it from
  the objective would mean computing it in every training batch too, three extra denoiser calls a step. So it stays
  a callback. Optional metrics (#1184) would let training batches leave it out.
- **Blocks get only features.** The U-Net calls each block with one tensor, so the noise level reaches the norms
  only through state shared around the U-Net call.
- **Activation checkpointing can't replay conditioning.** Per-block checkpointing recomputes a block after that
  shared state is gone, so the model checkpoints the whole U-Net call instead.
- **Norm factories don't reach configs.** `core_block.norm` is a name, so the script swaps the built norms
  afterwards.
- **`Emulator.for_data` can't pass a subclass's own settings.** `build_emulator` builds `DiffusionEmulator` with the
  sampler's settings, so it repeats what `for_data` reads from the data.
- **Losses reduce over the batch.** A per-sample weight, such as EDM's $\lambda(\sigma)$, can't be applied to a
  loss's result. EDM's effective-target form has unit weight, so it avoids this; another weighting would need a new
  loss.
- **The objective learns the rollout length only when training starts.** A config with `steps: 4` validates, then
  fails at the first epoch: an objective config's `build` doesn't see the curriculum.
- **Evaluation assumes one trajectory.** `forecast()` and `samudra eval` run one member, with no ensemble metrics.
  The script repeats `forecast`'s loop with the members as the batch, and only on the validation split.
- **No public checkpoint loader.** Loading an emulator's weights repeats `Eval.load_checkpoint`.
- **The mock OM4 data isn't public.** `tests/conftest.py` builds it, so a plugin's tests find its cache by
  convention and skip without it.

**Closed since the port**

- **One forward path, named.** The objective still calls the denoiser directly, but as an
  `Objective[ModelBatch, DiffusionEmulator]` (#1182) it names the emulator it needs, and enters the emulator's
  precision (`emulator.autocast()`) around its own calls (#1152).
- **A config's callbacks run before the checkpoint and the loggers.** The denoising validation adds
  `val/denoising/sigma_<level>` to the epoch's logs, W&B records them, and `validation_score` can select on them
  (#1151); the test selects by `val/denoising/sigma_1`. No more CSV.
- **A model config chooses its emulator** (#1150), through `build_emulator`.
- **Network builds take a `NetworkSpec`** (#1165); the denoiser widens its history with `dataclasses.replace`.
- **Randomness** (#1169): the library seeds its own rollouts, so the emulator no longer owns a generator.
- **Area weights** (#1170): the ensemble scores weight by the context's geometry, on any grid whose areas the data
  knows.

## What went well

- **Targets were ready for generation.** `Target.encode` gives the clean target in one call, and the sampler works
  in the target's coordinates. So the Δ-norm scaling composes with diffusion and fixes $\sigma_\text{data} = 1$.
- **Overriding `predict` was the whole inference change.** `step` still masks land and decodes increments, and
  `forecast`, both stock validations and `samudra eval` sample with no change. The plugin test runs `forecast` and
  both validations through the sampler.
- **The wet mask is in `predict`'s context**, so keeping land at zero through the sampler takes two lines.
- **An objective is a small class.** A non-rollout objective is about 60 lines, and through the effective target it
  reuses the configured loss: `loss: mse` is EDM's loss over wet cells.
- **`Samudra` exposes `embed`, `unet` and `head`**, so the denoiser reuses the stock network whole and
  replaces only the U-Net call.
- **The EMA, gradient clipping and checkpoints work unchanged.** EDM relies on the EMA of the weights.
- **The step count is an inference setting.** `--model.sampling_steps=8` changes it at evaluation, with no
  retraining and no change to the checkpoint.
- **The registries carry the arms.** The model, objective and callback each have one, and the arms differ by a few
  lines of YAML.

## References

- Ferro, C. A. T. (2014). Fair scores for ensemble forecasts. *Q. J. R. Meteorol. Soc.* 140, 1917–1923.
- Fortin, V., Abaza, M., Anctil, F., and Turcotte, R. (2014). Why should ensemble spread match the RMSE of the
  ensemble mean? *J. Hydrometeorol.* 15, 1708–1713.
- Karras, T., Aittala, M., Aila, T., and Laine, S. (2022). Elucidating the design space of diffusion-based generative
  models. *NeurIPS 2022*. arXiv:2206.00364.
- Salimans, T. and Ho, J. (2022). Progressive distillation for fast sampling of diffusion models (v-prediction).
  *ICLR 2022*. arXiv:2202.00512.
