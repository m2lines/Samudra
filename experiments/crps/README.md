<!--
SPDX-FileCopyrightText: 2026 Samudra Authors

SPDX-License-Identifier: CC-BY-4.0
-->

# A CRPS-trained ensemble Samudra

Samudra forecasts the ocean deterministically: from one state it predicts one next state. This experiment builds
a probabilistic Samudra instead. Its network takes a noise field, so every call is a sample, and it is trained on
small ensembles with the continuous ranked probability score (CRPS). The idea comes from #449 (closed, written
against the legacy package), which put noise conditioning into the U-Net's blocks and trained with a CRPS loss.
The code here is new. It is one standalone script, `crps.py`, on Samudra's plugin API, and it changes nothing in
`samudra`. This is an experiment record, not intended to merge.

It has two aims. One is to show how a researcher writes a stochastic, ensemble-trained emulator on today's `main`.
The other is to find out exactly what the library makes hard. The script marks each such place with a
`# Library gap:` comment, and [the list below](#library-gaps-this-experiment-shows) collects them.

## The method

### The CRPS, and why "fair"

For a forecast distribution $F$ and an observed value $y$, the CRPS is

$$
\mathrm{CRPS}(F, y) = \int \big(F(z) - \mathbf{1}\{y \le z\}\big)^2\,dz = \mathbb{E}|X - y| - \tfrac12\,\mathbb{E}|X - X'|,
$$

where $X$ and $X'$ are independent draws from $F$. The first term rewards members near the truth (skill). The
second rewards members that differ from each other (spread). The CRPS is a proper score: its expected value is
lowest when $F$ is the true distribution of $y$. For a point forecast it reduces to the absolute error.

A model gives an ensemble $x_1, \dots, x_M$, not $F$. Scoring the ensemble's empirical distribution gives

$$
\mathrm{CRPS}_{\text{emp}} = \frac1M \sum_i |x_i - y| - \frac{1}{2M^2} \sum_{i,j} |x_i - x_j| .
$$

This is biased. If the members are independent draws from $F$, the $M$ diagonal terms ($i = j$) are zero, and
the expected spread term is $\frac{M-1}{2M}\,\mathbb{E}|X - X'|$ rather than $\frac12\,\mathbb{E}|X - X'|$. A
finite ensemble is then rewarded for being too narrow, and more so the smaller $M$ is. The *fair* CRPS (Ferro
2014) averages over the $M(M-1)$ distinct pairs instead:

$$
\mathrm{fCRPS} = \frac1M \sum_i |x_i - y| - \frac{1}{2M(M-1)} \sum_{i \ne j} |x_i - x_j| .
$$

Its expectation is exactly $\mathrm{CRPS}(F, y)$ for any $M \ge 2$. So the expected training loss is lowest when
the members are draws from the true distribution, even with $M = 2$.

The fair score has a flat direction, though. With two members,
$\mathrm{fCRPS} = \tfrac12(|x_1 - y| + |x_2 - y| - |x_1 - x_2|)$, which is zero for *any* pair that brackets the
truth, however far apart. Its expectation still has the right minimum, but the per-sample loss gives no gradient
against spreading further. AIFS-CRPS (Lang et al. 2024) uses an *almost-fair* score, the mixture
$\alpha\,\mathrm{fCRPS} + (1-\alpha)\,\mathrm{CRPS}_{\text{emp}}$ with $\alpha = 0.95$. For $M = 2$ this adds
$\frac{1-\alpha}{4}|x_1 - x_2|$, a small charge for spread. `loss: {type: crps, alpha: 0.95}` is that score;
`alpha: 1` is the fair one.

The spread sum is computed without forming pairs: over the members sorted at each cell,
$\sum_{i<j} |x_i - x_j| = \sum_k (2k - M + 1)\,x_{(k)}$, with $k$ counting from 0.

### Area-weighted, over ocean

The loss is computed per channel. Channels are a variable at one depth level and one output step, in normalized
units. Each cell's score is weighted by its area $w$ and its wet mask $m_c$, the cell being ocean at that level:

$$
L_c = \frac{\sum_{b,\text{cells}} w\, m_c\, \mathrm{CRPS}}{\sum_{b,\text{cells}} w\, m_c} .
$$

Land values are filled before they are weighted, so a non-finite land value can't leak into the loss. The
training loss is the mean of $L_c$ over channels, summed over the rollout's steps, as the stock rollout objective
sums its loss.

### Noise in every normalization layer

The network is the stock Samudra U-Net with each normalization layer modulated by noise. At every call the
emulator draws a field $\xi \sim \mathcal N(0, I)$ of `noise_channels` (4) channels on the model grid, separately
for each member. A norm that works on an $h \times w$ grid sees that field averaged onto its grid and rescaled to
unit variance: averaging $k$ independent unit normals gives variance $1/k$, so the average is multiplied by
$\sqrt k$. Each norm then scales and shifts its output, cell by cell:

$$
y = (1 + \gamma)\odot \mathrm{norm}(x) + \beta, \qquad [\gamma, \beta] = W \xi_{h \times w} + b,
$$

a 1×1 convolution with `2 × channels` outputs. $W$ and $b$ start at zero, so at initialization the network
computes exactly what the stock network computes from the same seed. The tests check this with `torch.equal`.

Why this design:

- **Noise reaches every scale.** All 18 norms in the 1° U-Net are conditioned, from the 180 × 360 levels to the
  11 × 22 middle block. The coarse levels see the averages of the noise the fine levels see, so the scales agree.
  Noise added only as input channels enters once, at full resolution, and the first convolutions can learn to
  average it away.
- **It is spatially local and cheap.** #449 flattened a noise field over the whole grid into one Linear layer:
  4 × 64,800 inputs at 1°, about 66 M weights for a hidden width of 256, and its conditioning was one vector per
  sample, the same everywhere. AIFS-CRPS also draws its noise on a grid. Here the conditioning costs
  0.14 M parameters (84.04 M to 84.18 M), and errors in the Gulf Stream and the Kuroshio come from different
  noise.
- **It is the norm the model already has.** The wrapper keeps the preset's InstanceNorm and adds the modulation
  after it. #449 used BatchNorm. Batch statistics would mix ensemble members during training, so that a member's
  output depended on the other members in its batch, and they would differ between training and evaluation.
  InstanceNorm normalizes each sample by itself, so members don't interact. With `norm: batch` the wrapper still
  works, but members share statistics in training.
- **It starts as the control.** Zero-initialized modulation means the CRPS arm differs from the control only by
  what training teaches it. It could in principle be fine-tuned from a deterministic checkpoint, if checkpoints
  loaded across architectures (they don't; see the gaps).

### Ensembles in training

`objective: {type: crps_ensemble, members: M}` repeats each sample's input history $M$ times along the batch,
so a batch of $B$ samples holds $B \cdot M$ rows. Every row then rolls out from its own predictions, with fresh
noise at every step. After each step the $M$ rows of a sample are scored together against its one label.
The score is taken in the target's coordinates relative to the *true* history. That reference is the same for
every member, so every member has the same label. For a single trajectory this equals what the stock
`Rollout` compares, for states and for increments alike.

Noise comes from torch's random state, as dropout's does. Training seeds it from `experiment.rand_seed`, and the
library seeds its own rollouts (validation, `samudra eval`) and restores the state afterwards. The ensemble script
seeds it with `--seed` before its rollout, which makes an evaluation's members reproducible.

The objective reports two metrics with every batch: `crps`, the ensemble's CRPS per step, and `spread`, the members'
root-mean-square spread about their mean. One-step validation reports both for the first step, so
`validation_score: {metric: crps, mode: min}` selects checkpoints by ensemble skill.

The U-Net's own activation checkpointing (`checkpointing: all` or `simple`) recomputes single blocks in the
backward pass, after the call's noise has been unset, so the CRPS model refuses it. Instead, `checkpoint_unet`
recomputes each whole U-Net call, with its noise as an input. Peak memory is then about one call's activations
rather than every step's.

## The arms

Both arms use the samudra_om4 preset's data and network: 1° OM4 v2026-09, two input states and two five-day
outputs per call (`configs/data.yaml`), and the ConvNeXt U-Net with widths 280, 380, 480 and 520, InstanceNorm and
bfloat16 (`configs/unet.yaml`). Both train for 70 epochs of 4-call (40-day) rollouts with batch size 4, at a
learning rate of 6e-4 with cosine decay, and with an EMA of the weights (0.999). Data loads through the Python
loader, since the Rust loader rejects the derived `hfds_anomalies`.

| Arm | Train config | Model | Loss and objective | Parameters |
| --- | --- | --- | --- | --- |
| Control | `configs/train_control.yaml` | `type: samudra` (`configs/models/control.yaml`) | wet-cell MSE over the rollout | 84.04 M |
| CRPS | `configs/train_crps.yaml` | `type: samudra_crps` (`configs/models/crps.yaml`) | almost-fair CRPS ($\alpha = 0.95$) of 2 members | 84.18 M |
| CRPS, one member | (the CRPS checkpoint) | one draw | scored as a point forecast | 84.18 M |

The control uses plain MSE rather than the preset's dynamic loss, so neither arm reweights channels. A batch of the
CRPS arm holds 4 samples, as the control's does, but 8 members, so it costs about twice the control's compute per
optimizer step. The third row isn't trained. It is the CRPS model scored with `--members 1`, to show how it does
as a single forecast, and how gracefully it degrades without an ensemble.

## Running it

The CRPS types are a plugin. `configs/train_crps.yaml` and `configs/eval.yaml` list it under `plugins:`, so run
with this directory on the import path. `DATA` is a local copy of `s3://m2lines-pubs/Samudra/v2026-09/om4_onedeg/`
(see `docs/data.md` for `rclone`).

```bash
cd experiments/crps
export PYTHONPATH=$PWD
DATA=/path/to/om4_onedeg

# Train each arm.
samudra train configs/train_control.yaml --experiment.data_root=$DATA
samudra train configs/train_crps.yaml --experiment.data_root=$DATA

# Score each as an ensemble through the validation year (2013-10 to 2014-10): 36 calls of
# two five-day steps. Writes ensemble_scores_m<M>.csv to the eval's output directory.
python crps.py configs/eval.yaml --experiment.data_root=$DATA --members 1 --steps 36 \
  --experiment.name=crps-control-eval --ckpt_path=.LOCAL/crps-control/saved_nets/ema_ckpt.pt
python crps.py configs/eval.yaml --experiment.data_root=$DATA --members 8 --steps 36 \
  --experiment.name=crps-ensemble-eval --model=@configs/models/crps.yaml \
  --ckpt_path=.LOCAL/crps-ensemble/saved_nets/ema_ckpt.pt
python crps.py configs/eval.yaml --experiment.data_root=$DATA --members 1 --steps 36 \
  --experiment.name=crps-one-member-eval --model=@configs/models/crps.yaml \
  --ckpt_path=.LOCAL/crps-ensemble/saved_nets/ema_ckpt.pt

# The eight-year rollout from 2014-10 runs one member of the CRPS model, as for any model.
samudra eval configs/eval.yaml --experiment.data_root=$DATA --model=@configs/models/crps.yaml \
  --experiment.name=crps-ensemble-8yr --ckpt_path=.LOCAL/crps-ensemble/saved_nets/ema_ckpt.pt
```

Both arms are scored from the latest EMA weights (`ema_ckpt.pt`). The checkpoint the trainer selects as best is
chosen by rollout validation, which runs one member, so it would rank a stochastic model by the wrong number.

`crps.py` reports, per variable (averaged over its levels) and over every lead, in normalized units and
area-weighted over ocean:

- **RMSE**: of the ensemble mean. For one member, that member's RMSE.
- **spread**: the root of the mean unbiased variance across members.
- **spread/skill**: $\sqrt{(M+1)/M}\cdot\text{spread}/\text{RMSE}$, which is 1 in expectation for a reliable
  ensemble of $M$ members (Fortin et al. 2014). Below 1 the ensemble is overconfident.
- **CRPS**: the fair CRPS. For one member it is the absolute error, which makes the control and the one-member
  arm directly comparable with the ensemble.

The CSV holds the same quantities for every lead and channel.

Tests, on toy sizes and the root suite's cached mock OM4 data:

```bash
OMP_NUM_THREADS=2 uv run pytest experiments/crps -m "not cuda and not manual"
```

They check that identical members score their area-weighted absolute error over ocean only; that two members
bracketing the truth score zero under the fair CRPS and pay for their spread under the almost-fair one; that the
fair CRPS is unbiased, exactly, by enumerating every 3-member ensemble from a three-valued distribution; that the
CRPS network computes the stock network at initialization; that members differ by their noise and a seed
repeats them; and that the plugin trains from a config through `plugins:`, moves its noise conditioning off zero,
and scores ensembles of one and two members.

## Library gaps this experiment shows

Revised in January 2027 against `main` after 0.6.0rc0 (the port was written in December 2026).

**Still open**

- **Blocks get only features.** The U-Net calls each block with one tensor, so per-call conditioning (noise, a
  flow time, a date) reaches the norms only through state shared around the U-Net call.
- **Activation checkpointing can't replay conditioning.** Per-block checkpointing recomputes a block from its
  features after that shared state is gone, so a conditioned model must checkpoint the whole U-Net call instead.
- **Norm factories don't reach configs.** `norm=` takes a function of the channel count only when blocks are
  built by hand. `core_block.norm` is a name, so the script swaps the built norms afterwards.
- **Losses have no ensemble axis.** A loss maps one prediction and its label to per-channel values, and one-step
  validation calls it directly. The CRPS loss therefore has two entry points: `ensemble()` for the objective, and a
  point-forecast call for the one-step loss.
- **An objective gets its loss as an opaque callable.** The ensemble objective can only check the loss's type to
  make sure it's the CRPS.
- **Evaluation assumes one trajectory.** `forecast()` and `samudra eval` run one member, with no ensemble metrics
  (spread, spread/skill, CRPS). The script repeats `forecast`'s loop over the validation rollout, with the members
  as the batch. Rollout validation also runs one draw.
- **No public checkpoint loader.** Loading an emulator's weights repeats `Eval.load_checkpoint`.
- **No warm start across architectures.** The noise wrappers rename the norms' parameters, and `finetune` loads
  strictly. So the CRPS model can't start from a trained control, even though it starts as one.
- **The mock OM4 data isn't public.** `tests/conftest.py` builds it, so a plugin's tests find its cache by
  convention and skip without it.
- **`Target` isn't in `samudra`'s namespace**, though `build_emulator` takes one, and `Emulator.for_data` is typed
  to return `Emulator`, not `Self`, so a subclass's `build_emulator` narrows what it gets.

**Closed since the port**

- **A model config chooses its emulator** (#1150): `build_emulator` returns `SamplingEmulator`, where the port
  built a stock emulator and moved its parts.
- **Area weights** (#1170): the context's geometry gives area-weighted means over each channel's wet cells, on any
  grid whose areas the data knows, so the loss no longer takes cos(latitude) weights from 1-D axes.
- **Ensembles** (#1169): the objective rolls out `batch.repeat_interleave(M)`, which repeats the start inputs too.
- **Randomness** (#1169): the library seeds its own rollouts, so the emulator no longer owns a generator.
- **Metrics and selection by ensemble skill** (#1151): the objective reports `crps` and `spread` in training and
  validation, and `validation_score` can select on `crps`.
- **Network builds take a `NetworkSpec`** (#1165), and precision is the emulator's (#1152), so the noisy network no
  longer enters the U-Net's autocast itself.

## What went well

- Each part of the method has its own registry: the model, the loss and the objective. Every `type: samudra` field
  still applies to `type: samudra_crps`, and the arms differ by a few lines of YAML.
- The emulator split is right for sampling. Overriding `predict` was the whole change needed to make every call
  draw noise. Land masking, targets, rollout validation, `forecast` and `samudra eval` all go through `step`, so a
  stochastic model needs nothing from them. (The tests exercise training, one-step validation and the script's
  ensemble loop, not `forecast` or `samudra eval`.)
- An objective drives `start` and `step`, so the ensemble axis can live in the objective, as batch rows, with no
  change to the model, the data loader or the trainer. The EMA, gradient clipping and checkpoints work as they do
  for a deterministic model. DDP should too, but this experiment hasn't run it.
- `Samudra` exposes `embed`, `unet` and `head`, so the noisy network reuses the stock one whole. It replaces only
  the U-Net call.
- `loss_coordinates` with the true history gives every member a common label, for states and increments alike,
  with no special case.
- The plugin trains through the real config path (`plugins:`, `type:`, `samudra train`) with no glue code.

## References

- Ferro, C. A. T. (2014). Fair scores for ensemble forecasts. *Q. J. R. Meteorol. Soc.* 140, 1917–1923.
- Fortin, V., Abaza, M., Anctil, F., and Turcotte, R. (2014). Why should ensemble spread match the RMSE of the
  ensemble mean? *J. Hydrometeorol.* 15, 1708–1713.
- Lang, S. et al. (2024). AIFS-CRPS: ensemble forecasting using a model trained with a loss function based on the
  continuous ranked probability score. arXiv:2412.15832.
