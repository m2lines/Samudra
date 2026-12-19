<!--
SPDX-FileCopyrightText: 2026 Samudra Authors

SPDX-License-Identifier: CC-BY-4.0
-->

# Extending Samudra: demos as a design test

| | |
| --- | --- |
| Status | Sketch for review; nothing here is built yet |
| Authors | Alex Merose, with Claude (Opus 5.5) |
| Date | 2026-12-19 |
| Builds on | The public API (`import samudra as sam`), the library RFC (`docs/design/library-rfc.md`) |

## Why

Samudra's public API (`sam.Emulator`, `sam.Trainer`, objectives, callbacks and `sam.data`) is meant
to let people try new ideas without forking the training loop. The best test of that claim is to
take real research directions and write simplified versions of them against the API. Each one
becomes a page in a new docs section, *Extending Samudra*, whose code runs in CI on small fixture
data, like the Python quickstart.

The demos have two jobs:

1. **Show collaborators how their work composes with Samudra**, and credit and cite them.
2. **Test the design before the API freeze (2027-01-08).** Wherever a demo needs a workaround,
   that is a gap in the API. Each demo keeps a *friction log*: what didn't fit, what we changed and
   what we deferred. The logs are reviewed with the demos.

This document sketches each demo and the gaps we expect it to expose, from reading the
codebases involved. The last sections collect the gaps across demos and propose an order.

## The demos

Each sketch is the code the page would show, trimmed. Names that don't exist yet are marked
*proposed*.

### 1. A pretrained forecast in five lines

Load the released Samudra 2 checkpoint and make a forecast, without a YAML config:

```python
import samudra as sam

data = sam.data.om4("om4_onedeg", train=..., val=...)
emulator = sam.Emulator.load("samudra2-onedeg.pt")      # proposed
forecast = emulator.forecast(data, steps=73)             # one year
forecast.thetao.isel(lev=0).mean(["y", "x"]).plot()
```

**Expected gap: a self-describing checkpoint.** A training checkpoint holds the weights,
optimizer, EMA and progress, but not the architecture, variable names or normalization
statistics, so loading one needs the full training config. We need a small export,
`emulator.save(path)` and `sam.Emulator.load(path)`, carrying the network's construction
arguments, the variable layout, the statistics and the weights. Three other demos (the tracer,
SamudrACE, the weather model's weights) need the same thing.

### 2. Your own network, and a weather model's network

**A network in 30 lines.** A small convolutional network sized from `data.in_channels` and
`data.out_channels`, passed to `sam.Emulator.for_data`. This is the hackathon's main task.

**WeatherNext 2 from `transformers`.** WeatherNext 2 has been in Hugging Face `transformers` since
v5.26 (`WeatherNext2Model`). It is a GraphCast-style encoder, processor and decoder: grid points
are encoded onto an icosahedral mesh, a transformer with attention limited to mesh neighborhoods
processes them, and the result is decoded back to the points. A small wrapper makes it a Samudra
network:

```python
network = WN2Network(data.in_channels, data.out_channels, lat2d, lon2d, wet)  # proposed, ~40 lines
emulator = sam.Emulator.for_data(network, data)
```

The backbone only ever sees a list of points, so the wrapper passes **ocean points only**. Land
never enters the graph, and the same code works on curvilinear grids (tripolar, LLC) given their
2-D latitude and longitude. A 1.2M-parameter version ran forward and backward on a toy 2° ocean
on a laptop CPU in 3.5 s.

- **Pretrained weights.** In the 1° checkpoint, about 51M of 57M parameters are the mesh
  transformer, whose shapes don't depend on the variables. So a matching configuration can start
  from the atmospheric processor and train new input and output layers. Whether that helps an
  ocean model is an open question worth one ablation; the demo itself trains a small model from
  scratch.
- **Expected gaps.**
  - The network needs the grid's latitude, longitude and wet mask **when it is built**, not only
    per batch. `OceanData` should expose them.
  - A `samudra[hf]` extra (`transformers>=5.26`, `scipy`, `trimesh`, `rtree`).
  - The mesh-building code (`build_geometry`) is in the checkpoint-conversion script, which isn't
    in the released `transformers` wheels. We would vendor about 150 lines (Apache-2.0) or ask
    Hugging Face to ship it.
  - WeatherNext 2 conditions on a noise vector for ensembles, which leads to the next demo.

### 3. Probabilistic emulators: CRPS ensembles, flow matching and diffusion

This demo tests the core design hardest, so it comes first. It covers both ways to train a model
that forecasts a distribution: score an ensemble directly (CRPS), or learn a generative model
that turns noise into the next state (flow matching or diffusion).

**A CRPS ensemble objective.** Roll out several members per sample and score them with the fair
continuous ranked probability score (CRPS; Ferro 2014), or the almost-fair variant of Lang et al.
(2024), which balances the fair and standard estimators. Members are folded into the batch
dimension:

```python
class EnsembleCRPS:                                       # an sam.objective.Objective
    def __init__(self, members=4, alpha=0.95, detach_every=1): ...

    def loss(self, emulator, batch):
        x, _ = batch.get_initial_input()
        x = x.repeat_interleave(self.members, 0)
        total = 0
        for k in range(len(batch)):
            _, forcing = batch.get_input(k)
            y = emulator.step(x, forcing.repeat_interleave(self.members, 0), batch.ctx,
                              generator=self.generator)   # proposed argument
            ens = y.unflatten(0, (-1, self.members))
            total = total + almost_fair_crps(ens, batch.get_label(k), batch.ctx.label_mask,
                                             self.alpha)  # one value per channel
            x = emulator.advance_history(x, y)
        return TrainBatchOutput(total.mean(), total)
```

The network draws its spread from a noise input, for example by letting noise scale and shift
its normalization layers, as WeatherNext 2's functional generative networks (Alet et al. 2025) do.

**A flow-matching emulator.** Flow matching (Lipman et al. 2023; Liu et al. 2023) learns a
velocity field that carries noise to the next state along straight paths, conditioned on the
current state and forcing. It splits cleanly across the library's two extension points:

- **Training is an `Objective`.** Draw a flow time `t` and noise, mix them with the target, and
  regress the network's velocity on `target - noise`. It is a one-step window. The objective calls
  an emulator method other than `step`, which still works under DDP, because the trainer wraps
  the whole objective call (`ObjectiveLoss`).
- **Sampling is `Emulator.step`.** It integrates the learned velocity from noise in a few Euler
  steps. `inference`, `forecast` and rollout validation all call `step`, so they work unchanged.
  Each call with a fresh draw is one ensemble member.

```python
class FlowMatching:                                       # an sam.objective.Objective
    def window(self, length):
        return Window(steps=1)

    def loss(self, emulator, batch):
        prognostic, forcing = batch.get_input(0)
        target = emulator.to_target(prognostic, batch.get_label(0))     # e.g. the increment
        noise = torch.randn_like(target)
        t = torch.rand(len(target), device=target.device)
        x_t = torch.lerp(noise, target, t.view(-1, 1, 1, 1))
        v = emulator.velocity(x_t, t, prognostic, forcing, batch.ctx)
        per_channel = masked_mse(v, target - noise, batch.ctx.label_mask)
        return TrainBatchOutput(per_channel.mean(), per_channel)


class FlowEmulator(sam.Emulator):
    def velocity(self, x_t, t, prognostic, forcing, grid):
        return self.network(torch.cat([x_t, prognostic], 1), forcing, grid,
                            cond=t[:, None])              # proposed argument

    def step(self, prognostic, forcing, grid, *, generator=None):       # proposed argument
        x = torch.randn(..., generator=generator)
        for t, dt in euler_schedule(self.sample_steps):
            x = x + dt * self.velocity(x, t, prognostic, forcing, grid)
        return torch.where(grid.label_mask, self.from_target(prognostic, x), 0.0)
```

Two variants change only a few lines, which is the point of the demo:

- **Diffusion** changes the path (a noise schedule), what the network predicts (noise, data or
  velocity; Salimans and Ho 2022) and the sampler (DDIM, Song et al. 2021; or EDM, Karras et al.
  2022). GenCast (Price et al. 2025) is the weather precedent.
- **A stochastic interpolant** starts the path at the current state instead of pure noise
  (Albergo et al. 2023; for forecasting, Chen et al. 2024).

**Gaps specific to generative emulators** (the shared ones follow):

- **The network has no conditioning input.** The forward signature is
  `(prognostic, boundary, grid)`, with no slot for the flow time or noise level, and Samudra's
  U-Net has no conditioning layers. Proposal: `forward(..., cond=None)`, a per-sample vector,
  with conditioned normalization (scale and shift computed from `cond`) in `samudra2`'s blocks,
  initialized to zero so a pretrained model is unchanged. The same argument carries the flow time,
  a diffusion noise level, an ensemble's noise vector (the CRPS demo and WeatherNext 2) and
  calendar features (the diffusion and baseline demos). Today's workaround is a constant input
  channel holding `t`, which is fine for a demo but not for a pretrained network.
- **Residual prediction lives in the wrong place.** `Emulator.for_data(residual=True)` wraps the
  network so its output is added to the current state. That is meaningless for a velocity. A
  generative emulator predicts the increment by choosing its target (`to_target`/`from_target`),
  so residual prediction should be the emulator's choice of target rather than a network head, or
  at least raise when combined with a generative emulator.
- **Validation runs the sampler and scores one sample with MSE.** That is expensive, and it
  penalizes a calibrated model: one sample's expected MSE is the ensemble mean's plus the spread.
  The denoising loss on validation data, plus CRPS and spread-skill from a few members, are the
  right signals (shared gap 4 below).
- **Rollouts cost `sample_steps` network calls per step.** A nine-year evaluation at ten Euler
  steps is ten times a deterministic one, so `forecast` and rollout validation should let users
  choose members and sampling steps.

**Gaps shared by ensembles and generative emulators, most important first.** The first three
change signatures we are about to freeze.

1. **No noise or random generator in `Emulator.step` or the network's `forward`.** Without it an
   ensemble can only get its spread from perturbed initial states. The RFC already proposed
   `step(..., generator=None)` and `forward(..., noise=None)`; the emulator should draw noise
   outside activation-checkpointed code so recomputation sees the same draw.
2. **Batch normalization couples ensemble members.** Members that share a batch share its
   statistics, which breaks the exchangeability fair CRPS assumes, and the trainer always converts
   to synchronized batch normalization under DDP. We need a per-sample normalization option for
   `samudra2` (loadable from batch-norm weights), and to convert only networks that use batch
   normalization.
3. **No random-number plumbing or sample identity.** Every rank gets the same seed, and a batch
   carries no sample index or date. So every rank draws the same flow times and noise for the same
   batch position, noise can't be keyed by sample, member and step, and a generative model can't
   condition on the day of the year. Proposal: batches carry sample ids and
   times, and the trainer offers a generator keyed by seed, rank and epoch.
4. **Validation ignores the objective.** The `Validation` callback scores a deterministic one-step
   MSE. An ensemble wants CRPS and the spread-skill ratio. Proposal: an optional
   `Objective.validate(emulator, batch)`.
5. **`forecast` returns one member.** `inference` keeps only the first batch element. Proposal:
   `forecast(..., members=k)`, returning a `member` dimension.
6. **The optimizer gets a flat parameter list.** Ensemble recipes train new layers faster than the
   pretrained body, which needs parameter groups. Proposal: the optimizer factory receives the
   module.

### 4. Strong baselines as emulators

A model has to beat simple forecasts before its skill means anything; raw RMSE in the deep ocean
looks excellent even for a model that has learned nothing. Each baseline is an `Emulator` with a
parameter-free or closed-form network, so `forecast` and the scorecard treat it like any model:

- **Persistence:** the next state equals the current one.
- **Climatology:** the seasonal mean for the date.
- **Anomaly persistence:** climatology plus today's anomaly.
- **Damped persistence:** climatology plus the anomaly decaying at each cell's own fitted lag-1
  rate, the optimal forecast of a first-order autoregression of anomalies (#997).
- **A predictor from lossless compression:** the linear predictors that codecs use, fit by ridge
  regression on neighboring cells, beat persistence at one step on all 77 channels of 2° OM4
  (#980). They blow up when rolled out, which the page shows on purpose: a one-step reference is
  not a rollout reference.

**Expected gaps.** Climatology and damped persistence need the date of each step, the same
sample-identity gap as above, and the fitted statistics need a home (the scorecard's climatology
store). An emulator with no trainable parameters should work everywhere an emulator does.

### 5. A physics-aware loss

Penalize heat-budget error: the change in ocean heat content over a step should match the
area-integrated surface heat flux times the step length. The penalty is a custom loss or
objective term:

```python
loss = sam.losses.mse + 0.1 * HeatBudgetPenalty(data)        # proposed composition
```

**Expected gaps.** `samudra.invariants` has heat-budget and conservation checks, but they are
NumPy and xarray functions for scoring datasets, not differentiable losses. A loss needs torch
versions working on batches, which means converting normalized tensors to physical units inside
the loss: a public **normalizer**, and the layer thicknesses and cell areas from the data.

### 6. Adding a tracer to a pretrained model

SamudraBGC (Keutgen et al., 2026) emulates physics and biogeochemistry (DIC, O₂, NO₃, chlorophyll)
in a regional, 9 km double-gyre simulation, training from scratch. A natural next step for the
library is to start from physical Samudra 2 instead:

```python
data = sam.data.om4(..., prognostic=[*sam.variables.OM4_THERMO_DYNAMIC, *chl_levels])  # proposed
network = sam.models.samudra2(data)
sam.models.transfer_weights(network, "samudra2-onedeg.pt")                            # proposed
emulator = sam.Emulator.for_data(network, data)
sam.freeze(emulator.network.unet)                                                     # proposed
```

**Expected gaps, most important first.**

1. **Custom variable sets.** Variable sets are fixed keys in `samudra.constants`. `sam.data.om4`
   should also accept lists of variable names, with the base sets exported.
2. **Loading weights into a network whose channel counts grew.** This is harder than padding the
   first layer, because the first U-Net block's width scales with the input channels, and inputs
   are ordered time-major, so new channels shift old ones. Proposal: map old channels by name and
   add a 1×1 adapter initialized to the identity on old channels and zero on new ones, so the
   pretrained model's predictions are unchanged at the start.
3. **Per-variable transforms.** Positive tracers train better in log space (SamudraBGC keeps NO₃
   linear because its log transform made rollouts unstable). Proposal: a `transforms=` argument on
   the data, inverted in `forecast` and the writers.
4. **Freezing.** The trainer passes every parameter to the optimizer and puts the whole network in
   training mode each epoch, so frozen batch-normalization layers keep updating their statistics.

### 7. A new dataset, scored on OceanBench

OceanBench (El Aouni et al., 2025) is the standard benchmark for global ocean forecasting: 52
weekly 10-day forecasts in 2024, scored against the GLORYS12 reanalysis (Lellouche et al., 2021),
the GLO12 analysis and observations. It publishes GLORYS at 1° for 1993–2019 in a public bucket,
for training.

```python
data = sam.data.from_xarray(glorys, statistics=stats, prognostic=[...], forcing=[...])  # proposed
...
challenger = sam.export.oceanbench(emulator.forecast(data, steps=10, starts=WEDNESDAYS_2024))  # proposed
```

**Expected gaps.**

- **`from_xarray`, without losing the fast loaders.** The variable layout should come from the
  data, not OM4 keys. The Rust loader needs local float32 Zarr v2 with our dimension names and
  NaN fill, so the public GLORYS stores (float64, CF long names, one store per month) get one
  conversion, about 190 GB for 19 levels at 1°.
- **A daily step.** OceanBench scores daily means at leads 1–10, so the model steps one day, not
  five. Parts of the code assume OM4's 73 steps a year.
- **Forcing.** GLORYS has no surface fluxes; wind stress and heat flux would come from ERA5.
- **Forecasts from many starts**, with initial states and forcing from outside the training store,
  and an **exporter** to OceanBench's format. The exporter should interpolate to GLORYS depths,
  because OceanBench matches depths to the nearest level silently.
- **Separate environments.** OceanBench pins an older xarray, so it scores a Zarr store we write.

### 8. SamudrACE: a Samudra ocean inside FME

SamudrACE (Duncan et al., 2026) couples a Samudra ocean to Ai2's ACE2 atmosphere (Watt-Meyer et
al., 2025) in Ai2's `fme` package, which re-implements Samudra's network today. FME lets a package
register its own *step* type, a component that maps a dictionary of physical-unit tensors to the
next state. A Samudra step wraps `sam.Emulator`:

```python
@StepSelector.register("samudra_emulator")            # FME's registry
class SamudraStepConfig(StepConfigABC): ...           # loads an emulator with sam.Emulator.load

class SamudraStep(StepABC):
    def step(self, args, wrapper=lambda m: m):
        x = rename(args.input)                         # FME names -> Samudra names
        x["hfds"] = net_surface_heat_flux(x)           # from FME's radiative and turbulent fluxes
        y = wrapper(self.emulator).step(*self.normalizer.stack(x), self.grid)
        out = self.normalizer.unstack(y)               # physical units, land as NaN
        out["sst"] = out["thetao_0"] + 273.15
        return StepOutput(output=out)
```

The proof of concept lives in Samudra's `examples/`, with an optional `fme` dependency; a pull
request to FME can follow if Ai2 wants one.

**Expected gaps, most important first.**

1. **The self-describing checkpoint** from demo 1.
2. **A public normalizer**, built from the statistics, usable outside the loaders.
3. **Variable metadata and conversion helpers:** ordered channel names, units and depths, and
   conversion between a dictionary of variables and stacked channels.
4. **A grid built from arrays** (masks and 2-D latitude and longitude), not from a data source.
5. **One input step and one output step.** FME's coupler accepts only that, while Samudra 2's
   presets use two of each, so the demo trains a 1-in, 1-out model.
6. **Network construction without `OceanData`**, and explicit device and dtype.
7. **Dependencies.** FME needs zarr 3 and Samudra pins zarr below 3. Only
   `samudra.observations` imports zarr, so moving the pin to an extra would let both install
   together.

## Gaps across demos

| Gap | Demos | Before the freeze? |
| --- | --- | --- |
| Noise and a random generator in `Emulator.step` | Ensembles, generative, WeatherNext 2 | Yes: changes signatures |
| A conditioning input on the network (`cond=`), with conditioned normalization in `samudra2` | Generative, ensembles, WeatherNext 2, baselines | Yes: changes the network protocol |
| Residual prediction as the emulator's target, not a network head | Generative | Yes: changes `for_data` |
| A self-describing checkpoint (`save`/`load`) | Pretrained forecast, tracer, SamudrACE, WeatherNext 2 weights | Yes: new public surface |
| Per-sample normalization; synchronized batch norm only when used | Ensembles | Yes: changes `samudra2` |
| Sample ids and dates in batches; a seeded generator per rank | Ensembles, baselines, diffusion | Yes: changes batches |
| Lists of variable names; exported variable sets | Tracer, new dataset | Yes: changes `sam.data.om4` |
| Grid coordinates and wet mask on `OceanData` | WeatherNext 2, SamudrACE | Additive |
| `forecast(members=, starts=)`, with external initial states and forcing | Ensembles, new dataset, baselines | Additive |
| `Objective.validate` | Ensembles | Additive |
| Optimizer factory receives the module; freezing respected | Ensembles, tracer | Changes a signature |
| A public normalizer, variable metadata and conversion helpers | SamudrACE, physics loss, new dataset | Additive |
| `from_xarray`, with the layout from the data | New dataset | Additive |
| Per-variable transforms | Tracer | Additive |
| Steps other than five days | New dataset | After |
| zarr pin moved to an extra | SamudrACE | After |

The rows marked "Yes" change signatures or public behavior, so they should be settled before
2027-01-08 even if their demos are written after it.

## Proposed order

1. **Probabilistic emulators** (CRPS, then flow matching): settles noise, conditioning,
   normalization and random-number plumbing.
2. **Pretrained forecast:** settles the self-describing checkpoint.
3. **Baselines and your own network**, including WeatherNext 2: small, and test the emulator
   contract from opposite ends.
4. **Physics-aware loss and the tracer:** settle the normalizer, variable lists and freezing.
5. **SamudrACE:** builds on the checkpoint, normalizer and metadata from the steps above.
6. **New dataset and OceanBench:** the largest data work, which can follow the freeze.

Each demo lands as its own pull request with its page, its CI test on fixture data and its
friction log, and any API change it needs goes in a separate pull request first.

## Citations

Each page cites the work it builds on and asks readers to cite it too.

- **SamudraBGC.** Keutgen, M., Resplandy, L., Champenois, B., Poupon, M., Li, W., Hassanzadeh, P.,
  and Zanna, L. (2026). SamudraBGC: Machine Learning Emulation of Regional Mesoscale Ocean
  Biogeochemistry. *ESS Open Archive*. doi:10.22541/essoar.15006794/v2. Software:
  doi:10.5281/zenodo.21352484.
- **SamudrACE.** Duncan, J. P. C., et al. (2026). SamudrACE: Fast and Accurate Coupled Climate
  Modeling with 3D Ocean and Atmosphere Emulators. *Geophysical Research Letters*.
  doi:10.1029/2025GL119340.
- **ACE2.** Watt-Meyer, O., et al. (2025). *npj Climate and Atmospheric Science* 8.
  doi:10.1038/s41612-025-01090-0.
- **WeatherNext 2 / FGN.** Alet, F., et al. (2025). Skillful joint probabilistic weather
  forecasting from marginals. arXiv:2506.10772.
- **GraphCast.** Lam, R., et al. (2023). Learning skillful medium-range global weather forecasting.
  *Science*. arXiv:2212.12794.
- **GenCast.** Price, I., et al. (2025). Probabilistic weather forecasting with machine learning.
  *Nature*. arXiv:2312.15796.
- **Fair CRPS.** Ferro, C. A. T. (2014). Fair scores for ensemble forecasts. *Quarterly Journal of
  the Royal Meteorological Society* 140.
- **Almost-fair CRPS.** Lang, S., et al. (2024). AIFS-CRPS: Ensemble forecasting using a model
  trained with a loss function based on the Continuous Ranked Probability Score.
  arXiv:2412.15832.
- **Flow matching.** Lipman, Y., Chen, R. T. Q., Ben-Hamu, H., Nickel, M., and Le, M. (2023).
  Flow Matching for Generative Modeling. *ICLR*. arXiv:2210.02747. **Rectified flow:** Liu, X.,
  Gong, C., and Liu, Q. (2023). Flow Straight and Fast. *ICLR*. arXiv:2209.03003.
- **Stochastic interpolants.** Albergo, M. S., Boffi, N. M., and Vanden-Eijnden, E. (2023).
  Stochastic Interpolants: A Unifying Framework for Flows and Diffusions. arXiv:2303.08797. For
  forecasting: Chen, Y., Goldstein, M., Hua, M., Albergo, M. S., Boffi, N. M., and
  Vanden-Eijnden, E. (2024). Probabilistic Forecasting with Stochastic Interpolants and Föllmer
  Processes. *ICML*. arXiv:2403.13724.
- **Diffusion.** Song, J., Meng, C., and Ermon, S. (2021). Denoising Diffusion Implicit Models.
  *ICLR*. arXiv:2010.02502. Salimans, T., and Ho, J. (2022). Progressive Distillation for Fast
  Sampling of Diffusion Models (v-prediction). *ICLR*. arXiv:2202.00512. Karras, T., Aittala, M.,
  Aila, T., and Laine, S. (2022). Elucidating the Design Space of Diffusion-Based Generative
  Models. *NeurIPS*. arXiv:2206.00364.
- **OceanBench.** El Aouni, A., et al. (2025). OceanBench: A Benchmark for Data-Driven Global Ocean
  Forecasting Systems. *NeurIPS Datasets and Benchmarks*. doi:10.52202/085713-0303.
- **GLORYS12.** Lellouche, J.-M., et al. (2021). The Copernicus Global 1/12° Oceanic and Sea Ice
  GLORYS12 Reanalysis. *Frontiers in Earth Science* 9. doi:10.3389/feart.2021.698876. Data:
  E.U. Copernicus Marine Service Information, doi:10.48670/moi-00021.
- **Samudra.** Dheeshjith, S., et al. (2025). *Geophysical Research Letters*.
  doi:10.1029/2024GL114318. **Samudra 2:** arXiv:2606.02610.
