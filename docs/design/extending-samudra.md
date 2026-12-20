<!--
SPDX-FileCopyrightText: 2026 Samudra Authors

SPDX-License-Identifier: CC-BY-4.0
-->

# Extending Samudra: demos as a design test

| | |
| --- | --- |
| Status | Revised after review; seams agreed, nothing built yet |
| Authors | Alex Merose, with Claude (Opus 5.5) |
| Date | 2026-12-20 |
| Builds on | The public API (`import samudra as sam`), the library RFC (`docs/design/library-rfc.md`) |

## Why

Samudra's public API (`sam.Emulator`, `sam.Trainer`, objectives, callbacks and `sam.data`) is meant
to let people try new ideas without forking the training loop. To test that, we take real research
directions and write simplified versions of them against the API. Each one becomes a page in a new
docs section, *Extending Samudra*, whose code runs in CI on small fixture data, like the Python
quickstart.

The demos have two jobs:

1. **Show collaborators how their work composes with Samudra**, and credit and cite them.
2. **Test the design.** Wherever a demo needs a workaround, the API has a gap. Each demo keeps a
   *friction log*: what didn't fit, what we changed and what we deferred. The logs are reviewed
   with the demos.

The demos are not the goal in themselves. They are the ways we already know the library will
change. There will be others we can't foresee, so we treat each known case as a sample of a
*category* of change, and shape the library so the whole category composes, not only the case.

## Design principles

These resolve the tension between generalizing and building only what we need (YAGNI).

1. **Generalize interfaces; build features only when needed.** Public signatures and the way data
   flows between components are expensive to change after the freeze (2027-01-08). Features and
   helpers are cheap to add later. So we settle the seams now, even for demos we write later, and
   implement only what today's demos use.
2. **Find the seam, not the feature.** When a case needs something new, ask which category of change
   it belongs to and open that seam. The case itself should become a short example in the docs,
   not new library surface. A `cond=` argument for flow time serves one case; a way to pass any
   input through to the network serves the category.
3. **Delegate to ecosystem conventions at the boundaries.** The network is a plain `nn.Module`.
   Pretrained weights follow the Hugging Face Hub's `from_pretrained` convention. Freezing,
   adapters and weight surgery use PyTorch and its ecosystem. Outputs are xarray. Conventions that
   thousands of people use have already met cases we haven't. Our job is not to get in their way,
   and not to add extras or wrappers for integrations: a user installs `transformers` or
   `huggingface_hub` themselves, and it works.
4. **Plain callables and explicit state.** Losses are functions. Objectives and emulators are small
   protocols and classes users subclass. Randomness, devices and statistics are passed in, not read
   from global state, so components work in someone else's loop (a notebook, FME, Lightning).
5. **Open, but fail loudly.** An open seam must not become a silent bag of options. Inputs a
   component doesn't accept raise, and missing ones raise with the name of what is missing.

## The seams

Each seam below is a category of change, the known cases that motivate it, and the signature
change to make before the freeze. Implementations can follow with the demos that need them.

### What a step consumes

*Cases:* noise for ensembles, flow time or noise level for generative models, the date for
climatology and calendar features, grid geometry for WeatherNext 2, coupled fields from an
atmosphere. Later, observations.

*Today:* `Emulator.step(prognostic, boundary, ctx)` calls `network(prognostic, boundary, ctx)`,
and losses take `(pred, target, ctx)`. `ctx` is a `BatchGrid`: masks and coordinates only.

*Seam:* two parts.

- **An extensible step context.** `ctx` grows from the grid into a context carrying what every
  step has: the grid, each sample's time and id, and a random generator. The same object reaches
  the network and the loss, so a physics loss reads cell areas from it, and a climatology baseline
  reads the date.
- **Keyword inputs passed through.** `emulator.step(prognostic, boundary, ctx, **inputs)` calls
  `network(prognostic, boundary, ctx, **inputs)`. This is for what one model needs: a flow time,
  a noise vector, a coupled field. Python raises a `TypeError` when a network doesn't accept an
  input, so a misspelled or unsupported input fails loudly. Activation checkpointing (non-reentrant)
  and DDP both handle keyword arguments.

### How network output becomes the next state

*Cases:* residual prediction, samplers (flow matching, diffusion), ensembles, baselines with no
network.

*Today:* the emulator takes `residual: ResidualHead | None`, `for_data` has a `residual=True` flag,
and `loss_coordinates` special-cases the head. A residual head added after a velocity network is
meaningless, and nothing stops the combination.

*Seam:* **the target as a component.** The emulator takes `target=`, an object with two methods:
`encode(prognostic, state)` turns a state into what the network predicts, and
`decode(prognostic, prediction)` turns a prediction back into a state. Full states, increments
(today's residual head, scaled or not) and, later, per-variable transforms such as log tracers are
targets. Losses compare encoded predictions and labels, replacing `loss_coordinates`'
special case. A flow-matching emulator generates in the target's space, so "predict the increment"
composes with any sampler. `Emulator.step` stays the single override point for how a step is
computed, so samplers, ensembles and baselines are subclasses.

### What is optimized

*Cases:* CRPS, flow matching, physics penalties. Loss experiments will be the most common change.

*Today:* losses are plain callables and objectives own the loop over a window, which fits. But the
`Validation` callback always scores a deterministic one-step MSE, whatever the objective.

*Seam:* keep losses plain functions with no registration, so trying a loss in Python takes one
function; the YAML config can name a loss later if it proves useful. Objectives may call any
emulator method (the trainer wraps the whole objective call for DDP). Add an optional
`Objective.validate(emulator, batch)`, used by `Validation` when present.

### Where weights come from and go

*Cases:* the released Samudra 2 checkpoint, WeatherNext 2's processor, a tracer added to a
pretrained model, a Samudra step inside FME.

*Today:* a training checkpoint holds weights, optimizer, EMA and progress, but not the
architecture, variable names or statistics. The trainer gives the optimizer factory the
emulator's parameters.

*Seam:*

- **The Hugging Face Hub convention.** `sam.Emulator.from_pretrained("<repo or path>")` and
  `emulator.save_pretrained(path)`, through `huggingface_hub`'s model mixin, which the user
  installs. The saved config carries the network's construction arguments, the target, the
  variable layout and the statistics. Signature now; implementation with the pretrained-forecast
  demo.
- **Respect the module.** The optimizer factory keeps PyTorch's convention: it receives
  parameters, and a factory that builds parameter groups from the emulator it closes over works
  too (see the friction log). Freezing and adapters use PyTorch's tools (`requires_grad_`,
  `torchvision.ops.FrozenBatchNorm2d`, `load_state_dict(strict=False)`, PEFT), not ours.

### What the data looks like

*Cases:* added tracers, new variables, other datasets (GLORYS), daily steps.

*Today:* variable sets are preset keys in `samudra.constants`, and `sam.data.om4` accepts only keys.

*Seam:* `sam.data.om4` also accepts lists of variable names, and the base sets are exported. The
layout an `OceanData` reports (names, levels, grid coordinates, wet mask) is read from the data.
`from_xarray` and steps other than five days come later.

### Who owns the loop

*Cases:* our `Trainer`, a notebook, FME's coupled stepper, possibly Lightning.

*Today:* inference uses a global device, every rank gets the same seed, normalization statistics
live inside the loaders, and the trainer always converts batch normalization to its synchronized
version under DDP. Members of an ensemble folded into one batch share batch-normalization
statistics.

*Seam:* the emulator works without the trainer: device and generator are passed in, and
statistics are an object a user can hold. The trainer converts to synchronized batch normalization
only if the network has it, and `samudra2` offers per-sample normalization. One input step and one
output step stay a supported configuration (FME's coupler requires it).

### What comes out

*Cases:* ensemble members, leads from many start dates, OceanBench submissions, the scorecard.

*Seam:* forecasts are xarray with standard dimensions. `forecast(..., members=k)` adds a `member`
dimension, and many start dates add a lead dimension. Both are additive and can wait for their
demos.

## The demos

Each sketch is the code its page would show, trimmed. Names that don't exist yet are marked
*proposed*. The first three are written now; the rest wait for after the hackathon (2027-01-16),
but the seams they need are settled above.

### Now: probabilistic emulators (CRPS, flow matching, diffusion)

This demo tests the seams hardest. It covers both ways to train a model that forecasts a
distribution: score an ensemble directly (CRPS), or learn a generative model that turns noise into
the next state.

**A CRPS ensemble objective.** Roll out several members per sample and score them with the fair
continuous ranked probability score (CRPS; Ferro 2014), or the almost-fair variant of Lang et al.
(2024), which balances the fair and standard estimators. Members are folded into the batch
dimension, and each member's noise reaches the network as a keyword input:

```python
class EnsembleCRPS:                                       # an sam.objective.Objective
    def __init__(self, members=4, alpha=0.95, noise_dim=32): ...

    def loss(self, emulator, batch):
        x, _ = batch.get_initial_input()
        x = x.repeat_interleave(self.members, 0)
        g = batch.ctx.generator                           # proposed context field
        total = 0
        for k in range(len(batch)):
            _, forcing = batch.get_input(k)
            noise = torch.randn(len(x), self.noise_dim, generator=g, device=x.device)
            y = emulator.step(x, forcing.repeat_interleave(self.members, 0), batch.ctx,
                              noise=noise)                # passed through to the network
            ens = y.unflatten(0, (-1, self.members))
            total = total + almost_fair_crps(ens, batch.get_label(k), batch.ctx, self.alpha)
            x = emulator.advance_history(x, y)
        return TrainBatchOutput(total.mean(), total)
```

The network turns `noise` into spread, for example by letting it scale and shift its normalization
layers, as WeatherNext 2's functional generative networks do (Alet et al. 2025).

**A flow-matching emulator.** Flow matching (Lipman et al. 2023; Liu et al. 2023) learns a
velocity field that carries noise to the next state along straight paths, conditioned on the
current state and forcing. Training is an objective; sampling is `step`, so `forecast` and rollout
validation work unchanged, and each fresh draw is one ensemble member:

```python
class FlowMatching:                                       # an sam.objective.Objective
    def window(self, length):
        return Window(steps=1)

    def loss(self, emulator, batch):
        prognostic, forcing = batch.get_input(0)
        target = emulator.target.encode(prognostic, batch.get_label(0))  # proposed
        noise = torch.randn(target.shape, generator=batch.ctx.generator, device=target.device)
        t = torch.rand(len(target), generator=batch.ctx.generator, device=target.device)
        x_t = torch.lerp(noise, target, t.view(-1, 1, 1, 1))
        v = emulator.velocity(x_t, t, prognostic, forcing, batch.ctx)
        return masked_mse(v, target - noise, batch.ctx)


class FlowEmulator(sam.Emulator):
    def velocity(self, x_t, t, prognostic, forcing, ctx):
        return self.network(torch.cat([x_t, prognostic], 1), forcing, ctx, flow_time=t)

    def step(self, prognostic, forcing, ctx, **inputs):
        x = torch.randn(..., generator=ctx.generator)
        for t, dt in euler_schedule(self.sample_steps):
            x = x + dt * self.velocity(x, t, prognostic, forcing, ctx)
        return torch.where(ctx.label_mask, self.target.decode(prognostic, x), 0.0)
```

Two variants change only a few lines, which is the point of the demo:

- **Diffusion** changes the path (a noise schedule), what the network predicts (noise, data or
  velocity; Salimans and Ho 2022) and the sampler (DDIM, Song et al. 2021; or EDM, Karras et al.
  2022). GenCast (Price et al. 2025) is the weather precedent.
- **A stochastic interpolant** starts the path at the current state instead of pure noise
  (Albergo et al. 2023; for forecasting, Chen et al. 2024).

**What it needs:** the step context with a generator, keyword inputs, the target component,
`Objective.validate` (the denoising loss on validation data, plus CRPS and spread-skill from a few
members; scoring one sample with MSE penalizes a calibrated model, because one sample's expected
MSE is the ensemble mean's plus the spread), per-sample normalization, and the choice of members
and sampling steps in `forecast`. Each forecast step costs `sample_steps` network calls, so a
nine-year evaluation at ten Euler steps is ten times a deterministic one.

### Now: strong baselines as emulators

A model has to beat simple forecasts before its skill means anything; raw RMSE in the deep ocean
looks excellent even for a model that has learned nothing. Each baseline is an `Emulator`, so
`forecast` and the scorecard treat it like any model:

- **Persistence:** the next state equals the current one.
- **Climatology:** the seasonal mean for the date.
- **Anomaly persistence:** climatology plus today's anomaly.
- **Damped persistence:** climatology plus the anomaly decaying at each cell's own fitted lag-1
  rate, the optimal forecast of a first-order autoregression of anomalies (#997).
- **A predictor from lossless compression:** the linear predictors that codecs use, fit by ridge
  regression on neighboring cells, beat persistence at one step on all 77 channels of 2° OM4
  (#980). They blow up when rolled out, which the page shows on purpose: a one-step reference is
  not a rollout reference.

**What it needs:** the date in the step context, and an emulator with no trainable parameters
working everywhere an emulator does.

### Now: your own network, and a weather model's network

**A network in 30 lines.** A small convolutional network sized from `data.in_channels` and
`data.out_channels`, passed to `sam.Emulator.for_data`. This is the hackathon's main task.

**WeatherNext 2 from `transformers`.** WeatherNext 2 has been in Hugging Face `transformers` since
v5.26 (`WeatherNext2Model`). It is a GraphCast-style encoder, processor and decoder: grid points
are encoded onto an icosahedral mesh, a transformer with attention limited to mesh neighborhoods
processes them, and the result is decoded back to the points. The user installs `transformers`;
a wrapper of about 40 lines on the page makes it a Samudra network:

```python
network = WN2Network(data.in_channels, data.out_channels, data.grid)  # on the page, not in sam
emulator = sam.Emulator.for_data(network, data)
```

The backbone only ever sees a list of points, so the wrapper passes **ocean points only**. Land
never enters the graph, and the same code works on curvilinear grids (tripolar, LLC) given their
2-D latitude and longitude. A 1.2M-parameter version ran forward and backward on a toy 2° ocean
on a laptop CPU in 3.5 s. The page's test runs only where `transformers` is installed.

- **Pretrained weights.** In the 1° checkpoint, about 51M of 57M parameters are the mesh
  transformer, whose shapes don't depend on the variables, so a matching configuration can start
  from the atmospheric processor. Whether that helps an ocean model is worth one ablation; the
  demo trains a small model from scratch.
- **What it needs:** the grid's coordinates and wet mask on `OceanData` when the network is built.
  The mesh-building code (`build_geometry`) lives in `transformers`' checkpoint-conversion script,
  which isn't in its wheels, so we'll ask the Hugging Face team to ship it, and vendor it on the
  page until then. WeatherNext 2's noise input uses the same keyword-input seam as the CRPS demo.

### Later: a pretrained forecast in five lines

```python
import samudra as sam

data = sam.data.om4("om4_onedeg", train=..., val=...)
emulator = sam.Emulator.from_pretrained("m2lines/samudra2-onedeg")    # proposed
forecast = emulator.forecast(data, steps=73)                          # one year
forecast.thetao.isel(lev=0).mean(["y", "x"]).plot()
```

Needs the Hub convention above, with the statistics and layout in the saved config.

### Later: a physics-aware loss

Penalize heat-budget error: the change in ocean heat content over a step should match the
area-integrated surface heat flux times the step length. It is a plain loss function. It reads cell
areas, layer thicknesses and statistics from the step context to convert to physical units. It
needs no new loss machinery, and `samudra.invariants` stays a testing tool.

### Later: adding a tracer to a pretrained model

SamudraBGC (Keutgen et al., 2026) emulates physics and biogeochemistry (DIC, O₂, NO₃, chlorophyll)
in a regional, 9 km double-gyre simulation, training from scratch. A next step is to start from
physical Samudra 2 instead:

```python
data = sam.data.om4(..., prognostic=[*sam.variables.OM4_THERMO_DYNAMIC, *chl_levels])  # proposed
network = sam.models.samudra2(data)
network.load_state_dict(adapted_weights, strict=False)     # PyTorch; channel mapping on the page
network.unet.requires_grad_(False)
```

Needs lists of variable names, an optimizer factory that skips the frozen parameters, and later a log
target for positive tracers. SamudraBGC keeps NO₃ linear because a log transform made its rollouts
unstable. Mapping old input channels into a wider first layer is page code, not library code.

### Later: SamudrACE, a Samudra ocean inside FME

SamudrACE (Duncan et al., 2026) couples a Samudra ocean to Ai2's ACE2 atmosphere (Watt-Meyer et
al., 2025) in Ai2's `fme` package, which re-implements Samudra's network today. FME lets a package
register its own *step* type, so a Samudra step can wrap `sam.Emulator`: rename FME's variables,
compute `hfds` from its radiative and turbulent fluxes, normalize, call `step`, and return
physical units with SST in Kelvin. The proof of concept lives in Samudra's `examples/`, and a pull
request to FME can follow if Ai2 wants one.

Needs `from_pretrained`, statistics a user can hold, the layout's channel names, a grid built from
arrays, a supported one-in, one-out configuration, explicit device, and the zarr pin moved out of
the core dependencies (FME needs zarr 3; only `samudra.observations` imports zarr).

### After the hackathon: a new dataset, scored on OceanBench

OceanBench (El Aouni et al., 2025) is the standard benchmark for global ocean forecasting: 52
weekly 10-day forecasts in 2024, scored against the GLORYS12 reanalysis (Lellouche et al., 2021),
the GLO12 analysis and observations. It publishes GLORYS at 1° for 1993–2019 in a public bucket.
It needs `from_xarray` with the layout from the data (keeping the Rust loader, which needs a local
float32 Zarr v2 conversion of about 190 GB), a daily step, ERA5 forcing, forecasts from many start
dates with external initial states, and an exporter that interpolates to GLORYS depths, because
OceanBench silently matches depths to the nearest level.

## Friction log

The three "now" demos are written as tests in `tests/test_extending_demos.py`, against the public
API. Where a demo needs a seam that doesn't exist yet, its test is a strict expected failure that
starts passing when the seam lands.

### First spike, before the seams

Four demos passed with workarounds, and three seams failed for the intended reasons: no
`ctx.time`, no keyword inputs to the network, and no `emulator.target`. The workarounds were noise
drawn inside the network, the flow time as a constant input channel, and flow matching on full
states.

### Second pass, with the breaking seams in the stack

The target component, keyword inputs, optional objective methods and the `StepContext` name are
now in the in-flight pull requests that own them. The demos use them directly:

| Demo | Result |
| --- | --- |
| A custom network trains and forecasts | Passes |
| Persistence forecasts its initial state | Passes, with a dummy `nn.Identity()` network |
| A CRPS ensemble trains on `noise=` passed through `step`, and its members differ | Passes |
| Flow matching passes `flow_time=` to its network and samples increments through `emulator.target` | Passes |
| Climatology reads the date from the step context | Expected failure: no `ctx.time` (additive, with the baselines) |

Objectives are now two methods (`window` and `loss`). `after_batch`, `state_dict` and
`load_state_dict` are optional, and loading a checkpoint with objective state into an objective
that keeps none raises.

What this pass taught us:

- **Overriding `step` means accepting `**inputs`.** Type checkers require a subclass's `step` to
  take the keyword inputs its parent does. The demos write `def step(self, prognostic, boundary,
  ctx, **inputs)`; the emulator page should say so.
- **`forecast` passes no keyword inputs.** A network that requires one can only forecast if the
  emulator's `step` supplies it, as the flow-matching sampler does with `flow_time`. The CRPS
  network defaults `noise` to its own draw. `forecast(members=)` will key the noise instead; it is
  additive.
- **The optimizer factory needed no change.** It receives parameters, so `optimizer=torch.optim.Adam`
  works as PyTorch users expect. Parameter groups already work through a factory that ignores its
  argument and builds groups from the emulator it closes over. Passing the module instead would
  have broken the convention for no gain, so that seam is dropped.
- **Synchronized batch norm needed no change.** `convert_sync_batchnorm` leaves a network without
  batch normalization untouched, so only per-sample normalization in `samudra2` remains, and it is
  additive.
- **A baseline still needs a dummy network.** Making `network` optional would be additive, so it
  can wait for the baseline pages.

## Seams by demo

| Seam (signature before the freeze) | Motivating demos |
| --- | --- |
| Extensible step context: grid, time, sample ids, generator | Ensembles, generative, baselines, physics loss |
| Keyword inputs passed through `step` to the network | Ensembles, generative, WeatherNext 2, SamudrACE |
| The target component, replacing `residual=` | Generative, tracer, residual models today |
| `Objective.validate` | Ensembles, generative |
| `from_pretrained` / `save_pretrained` | Pretrained forecast, tracer, SamudrACE |
| Lists of variable names; layout and grid read from the data | Tracer, WeatherNext 2, OceanBench |
| Per-sample normalization in `samudra2` (additive) | Ensembles, generative |
| Explicit device; statistics a user can hold | SamudrACE, physics loss |

## Order

1. **Seams first**, each in its own pull request with checks, starting with the target component
   (it replaces `residual=`, which is already public), then the step context and keyword inputs.
2. **Demos now:** probabilistic emulators (CRPS, then flow matching), baselines, and networks
   including WeatherNext 2. Each lands with its page, a CI test on fixture data and its friction
   log.
3. **Later:** the pretrained forecast, physics loss, tracer and SamudrACE; OceanBench after
   2027-01-17.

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
