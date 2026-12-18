<!--
SPDX-FileCopyrightText: 2026 Samudra Authors

SPDX-License-Identifier: CC-BY-4.0
-->

# RFC: Samudra as a library

| | |
| --- | --- |
| Status | Draft for review |
| Authors | Alex Merose, with Claude (Opus 5.5) |
| Date | 2026-12-18 |
| Target | Public API frozen by 2027-01-08, a week before the 2027-01-16 hackathon |

## Summary

Samudra works well as a command-line tool: `samudra train`, `samudra eval` and `samudra viz` run
from YAML. It works poorly as a library. To try a new idea, such as a diffusion model, a new
rollout label, or an ensemble loss, people fork the training loop or edit core files. This RFC
proposes a small set of Python objects, each with one job:

- a **network**;
- an **emulator** that rolls it forward;
- an **objective** that turns a rollout into a loss;
- a **trainer** with **callbacks**.

Our existing YAML configs build these objects. YAML presets, the CLI, and trained checkpoints keep
working. The new API is additive. We get there by moving code out of the classes that do too much,
not by rewriting it.

The whole proposal in one example:

```python
import samudra as sm

data = sm.data.om4("om4_twodeg", prognostic="thermo_dynamic_5", forcing="tau_hfds",
                   train=("1975-01-03", "1975-03-24"), val=("1975-03-29", "1975-04-28"))
network = sm.models.Samudra2(data.variables)       # any nn.Module with the Network signature
emulator = sm.Emulator(network, data, residual=True)
trainer = sm.Trainer(emulator, sm.objectives.Rollout(steps=1), data,
                     callbacks=[sm.callbacks.ProgressBar()])
trainer.fit(epochs=1)

forecast = emulator.forecast(data.val, steps=6)    # xr.Dataset in physical units
```

## Why

Samudra began as one graduate student's research code and grew one experiment at a time. That
history shows up as coupling. Four examples from the current code:

1. **The model owns the training loop.** `BaseModel.forward(batch, loss_fn)` (`models/base.py`)
   does all of the following:
    - runs the multi-step rollout;
    - assembles residual predictions;
    - shifts the input history;
    - detaches gradients;
    - computes the loss.

    `BaseModel.inference(dataset, ...)` reads from an `InferenceDataset`. A new architecture must
    subclass `BaseModel` and take its seven constructor arguments. A diffusion model, which needs
    a different relationship between network, rollout, and loss, has nowhere to go.
2. **A change to the training target reaches into the model.** The error-persistence rollout
   label (#1067) changes which label a rollout step is graded against. It had to be threaded
   through four layers: the config, `Trainer`, `stepper.train_batch`, and
   `BaseModel.forward`.
3. **New tasks fork the stack.** Observation training has its own loop
   (`observations/training.py`), its own model class, and its own config, because the core
   couldn't host it.
4. **The trainer can't be extended without subclassing.** `Trainer` is about 1,300 lines.
    - Adam and gradient clipping at 1.0 are hard-coded.
    - W&B logging, search bookkeeping, and profiling are written inline in `train_one_epoch`.
    - To show a progress bar, the Colab quickstart subclasses `Trainer` and temporarily replaces
      its data loaders.

The projects building on Samudra hit the same walls.
[StochasticSamudra](https://github.com/Weidong-Li-HydroMet/StochasticSamudra) is CRPS ensembles
plus diffusion; [SamudraBGC](https://github.com/mkeutgen/SamudraBGC) is biogeochemistry; a third
is a private LLC4320 project. Each one either copies Samudra's code wholesale or forks the
repository. The workarounds they needed:

| What they needed | How they got it |
| --- | --- |
| Noise as a network input (FiLM conditioning for CRPS) | Reassigning `model.__class__` on a built model; copying `UNetBackbone.forward` to change one call |
| Ensemble members in the loss | Their own training loop that gathers members across GPUs by hand |
| Blending between rollout steps | Their own rollout loop: "the blend has to happen *between* steps" |
| New losses | Editing the loss `Literal` in `config.py` and the `match` in `Trainer` |
| 50 depth levels and new tracers | Editing `self.levels = 19` and the hard-coded variable sets |
| A different calendar | Editing the core date config |

None of these needs is unusual. Each is a place where the code fixes something that research is
expected to vary.

## Goals and non-goals

**Goals**

- A newcomer can write a network as a plain `nn.Module` and train it without reading the trainer.
- Training objectives become plug-ins. Today's rollout loss and error-persistence labels, and
  future ones such as CRPS ensembles, diffusion, and flow matching, each live in one class.
- Behavior that only observes training (logging, checkpoints, progress, profiling) attaches as a
  callback.
- External packages register new models, losses, objectives, and data sources without editing
  Samudra. Their YAML then works with `samudra train`.
- Existing YAML presets, CLI commands, and trained checkpoints keep working.
- The code teaches good practice: small objects, explicit wiring, failing loudly.

**Non-goals for this round**

- Rewriting the data loaders, the Rust loader, the aggregators, or `samudra.viz`. We draw clean
  boundaries around them and leave their insides alone.
- Moving observation training onto the new core before the hackathon (see
  [Observations](#observations)).
- Backward compatibility for private internals (module paths, helper functions). Where it's
  cheap, moved symbols keep a re-export for one release.

## Principles

1. **Configs build objects; objects never need configs.** Every object can be constructed with
   keyword arguments in Python. Each config class's `build()` method constructs the same
   objects. YAML and the CLI become a dependency-injection layer over the library rather than the
   only way in.
2. **Strategies change the math; callbacks only observe.**
    - Anything that changes what is computed is an object passed in: the network, emulator,
      objective, loss, and optimizer.
    - Anything that watches (logging, checkpoints, progress bars) is a callback.
    - Callbacks must not change parameters or the loss.
3. **Additive, by extraction.** New objects are carved out of existing code: the body of
   `BaseModel.forward` becomes the rollout objective, `BaseModel.inference` becomes
   `Emulator.rollout`, and the inline W&B code becomes a callback. Old entry points delegate to
   the new objects until nothing calls them.
4. **Golden tests first.** Before any code moves, tests pin today's numbers. Every refactoring PR
   must pass them, and benchmarks gate the core loop.
5. **Fail loudly.** This is the project rule. Plug-in points validate shapes and names at
   construction time, not twenty minutes into a run.

## The objects

```mermaid
flowchart LR
    subgraph Data
        V[Variables]:::d --> D[OceanData]:::d
        G[Grid]:::d --> D
        N[Normalizer]:::d --> D
    end
    NW[Network<br/>nn.Module]:::m --> E[Emulator]:::m
    D --> E
    E --> O[Objective]:::t
    L[Loss]:::t --> O
    O --> T[Trainer]:::t
    D --> T
    C[Callbacks]:::c --> T
    E --> F["forecast() → xr.Dataset"]:::m
    F --> M[samudra.metrics]:::c
    classDef d fill:#e8f1fb,stroke:#4a78b5
    classDef m fill:#eaf6ea,stroke:#4a9a4a
    classDef t fill:#fdf0e0,stroke:#c98a2b
    classDef c fill:#f2eaf8,stroke:#8a5bb5
```

The names below are proposals; the review should settle them. Signatures are sketches, not final
code.

### Variables

`Variables` is the channel layout:

- the channel names, such as `thetao_0` … `thetao_18` and `zos`;
- which channels are prognostic (predicted), forcing (supplied), or static;
- the depth of each level;
- which wet mask belongs to each channel.

`Variables` evolves from today's `DataLayout`. The named variable sets, such as `thermo_dynamic_all`,
become presets that construct a `Variables`, instead of the only way to describe one. After the
hackathon, a `Variables` can be read from a store's metadata, so that 50-level or
biogeochemical data needs no code change.

### Grid

`Grid` describes where the cells are:

- 2-D latitude and longitude;
- cell area;
- wet masks;
- the grid type (`gaussian`, `tripolar`, `llc`).

It replaces `BatchGrid` and the separate area-weight helpers. Carrying 2-D coordinates matters
for two reasons. The project rule is not to assume a rectilinear grid. And mesh-based networks,
such as graph networks or WeatherNext 2's icosahedral mesh, need real coordinates to build their
graphs.

### Normalizer

`Normalizer` maps between physical and normalized units using per-channel statistics. It replaces
`BatchPreprocessor`. Everything a user sees from `forecast()` is in physical units;
everything a network sees is normalized.

### OceanData

`OceanData` bundles a source's `Variables`, `Grid`, `Normalizer`, and its train, validation, and
test splits, and builds loaders for a requested `Window` (see [Objective](#objective)). It is a
thin adapter over today's `DataBundle`, `TrainingWindows`, samplers, and loading backends, which
stay as they are. `sm.data.om4(...)` and `sm.data.llc(...)` are convenience constructors.

### Network

A network is any `torch.nn.Module` that maps the current state and forcing to the next state:

```python
class Network(Protocol):
    def forward(
        self,
        prognostic: Float[Tensor, "batch history_channels lat lon"],
        forcing: Float[Tensor, "batch forcing_channels lat lon"],
        grid: Grid,
        noise: Tensor | None = None,
    ) -> Float[Tensor, "batch output_channels lat lon"]: ...
```

That is all a model author writes. Several things it doesn't have to handle:

- **No base class.** A network doesn't subclass anything.
- **No rollout logic.** It never sees a batch, a loss, a rollout, or a residual.
- **Noise is an explicit argument.** A network that takes noise says so with a `noise_shape`
  attribute, and the emulator draws the noise. FGN-style models and FiLM conditioning then need
  no side channel.
- **Existing models move with little change.** `Samudra`, `SamudraMulti`, and `SamudraMini`
  already have this shape as `forward_once`, so they move with little change.

### Emulator

An `Emulator` wraps a network with what turns one forward pass into a forecast:

- normalization;
- an optional residual head (predicting increments on the input);
- the input history: how many past states go in and how outputs shift into it;
- the random generator for stochastic networks.

```python
class Emulator(nn.Module):
    def __init__(self, network, data, *, residual=None, input_steps=1, output_steps=1): ...

    def step(self, state, forcing, *, generator=None) -> Tensor:
        """One model call: the next `output_steps` states, normalized."""

    def rollout(self, initial, forcings, steps, *, generator=None) -> Iterator[Tensor]:
        """Feed each prediction back in. Streams, so long rollouts fit in memory."""

    def forecast(self, split, steps, *, start=None, members=1) -> xr.Dataset:
        """Convenience: rollout from data, returned in physical units with coordinates."""
```

Other kinds of models subclass `Emulator` and override `step`:

- A **diffusion** emulator's `step` runs a sampler that calls a denoising network many times.
- An emulator that **blends a coarse and a fine model** overrides `step` to do the blend.

`rollout` and `forecast` don't change in either case.

### Objective

An `Objective` turns an emulator and a batch of data into a loss. It also tells the data side how
long a window each training sample needs, because a 4-step rollout needs 4 steps of labels:

```python
class Objective(Protocol):
    def window(self, epoch: int) -> Window:
        """Input, output, and rollout steps each sample needs at this epoch."""

    def loss(self, emulator: Emulator, batch: Batch, *, epoch: int) -> LossOutput:
        """A scalar to minimize, plus a per-channel breakdown for logging."""

    def after_optimizer_step(self) -> None:
        """Optional: update internal state, e.g. dynamic loss weights."""
```

**`Rollout` is today's objective, extracted from `BaseModel.forward`.** Its settings:

- `loss`: the per-channel loss;
- `steps`: a fixed rollout length, or a curriculum of stages;
- `detach_every`: how often to cut the gradient. This is today's `gradient_detach_interval`, a
  training choice that has been living on the model.
- `label`: the label policy. `Data()` is today's default. `ErrorPersistence()` and `Blend(λ)` are
  the #1067 work. Each policy is about ten lines and never touches the network.

**Later objectives slot into the same place:**

- `EnsembleCRPS(members=k)`, which expands the batch into `k` members and scores them with fair
  CRPS;
- `Denoising` for diffusion;
- `FlowMatching`.

**Curriculum stages stay where they are today.** The trainer asks `objective.window(epoch)` and
rebuilds the loaders when the window changes, as it does now. Per-stage batch size and gradient
accumulation come along unchanged.

### Loss

A `Loss` compares a prediction and a label per channel, with a grid for area weighting. Today's
losses keep their behavior: MSE, the dynamic variance-weighted loss, gradient losses, and the
multiscale loss. Losses with state (dynamic weights) expose `state_dict()` so checkpoints carry
them, as they do today.

### Trainer

The trainer is the loop and the state that is part of the math: the optimizer, the learning-rate
schedule, the exponential moving average (EMA) of the weights, gradient clipping, and how the
work is split across GPUs (see [Parallelism](#parallelism)).

```python
trainer = sm.Trainer(
    emulator, objective, data,
    optimizer=partial(torch.optim.Adam, lr=6e-4),   # configurable, Adam by default
    schedule=sm.schedules.Cosine(),
    ema=sm.EMA(decay=0.999),
    grad_clip=1.0,
    mesh=sm.parallel.mesh(data=-1),                  # optional; one process by default
    callbacks=[sm.callbacks.WandB(project="..."), sm.callbacks.Checkpoint(dir, monitor="val/score")],
)
trainer.fit(epochs=70)
```

`fit` follows scikit-learn and Keras. We don't depend on PyTorch Lightning:

- **It would hide the loop.** We want trainees to read the loop, which will be short enough to
  read.
- **It would fight our own machinery.** Our samplers, curriculum stages, and DDP setup are
  specialized and would clash with Lightning's own.

### Parallelism

Today the trainer wraps the model in distributed data parallel (DDP) and nothing else. That
won't stretch to two things we need:

- **Ensembles whose members are spread across GPUs.** A large model, or many members, won't fit
  one GPU.
- **Training on the full LLC4320 simulation,** about 3 PB at 1/48°, where both the data and
  each sample's grid are too large for plain data parallelism.

So the trainer takes a PyTorch
[`DeviceMesh`](https://pytorch.org/docs/stable/distributed.html#devicemesh): the processes
arranged in a grid with named dimensions. Every parallel strategy is a statement about one
dimension of that mesh:

```python
mesh = sm.parallel.mesh(data=-1, ensemble=4)        # a torch DeviceMesh; -1 = the remaining ranks
trainer = sm.Trainer(emulator, sm.objectives.EnsembleCRPS(members=8, mesh=mesh), data, mesh=mesh)
```

| Dimension | What is split | Built on | When |
| --- | --- | --- | --- |
| `data` | Batches. Loaders shard by a rank's position on this dimension only, so all ranks in one ensemble group read the same batch | DDP (today's behavior, the default); FSDP2 `fully_shard` for models too large to replicate | `data` alone in step 5; FSDP2 after the hackathon |
| `ensemble` | Members of one initial condition. Each rank computes `members / ensemble` of them | `torch.distributed.nn.functional.all_gather`, which carries gradients, inside `EnsembleCRPS` | After the hackathon |
| `space` | The grid of one sample, for 1/48° fields | DTensor shards tensors but doesn't exchange the halo cells a convolution needs at a shard's edge. PhysicsNeMo's `ShardTensor` does, and we already build a PhysicsNeMo container | Evaluated for LLC4320 after the hackathon |

Gradients are averaged over the whole mesh, because every rank's loss is part of the same
objective. Three consequences for the other objects:

- **Only the trainer and the objects that communicate ever see the mesh.** The trainer, the data
  loaders, and objectives such as `EnsembleCRPS` do. Networks and emulators don't, so a model
  author never writes distributed code.
- **YAML gains an optional `parallel:` block** (`data: -1, ensemble: 4`). Today DDP turns on from
  the launcher's environment (torchrun or Slurm). Without a `parallel:` block that stays the
  behavior: the mesh is one `data` dimension over all ranks.
- **A parallel result must match a serial one.** Each strategy gets a test that runs two or four
  CPU processes (the `gloo` backend) and checks the result against one process. For example,
  ensemble-parallel CRPS must give the same loss and gradients as all members on one rank.

The mesh is how we keep this extensible: a new strategy adds a dimension rather than a new
trainer.

### Callbacks

A callback observes training through a small, fixed set of events:

```python
class Callback:
    def on_fit_start(self, trainer): ...
    def on_epoch_start(self, trainer, epoch): ...
    def on_batch_end(self, trainer, batch, output): ...
    def on_validation_end(self, trainer, metrics): ...
    def on_epoch_end(self, trainer, metrics): ...
    def on_fit_end(self, trainer): ...
```

**Callbacks run in list order.** Validation is a callback that adds metrics; a later
`Checkpoint(monitor=...)` reads them to choose the best checkpoint. Today's rollout validation
and checkpoint selection keep their behavior, and the "best checkpoint" score keeps its name.

**What moves out of `Trainer` into callbacks:**

- W&B logging;
- checkpoint writing;
- one-step and rollout validation;
- architecture-search status files;
- the profiler;
- a progress bar for notebooks.

### Registries

**Config classes register under a name.** For example:

```python
@sm.register_model("samudra")
class SamudraConfig(ModelConfig):
    unet: UNetBackboneConfig = UNetBackboneConfig()
    def build(self, data: OceanData) -> nn.Module: ...
```

**The `type:` union is built from the registry.** Today it's the closed
`SamudraConfig | SamudraMultiConfig | SamudraMiniConfig` in `config.py`. The same applies to
losses, objectives, data sources, and normalization layers.

**External packages register in one of two ways:**

- a Python entry point in the `samudra.plugins` group, found automatically when `samudra` starts;
- a `plugins: [my_package]` list in YAML, imported before validation.

So `samudra train my_model.yaml` works for a model that lives in another repository.

**Existing YAML keeps working.** Model configs have no `type:` key today; pydantic picks the class
from the fields present. A compatibility shim infers the type for existing YAML and for the
`config.yaml` saved with past runs: `unet:` means `samudra`; `encoder:`/`processor:`/`decoder:`
means `samudra_multi`. New presets write `type:` explicitly.

**`config.py` splits into a package by domain:** data, models, training, and evaluation. It is
re-exported from `samudra.config` so imports keep working.

## Worked examples

These double as the acceptance tests for the design. Each one should be short; if one isn't, the
design is wrong.

<details>
<summary>A new network</summary>

```python
class TinyCNN(nn.Module):
    def __init__(self, variables: sm.Variables, width: int = 64):
        super().__init__()
        c_in = variables.num_input_channels
        self.net = nn.Sequential(
            nn.Conv2d(c_in, width, 3, padding=1), nn.GELU(),
            nn.Conv2d(width, variables.num_output_channels, 3, padding=1),
        )

    def forward(self, prognostic, forcing, grid, noise=None):
        return self.net(torch.cat([prognostic, forcing], dim=1)) * grid.output_mask

emulator = sm.Emulator(TinyCNN(data.variables), data, residual=True)
```

</details>

<details>
<summary>The error-persistence label (#1067)</summary>

```python
class ErrorPersistence(LabelPolicy):
    """Shift later labels by the newest input's error, so step k is graded on its increment."""

    def label(self, step, label, model_input, data_input):
        if step == 0:
            return label
        return label + (model_input.newest - data_input.newest).repeat_to(label)

objective = sm.objectives.Rollout(loss, steps=4, label=ErrorPersistence())
```

The network, the emulator, and the trainer don't change.

</details>

<details>
<summary>A CRPS ensemble</summary>

```python
class NoisyUNet(nn.Module):
    noise_shape = (32,)                       # the emulator draws (batch, 32) per member
    def forward(self, prognostic, forcing, grid, noise=None): ...   # FiLM on `noise`

objective = sm.objectives.EnsembleCRPS(members=4, steps=2)
trainer = sm.Trainer(sm.Emulator(NoisyUNet(...), data), objective, data)
```

`EnsembleCRPS` folds members into the batch dimension, grouped by initial condition, and gathers
them across ranks before scoring. It is the only class that needs to know about members.

</details>

<details>
<summary>A diffusion emulator</summary>

```python
class DiffusionEmulator(sm.Emulator):
    def __init__(self, denoiser, data, sampler, **kw):
        super().__init__(denoiser, data, **kw)
        self.sampler = sampler

    def step(self, state, forcing, *, generator=None):
        return self.sampler(self.network, condition=(state, forcing), grid=self.grid,
                            generator=generator)

trainer = sm.Trainer(DiffusionEmulator(denoiser, data, sampler), sm.objectives.Denoising(), data)
```

</details>

<details>
<summary>A callback</summary>

```python
class PrintLoss(sm.Callback):
    def on_epoch_end(self, trainer, metrics):
        print(f"epoch {trainer.epoch}: train {metrics['train/mean/loss']:.4f}")
```

</details>

## How YAML maps to objects

Nothing changes for YAML users. `TrainConfig.build()` returns a `Trainer` wired from the same
fields that exist today:

| YAML | Object |
| --- | --- |
| `data:` | `OceanData` |
| `model:` | `Network`, wrapped in an `Emulator` with `model.residual` and `data.input_steps`/`output_steps` |
| `loss:`, `steps:`, `model.gradient_detach_interval` | `Rollout(loss, steps, detach_every)` |
| `learning_rate`, `scheduler:`, `ema_decay`, `gradient_accumulation_steps` | `Trainer` arguments |
| `experiment.wandb:`, `save_freq`, `rollout_validation:`, `validation_score`, `profiler:` | Callbacks |

`samudra train config.yaml` becomes, in effect, `TrainConfig.from_yaml_and_cli(...).build().fit()`.

`gradient_detach_interval` stays readable under `model:` for compatibility, but it configures the
objective. New YAML can put it under the objective.

## Compatibility promises

| Kept | How it's tested |
| --- | --- |
| Bundled YAML presets and `samudra train/eval/viz/metrics` | Existing config and CLI tests |
| Trained checkpoints (paper Samudra 2; the published Δ-norm fine-tunes) | Golden tests: load, then reproduce a short rollout |
| Training numerics | Golden test: one training step on a tiny CPU model gives the same loss and gradients |
| W&B metric names and the checkpoint-selection score | Callback tests |
| Training throughput | Benchmarks before and after each PR that touches the loop |

**Checkpoints.** Today they store a flat `BaseModel` state dict (`unet.*`, `decoder.*`,
`residual.*`). The emulator stores the network and the residual head separately. A key adapter
loads the flat form. Checkpoints written by the new code record a format version.

**Not kept.** Private internals: the `BaseModel` subclassing contract, `stepper.py`'s module
functions, and the `Trainer`'s attributes. Moved public-looking symbols keep a re-export with a
`DeprecationWarning` for one release.

## Boundaries we are not fixing now

- **Aggregators** (`samudra.aggregator`) stay behind `samudra eval` and rollout validation, as one
  consumer of the rollout stream. New metrics go in `samudra.metrics` as pure xarray functions
  over `forecast()` output. A separate document covers the metrics and scorecard work. The
  aggregators retire as that system replaces them.
- **`samudra.viz`** stays as it is until after the hackathon.
- **The data path**: the Rust loader, samplers, and `TrainingWindows` stay. `OceanData` adapts
  them.

### Observations

Observation training is active research. Its objective already has the right shape,
`objective(model, data, sample) -> loss`, but it also needs several things:

- replay of detached model states;
- training measured in optimizer updates rather than epochs, with phases;
- mixes of several sources.

Before the hackathon, we check on paper that `Objective` and `Trainer` can express all of this,
and adjust the interfaces if they can't. The port itself comes after the hackathon, done with the
research owner. It is gated by an equivalence test: the same seed gives the same loss trajectory
over N updates.

## Plan

Each step is one pull request, self-contained, reviewed (including adversarial review) and merged
before the next starts.

| # | Pull request | Target |
| --- | --- | --- |
| 0 | This RFC | Dec 22 |
| 1 | Housekeeping: file verified bugs as issues, remove dead code, fix docs drift, triage old TODOs | Dec 22 |
| 2 | Golden tests and benchmark baseline | Dec 23 |
| 3 | `Network` / `Emulator` split; `Grid` with 2-D coordinates; checkpoint key adapter | Dec 30 |
| 4 | `Objective` and `Rollout`; rebase #1067 onto it as label policies | Jan 4 |
| 5 | `Trainer` with callbacks, a configurable optimizer, and a `DeviceMesh` with a `data` dimension (DDP, as today) | Jan 6 |
| 6 | Public API: `import samudra as sm`, `sm.data.om4(...)`, `Emulator.forecast()` | Jan 8 (freeze) |
| 7 | Colab quickstart rewrite; "Samudra as a library", "Write a network", "Write an objective" docs | Jan 12 |
| 8 | Open registries; split `config.py` into a package | After the freeze if needed |

After the hackathon:

- variables read from data;
- the `ensemble` mesh dimension and FSDP2 on `data`;
- spatial sharding (`space`) and streaming data for the full LLC4320 simulation;
- diffusion and flow-matching examples;
- an optional WeatherNext 2 network adapter (`samudra[hf]`);
- observation training on the core;
- `samudra.viz` as plain plotting functions.

The holidays and a single maintainer-reviewer make review time the bottleneck. If the schedule
slips, step 8 waits: notebook users pass objects directly and don't need the registries.

## Decisions

Settled in review on 2026-12-18:

1. **Names.** `Variables`, `Grid`, `Normalizer`, `OceanData`, `Emulator`, `Objective`, and
   `Rollout` stay. `Emulator` was chosen over ACE's `Stepper` as clearer to newcomers. The docs
   will note the correspondence for SamudrACE.
2. **History layout.** Networks keep receiving history stacked into channels,
   `(batch, steps × channels, lat, lon)`, as today, so existing networks don't change. An accessor
   for reading the history by step, or an explicit time axis, can come later.
3. **Validation** is a callback. A user can replace it, and its ordering relative to
   checkpointing is explicit.
4. **Distributed training** must not trade away real multi-GPU training, for ensembles or for
   LLC4320 at scale. It is built on PyTorch's `DeviceMesh` (see [Parallelism](#parallelism)).
   The design reserves the `ensemble` and `space` dimensions now, and implements them after the
   hackathon.
5. **Hugging Face Hub** (`from_pretrained`, `push_to_hub`) is deferred until we have talked with
   our contacts at Hugging Face.
