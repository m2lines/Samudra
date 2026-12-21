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

## Executive summary: the experiments this enables

The library exists so that the lab's modeling ideas can each be tried by writing one small piece,
not by forking the training loop, and so that ideas can be combined and compared on the same
scorecard. The table lists the ideas the lab has raised, where each one plugs in, and how far
along it is. Working examples, and the design behind each idea, are in the
[extending-Samudra demos](https://github.com/m2lines/Samudra/pull/1106) (`docs/design/extending-samudra.md`). The hackathon scores
models at leads up to three months on the
[short-range scorecard](https://github.com/m2lines/Samudra/pull/1089). Before the hackathon,
the organizers train several 2° models that test some of these choices one at a time and together.

| Idea | Where it plugs in | Today |
| --- | --- | --- |
| 2-in-1-out vs 2-in-2-out | Configuration: input and output steps | Works; one of the organizers' 2° models (#969, #1000) |
| Rollout length, and backpropagating through it or not | The objective's curriculum stages and gradient detaching | Works (#999); one of the organizers' 2° models |
| Loss design: Δ-norm; CRPS; patch energy score ([Espinosa et al. 2026](https://arxiv.org/abs/2608.11545)); variogram score ([Howard & Barnes 2026](https://arxiv.org/abs/2608.08954)) | A loss, or an objective that scores ensemble members | Δ-norm works (#1043) and is one of the organizers' 2° models. CRPS has a demo. The energy and variogram scores are new losses on the same seam |
| Deterministic vs diffusion vs other stochastic models | An emulator subclass and its objective | Demos: flow matching, and a noise-driven ensemble trained with CRPS |
| Latent vs physical autoregression, or a mix | An emulator that carries memory from step to step | Demo: a recurrent emulator |
| Perceiver | A network | Exists (#842, #848); one of the organizers' 2° models |
| Multitask vs single task, such as infilling | An objective, with masks passed as step inputs | Design only |
| Multi-resolution vs single resolution, in space, depth and time | The data and its grid, which can change from batch to batch | samudra-multi exists; not yet through the library |
| The planned queue of additions to Samudra (#950) | Each one is a control-and-treatment comparison | The scorecard and long rollouts are the yardstick |
| Your own network, in about 30 lines | A network | Demo; the hackathon's main task |
| Strong baselines as emulators: persistence, a learned climatology, damped persistence (#997), a predictor from lossless compression (#980) | An emulator, reading each step's date | Demos for persistence and the learned climatology |
| LSTMs and state-space models, as in NeuralHydrology ([Kratzert et al. 2019](https://doi.org/10.5194/hess-23-5089-2019)) | An emulator that carries memory from step to step | Demo: a ConvLSTM ([Shi et al. 2015](https://arxiv.org/abs/1506.04214)) trained through truncated rollouts |
| A column that conserves heat by construction, after the mass-conserving LSTM ([Hoedt et al. 2021](https://arxiv.org/abs/2101.05186)) | A network, with the surface flux as its input | Demo: each column's heat changes by exactly the surface flux |
| WeatherNext 2's network from Hugging Face `transformers` ([Alet et al. 2025](https://arxiv.org/abs/2506.10772)), on ocean points only, optionally starting from its atmospheric weights | A network, with noise as a keyword input | Ran forward and backward on a toy 2° ocean; demo page planned |
| Stochastic interpolants, which start from the current state instead of noise ([Chen et al. 2024](https://arxiv.org/abs/2403.13724)) | An emulator subclass and its objective | A few lines' change from the flow-matching demo |
| Learned loss weights | An objective with trainable parameters | Works |
| A physics-aware loss: the heat budget | A loss | Design |
| A pretrained forecast in five lines | `Emulator.from_pretrained`, on the Hugging Face Hub | Design |
| Adding a tracer, such as chlorophyll, to a pretrained physical model, after SamudraBGC ([Keutgen et al. 2026](https://doi.org/10.22541/essoar.15006794/v2)) | Lists of variable names, and partly frozen weights | Design |
| Coupling: a Samudra ocean inside Ai2's FME, as in SamudrACE ([Duncan et al. 2026](https://doi.org/10.1029/2025GL119340)) | The emulator's step, wrapped by FME | Design |
| A new dataset, scored on OceanBench against the GLORYS reanalysis ([El Aouni et al. 2025](https://doi.org/10.52202/085713-0303)) | Data built from xarray | Design; after the hackathon |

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
import samudra as sam

data = sam.data.om4("om4_twodeg", prognostic="thermo_dynamic_5", forcing="tau_hfds",
                    train=("1975-01-03", "1975-03-24"), val=("1975-03-29", "1975-04-28"))
network = sam.models.Samudra2(data.variables)      # any nn.Module with the Network signature
emulator = sam.Emulator(network, data, residual=True)
trainer = sam.Trainer(emulator, sam.objectives.Rollout(steps=1), data,
                      callbacks=[sam.callbacks.ProgressBar()])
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

A batch carries its grid, and the grid can change from batch to batch: samudra-multi trains
one model on several resolutions. A batch also keeps its input grid and its label grid apart.
The loaders can already pair a fine input with a coarse label, though no training run does yet.

Carrying 2-D coordinates matters for two reasons. The project rule is not to assume a
rectilinear grid. And mesh-based networks, such as graph networks or WeatherNext 2's icosahedral
mesh, need real coordinates to build their graphs.

**Before the hackathon, `Grid` wraps today's `BatchGrid`.** It keeps the 1-D `lat`/`lon`
accessors that `SamudraMini`, `SamudraMulti`, and the 3-D coordinate layer read today. Those
accessors raise on a non-rectilinear grid instead of guessing. Moving those models to 2-D
coordinates changes model code, so it is its own pull request after the hackathon. The existing
type alias `samudra.constants.Grid` (a `lat lon` tensor) is renamed so the two don't collide.

### Normalizer

`Normalizer` maps between physical and normalized units using per-channel statistics. Everything
a user sees from `forecast()` is in physical units; everything a network sees is normalized.

**Normalization stays in the loader.** Today the loading backends normalize deduplicated planes,
with `normalize_before_mask` and `masked_fill_value`, before a batch exists. Moving that into the
Emulator would change both the numbers and the throughput. So batches arrive normalized, as they
do now, and the Emulator uses the `Normalizer` only to return physical units from `forecast()`.

### OceanData

`OceanData` holds one or more source pairs, each an input source and a label source. They are
the same source in every training run today; the pairing is there for cross-resolution training. Each source brings its `Variables`,
`Grid`, `Normalizer`, and its train, validation, and test splits. `OceanData` builds loaders for
a requested `Window` (see [Objective](#objective)). It is a thin adapter over today's
`DataBundle`, `TrainingWindows`, samplers, and loading backends, which stay as they are.
`sam.data.om4(...)` and `sam.data.llc(...)` are convenience constructors.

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
- **No masking.** The emulator zeroes land cells in the output. Today every model ends with the
  same `torch.where(label_mask, out, 0)`, so moving it changes no numbers.
- **Noise is an explicit argument.** A network that takes noise says so with a `noise_shape`
  attribute, part of the protocol (`None` for deterministic networks), and the emulator draws
  the noise. FGN-style models and FiLM conditioning then need no side channel.
- **Existing models move with little change.** `Samudra`, `SamudraMulti`, and `SamudraMini`
  already have this shape as `forward_once`.

The emulator runs one forward pass on zeros when it is built. A network whose channel counts
don't match the data and the number of input steps fails there, with the expected and actual
shapes, not partway into training.

### Emulator

An `Emulator` wraps a network with what turns one forward pass into a forecast:

- the output mask;
- an optional residual head (predicting increments on the input);
- the input history: how many past states go in and how outputs shift into it;
- the random generator for stochastic networks;
- conversion to physical units for `forecast()`.

```python
class Emulator(nn.Module):
    def __init__(self, network, data, *, residual=None, input_steps=1, output_steps=1): ...

    def step(self, state, forcing, grid, *, generator=None) -> Tensor:
        """One model call: the next `output_steps` states, normalized."""

    def loss_coordinates(self, state, prediction, label) -> tuple[Tensor, Tensor]:
        """The prediction and label in the units the network predicts."""

    def rollout(self, initial, forcings, steps, *, generator=None) -> Iterator[Tensor]:
        """Feed each prediction back in. Streams, so long rollouts fit in memory."""

    def forecast(self, split, steps, *, start=None, members=1, store=None) -> xr.Dataset:
        """Convenience: rollout from data, in physical units with coordinates."""
```

**`step` takes the grid from the batch,** because one model can see batches on different grids
(samudra-multi).

**`loss_coordinates` is today's `BaseModel.loss_coordinates`.** With a residual head, losses
compare increments, not states: the network's output against the label expressed as an
increment. That is what the Δ-norm `increment_rms` recipe trains on. Without a head it returns
the prediction and label unchanged. Objectives call it, so a new objective gets residual
training right without knowing about heads.

**`rollout` reads forcing lazily,** one step at a time as today's `InferenceDataset` serves it,
and hands the final state from one chunk to the next. A nine-year rollout at 1/4° is about
180 GB, so `forecast()` either returns a short rollout in memory or streams a long one into the
Zarr `store`.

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

    def after_batch(self, emulator: Emulator, batch: Batch, output: LossOutput) -> None:
        """Optional: update internal state, e.g. dynamic loss weights."""
```

**The trainer calls `loss` through DDP.** DDP synchronizes gradients only for work done inside
its own `forward`, which is why today's model owns the rollout. The trainer wraps the emulator
and the objective in a private module whose `forward` is `objective.loss(emulator, batch)` and
gives that module to DDP. An objective therefore calls `emulator.step` freely and never sees DDP.
Validation and the dynamic loss's refresh pass go through the same module.

**`after_batch` runs after every micro-batch,** where today's `_maybe_update_loss` runs, not
after each optimizer step. With gradient accumulation the two differ, and the dynamic loss
weights would change.

**`Rollout` is today's objective, extracted from `BaseModel.forward`.** Its loss is the sum of the
per-step losses, as today. Its settings:

- `loss`: the per-channel loss;
- `steps`: the rollout length, which the curriculum can change by epoch;
- `detach_every`: how often to cut the gradient. This is today's `gradient_detach_interval`, a
  training choice that has been living on the model.
- `label`: the label policy. `Data()` is today's default. `ErrorPersistence()` and `Blend(λ)` are
  the #1067 work. Each policy is about ten lines and never touches the network.

**Later objectives slot into the same place:**

- `EnsembleCRPS(members=k)`, which expands the batch into `k` members and scores them with fair
  CRPS;
- `Denoising` for diffusion;
- `FlowMatching`.

**One curriculum, owned by the trainer.** Today a `rollout_stages` entry sets the rollout
length, batch size, and gradient accumulation together, so they stay together: the trainer's
`Curriculum` gives all three for an epoch. The objective turns the length into a `Window`, and
the trainer rebuilds the loaders when the window changes, as it does now.

### Loss

A `Loss` compares a prediction and a label and returns one value per channel: a vector of
length `output_steps × variables`, time-major, the layout that logging and the dynamic weights
read. A scalar loss is rejected when the objective is built. Today's losses keep their behavior:
the MSE and other metric losses, the dynamic variance-weighted loss, and the gradient loss. None
of them weights by cell area today; area weighting is a new option, off by default. Losses with
state (the dynamic weights) expose `state_dict()` so checkpoints carry them, as they do today.

### Trainer

The trainer is the loop and the state that is part of the math: the optimizer, the learning-rate
schedule, the exponential moving average (EMA) of the weights, gradient clipping, and how the
work is split across GPUs (see [Parallelism](#parallelism)).

```python
trainer = sam.Trainer(
    emulator, objective, data,
    optimizer=partial(torch.optim.Adam, lr=6e-4),   # configurable, Adam by default
    schedule=sam.schedules.Cosine(),
    ema=sam.EMA(decay=0.999),
    grad_clip=1.0,
    callbacks=[sam.callbacks.WandB(project="..."), sam.callbacks.Checkpoint(dir, monitor="val/score")],
)
trainer.fit(epochs=70)
```

Under `torchrun` or Slurm the trainer uses DDP, as it does today. Validation, checkpointing and
`forecast()` during training use the EMA weights through `trainer.eval_weights()`, a context that
swaps them in and back out, as today's `_test_context` does.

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

So the trainer will take a PyTorch
[`DeviceMesh`](https://pytorch.org/docs/stable/distributed.html#devicemesh): the processes
arranged in a grid with named dimensions. Every parallel strategy is a statement about one
dimension of that mesh.

**The mesh lands after the hackathon.** Before then, DDP works exactly as today, but behind the
seam the mesh needs: DDP wraps the objective's loss (see [Objective](#objective)), and only the
trainer and the loaders know about ranks. The `mesh=` argument is reserved, and anything but
`None` raises `NotImplementedError`.

```python
mesh = sam.parallel.mesh(data=-1, ensemble=4)        # a torch DeviceMesh; -1 = the remaining ranks
trainer = sam.Trainer(emulator, sam.objectives.EnsembleCRPS(members=8, mesh=mesh), data, mesh=mesh)
```

| Dimension | What is split | Built on | When |
| --- | --- | --- | --- |
| `data` | Batches. Loaders shard by a rank's position on this dimension only, so all ranks in one ensemble group read the same batch | DDP (today's behavior, the default); FSDP2 `fully_shard` for models too large to replicate | Today's DDP until the hackathon; the mesh and FSDP2 after |
| `ensemble` | Members of one initial condition. Each rank computes `members / ensemble` of them | `torch.distributed.nn.functional.all_gather`, which carries gradients, inside `EnsembleCRPS` | After the hackathon |
| `space` | The grid of one sample, for 1/48° fields | DTensor shards tensors but doesn't exchange the halo cells a convolution needs at a shard's edge. PhysicsNeMo's `ShardTensor` does, and we already build a PhysicsNeMo container | Evaluated for LLC4320 after the hackathon |

**How gradients combine depends on the dimension.** Over `data`, each rank's gradient is
averaged, as DDP does. Over `ensemble`, every rank computes the same loss from the gathered
members, and the backward pass of `all_gather` sums each member's gradient back to the rank that
made it. Over `space`, each rank holds part of one sample, so gradients are summed. The objective
that does the communication states which rule it relies on, and its test checks it.

Consequences for the other objects:

- **Only the trainer and the objects that communicate ever see the mesh.** The trainer, the data
  loaders, and objectives such as `EnsembleCRPS` do. Networks and emulators don't, so a model
  author never writes distributed code.
- **YAML gains an optional `parallel:` block** (`data: -1, ensemble: 4`). Today DDP turns on from
  the launcher's environment (torchrun or Slurm). Without a `parallel:` block that stays the
  behavior: the mesh is one `data` dimension over all ranks.
- **A parallel result must match a serial one.** Each strategy gets a test that runs two or four
  CPU processes (the `gloo` backend) and checks the result against one process. For example,
  ensemble-parallel CRPS must give the same loss and gradients as all members on one rank.
  Four things today stand in the way, and the mesh work fixes them first:
  - Distributed setup hard-codes NCCL, and the `auto` backend silently falls back to one GPU.
    Both must accept `gloo`, and a requested backend that can't start must fail.
  - `SyncBatchNorm` doesn't run on CPU, and batch norm is the default. The CPU tests use group
    or layer norm; batch norm is covered by a GPU test.
  - A generator per rank gives each rank its own noise. Noise is drawn from a seed keyed by
    sample and member, so the same member gets the same noise wherever it runs.
  - The dynamic loss and logged means reduce over all ranks; they must reduce over `data` only.

The mesh is how we keep this extensible: a new strategy adds a dimension rather than a new
trainer.

### Callbacks

A callback observes training through a small, fixed set of events. The batch and epoch events
carry small records rather than positional arguments, so fields can be added after the freeze
without breaking anyone's callback:

```python
class Callback:
    def on_fit_start(self, trainer): ...
    def on_epoch_start(self, trainer, epoch): ...
    def on_batch_end(self, trainer, end: BatchEnd): ...   # batch, output, progress, logs
    def on_epoch_end(self, trainer, end: EpochEnd): ...   # epoch, train_logs, logs
    def on_fit_end(self, trainer): ...
```

**Callbacks run in list order, on every rank.** At the end of an epoch, validation callbacks add
their metrics to `end.logs`, a later `Checkpoint(monitor=...)` reads its score from them, and the
loggers report what the others added. Today's rollout validation and checkpoint selection keep
their behavior, and the "best checkpoint" score keeps its name. Validation communicates between
ranks, so every rank runs every callback in the same order; a callback that should act once
checks `is_main_process()`.

**Only `Checkpoint` touches checkpoint files.** Callbacks have no generic saved state. The
trainer exposes what a resumed run needs the PyTorch way, `trainer.state_dict()` and
`trainer.load_state_dict()`, without any file I/O. `Checkpoint` writes that state with the epoch
and its own best score, reads files back (`Checkpoint.read`, which migrates old layouts), and
restores its best score on resume. Resuming is wired explicitly in one place.

**Validation callbacks call the trainer, for now.** One-step validation needs the validation
loader (rebuilt at each curriculum stage), the loss and the EMA weights, so `Validation` and
`RolloutValidation` run the trainer's validation methods until the trainer takes a data object.
Then they are built with their data, and the bodies move into them.

**W&B stays a multiton for now.** The aggregators reach it through the global logger, so the
W&B callback configures that logger rather than replacing it, until the aggregators retire.

**What moves out of `Trainer` into callbacks:**

- W&B logging;
- checkpoint writing and reading;
- one-step and rollout validation;
- architecture-search status files;
- the profiler;
- a progress bar for notebooks.

### Registries

**Config classes register under a name.** For example:

```python
@sam.register_model("samudra")
class SamudraConfig(ModelConfig):
    unet: UNetBackboneConfig = UNetBackboneConfig()
    def build(self, data: OceanData) -> nn.Module: ...
```

**The `type:` union is built from the registry.** Today it's the closed
`SamudraConfig | SamudraMultiConfig | SamudraMiniConfig` in `config.py`. The same applies to
losses, objectives, data sources, and normalization layers.

**External packages register in one of two ways:**

- a Python entry point in the `samudra.plugins` group, found automatically when `samudra` starts;
- a `plugins: [my_package]` list in YAML.

So `samudra train my_model.yaml` works for a model that lives in another repository. Loading
then has two phases: read the YAML's `plugins:` and import them, then build the command-line
parser and validate, because today the parser is built from the config classes before the YAML
is read.

**The JSON schemas cover the built-in types only.** The schema generator walks fixed type
annotations, and a schema that depended on which plugins happen to be installed would differ
between machines.

**Existing YAML keeps working.** Model configs have no `type:` key today; pydantic picks the class
from the fields present. For YAML without `type:`, including the `config.yaml` saved with every
past run, the loader validates against today's closed union to pick the class, then records its
`type:`. That reproduces today's choice exactly, including for `SamudraMini` and for configs
whose fields fit more than one class. New presets write `type:` explicitly.

**`config.py` splits into a package by domain:** data, models, training, and evaluation. It is
re-exported from `samudra.config` so imports keep working.

## Worked examples

These double as the acceptance tests for the design. Each one should be short; if one isn't, the
design is wrong.

<details>
<summary>A new network</summary>

```python
class TinyCNN(nn.Module):
    noise_shape = None                        # deterministic

    def __init__(self, in_channels: int, out_channels: int, width: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, width, 3, padding=1), nn.GELU(),
            nn.Conv2d(width, out_channels, 3, padding=1),
        )

    def forward(self, prognostic, forcing, grid, noise=None):
        return self.net(torch.cat([prognostic, forcing], dim=1))

channels = data.variables.channels(input_steps=2, output_steps=1)
network = TinyCNN(channels.inputs, channels.outputs)
emulator = sam.Emulator(network, data, input_steps=2, output_steps=1, residual=True)
```

If the channel counts and steps disagree, building the emulator fails with both shapes.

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

objective = sam.objectives.Rollout(loss, steps=4, label=ErrorPersistence())
```

The network, the emulator, and the trainer don't change.

</details>

<details>
<summary>A CRPS ensemble</summary>

```python
class NoisyUNet(nn.Module):
    noise_shape = (32,)                       # the emulator draws (batch, 32) per member
    def forward(self, prognostic, forcing, grid, noise=None): ...   # FiLM on `noise`

objective = sam.objectives.EnsembleCRPS(members=4, steps=2)
trainer = sam.Trainer(sam.Emulator(NoisyUNet(...), data), objective, data)
```

`EnsembleCRPS` folds members into the batch dimension, grouped by initial condition, and gathers
them across ranks before scoring. It is the only class that needs to know about members.

</details>

<details>
<summary>A diffusion emulator</summary>

```python
class DiffusionEmulator(sam.Emulator):
    def __init__(self, denoiser, data, sampler, **kw):
        super().__init__(denoiser, data, **kw)
        self.sampler = sampler

    def step(self, state, forcing, grid, *, generator=None):
        return self.sampler(self.network, condition=(state, forcing), grid=grid,
                            generator=generator)

trainer = sam.Trainer(DiffusionEmulator(denoiser, data, sampler), sam.objectives.Denoising(), data)
```

</details>

<details>
<summary>A callback</summary>

```python
class PrintLoss(sam.Callback):
    def on_epoch_end(self, trainer, metrics):
        print(f"epoch {trainer.epoch}: train {metrics['train/mean/loss']:.4f}")
```

</details>

## How YAML maps to objects

Nothing changes for YAML users. `TrainConfig.build()` returns a `Trainer` wired from the same
fields that exist today:

| YAML | Object |
| --- | --- |
| `data:`, `data_stride` | `OceanData` |
| `model:` | `Network`, wrapped in an `Emulator` with `model.residual` and `data.input_steps`/`output_steps` |
| `loss:` (including `delayed_loss_estimate`), `model.gradient_detach_interval` | `Rollout(loss, detach_every)` |
| `steps:`, `rollout_stages:`, `batch_size`, `gradient_accumulation_steps` | The trainer's `Curriculum` |
| `learning_rate`, `scheduler:`, `ema_decay`, `faster_decay_at_start`, `test_using_ema`, `use_bfloat16`, `model.checkpointing` | `Trainer` arguments (activation checkpointing stays a network setting) |
| `experiment.wandb:`, `save_freq`, `rollout_validation:`, `validation_score`, `profiler:`, `experiment.search` | Callbacks |
| `finetune`, `resume_ckpt_path`, `preemptible`, `debug`, `post_train_eval` | Handled by `TrainConfig.build()` and the CLI before and after `fit()` |

Two couplings survive and stay in the config layer, which sees everything at once: the gradient
loss reads `model.pad`, and `residual.scale: increment_rms` requires the data source to have an
increment-RMS store. Both are checked when the config is validated, as today.

`samudra train config.yaml` becomes, in effect, `TrainConfig.from_yaml_and_cli(...).build().fit()`.

`gradient_detach_interval` stays readable under `model:` for compatibility, but it configures the
objective. New YAML can put it under the objective.

**Runs built in Python write no `config.yaml`,** so `samudra eval` can't rebuild them. Evaluate
them in Python, with `emulator.forecast()` and `samudra.metrics`. A checkpoint that records how
to rebuild its emulator belongs with the Hugging Face Hub discussion (see
[Decisions](#decisions)).

## Compatibility promises

| Kept | How it's tested |
| --- | --- |
| Bundled YAML presets and `samudra train/eval/viz/metrics` | Existing config and CLI tests |
| Trained checkpoints that load on main today (paper Samudra 2; models trained with `model.residual`) | Golden tests: the state-dict layout of every bundled preset; load the paper checkpoint and reproduce a short rollout |
| Training numerics | Golden tests: training and inference rollouts match a frozen copy of today's code, in loss, gradients, and predictions; a trainer step with gradient accumulation and both `delayed_loss_estimate` settings |
| W&B metric names and the checkpoint-selection score | Callback tests |
| Training throughput | Benchmarks before and after each PR that touches the loop |

**Checkpoints.** Today they store a flat `BaseModel` state dict. The emulator stores the network
and the residual head separately, so one key adapter, used by both training and evaluation,
loads the old form. It has to map:

- the network's weights (`unet.*`, `decoder.*`, `encoder.*`, …), with any `module.` prefix that
  DDP added;
- the model's `_extra_state` marker and `residual._extra_state`, keeping today's rules for
  checkpoints saved before heads were recorded (the head has no weights, only this state);
- the EMA weights, which are keyed by parameter names with the dots removed, including
  `_checkpoint_wrapped_module` when activation checkpointing is on;
- the optimizer state, which is keyed by parameter order, so the emulator must register
  parameters in today's order;
- the loss state (`loss_fn_state`).

A golden test resumes a checkpoint saved by today's code and takes one optimizer step.
Checkpoints written by the new code record a format version.

Checkpoints from the Δ-norm experiment branches saved their scale as `residual_scale`, which main
already refuses. They are not covered; evaluate them with the code they were trained with.

**GPU paths.** GPU tests and benchmarks don't run on pull requests, so bf16, flash attention,
`SyncBatchNorm`, DDP, and activation checkpointing aren't covered by CI on a PR. Before each pull
request that moves the model or the loop merges, its author runs the GPU golden tests by hand.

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
| 1 | Housekeeping: file verified bugs as issues, remove dead code, fix docs drift, triage old TODOs (#1092) | Dec 22 |
| 2 | Golden tests (#1093): kept as an unmerged experiment record; each refactoring PR runs them and reports the result | Dec 23 |
| 3 | `Network` / `Emulator` split; checkpoint key migration (#1094). `Grid` moves to step 6 | Dec 30 |
| 4 | `Trainer` with callbacks: W&B, search status and profiler as callbacks (#1095); validation and checkpointing as callbacks (#1096); a configurable optimizer (#1097); then a `Trainer` built from objects. The rollout still runs in the model | Jan 4 |
| 5 | `Objective`, `Rollout`, and the `Curriculum`; DDP wraps the objective's loss | Jan 6 |
| 6 | Public API (`import samudra as sam`, `sam.data.om4(...)`, `Emulator.forecast()`), `Grid` wrapping today's `BatchGrid`, and a first draft of the quickstart, which is its acceptance test | Jan 8 (freeze) |
| 7 | Quickstart polish; "Samudra as a library", "Write a network", "Write an objective" docs | Jan 12 |

The trainer comes before the objective because DDP has to wrap the objective's loss: moving the
rollout out of the model only works once the trainer owns that wrapping.

**The freeze covers what hackathon users touch:** the `Network` protocol, `Emulator.step` and
`forecast`, `Rollout`, and `Trainer.fit` with callbacks. Everything else in `samudra` stays
provisional.

After the hackathon:

- the error-persistence and blended labels (#1067) as label policies;
- open registries, and `config.py` split into a package;
- `Grid` with 2-D coordinates in every model;
- the `DeviceMesh`: the `data` dimension, then `ensemble`, and FSDP2 on `data`;
- variables read from data;
- spatial sharding (`space`) and streaming data for the full LLC4320 simulation;
- diffusion and flow-matching examples;
- an optional WeatherNext 2 network adapter (`samudra[hf]`);
- observation training on the core;
- `samudra.viz` as plain plotting functions.

The holidays and a single maintainer-reviewer make review time the bottleneck, which is why the
list before the freeze is short.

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
   LLC4320 at scale. It will be built on PyTorch's `DeviceMesh` (see
   [Parallelism](#parallelism)). Before the hackathon, DDP keeps today's behavior behind the
   seam the mesh needs; the mesh and its dimensions come after.
5. **Hugging Face Hub** (`from_pretrained`, `push_to_hub`) is deferred until we have talked with
   our contacts at Hugging Face.
6. **Scope before the freeze** (after an adversarial review of this RFC). The mesh, 2-D grids in
   models, registries, the `config.py` split, and the #1067 label policies move to after the
   hackathon. The freeze covers only the surface hackathon users touch.
7. **Checkpoints promised** are those main loads today. The Δ-norm branch checkpoints, which
   main already refuses, are not.

Settled on 2026-12-19, while building the public API:

8. **The import alias is `import samudra as sam`.** `sm` is already the established alias for
   `statsmodels.api`, which ocean users often have open in the same notebook. `sam` is not
   claimed as an import alias, is easy to say, and reads as Samudra. Every example in the docs
   uses it so that it becomes the convention, and downstream libraries keep `sam` as the root.
