<!--
SPDX-FileCopyrightText: 2026 Samudra Authors

SPDX-License-Identifier: CC-BY-4.0
-->

# RFC: Samudra as a library

| | |
| --- | --- |
| Status | Revised after design review. Sections marked **As built** describe the code the library pull requests (#1092–#1106) merge into `main` |
| Authors | Alex Merose, with Claude (Opus 5.5) |
| Date | 2026-12-18; revised 2026-12-21 |
| Target | Public API frozen by 2027-01-08, a week before the 2027-01-16 hackathon |
| Follow-up | [Extending Samudra](extending-samudra.md): changes proposed after ten experiments were ported onto this API. Where the two disagree, the follow-up supersedes this RFC |

## Executive summary: the experiments this enables

The library exists so that the lab's modeling ideas can each be tried by writing one small piece,
not by forking the training loop, and so that ideas can be combined and compared on the same
scorecard. The table lists the ideas the lab has raised, where each one plugs in, and how far
along it is. Working examples, and the design behind each idea, are in the
[extending-Samudra demos](https://github.com/m2lines/Samudra/pull/1106), which run as composability tests (`tests/test_extending_demos.py`). The hackathon scores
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
| Strong baselines as emulators: persistence, a learned climatology, damped persistence (#997), a predictor from lossless compression (#980) | An emulator, reading each step's date | Demos for persistence and the learned climatology |
| LSTMs and state-space models, as in NeuralHydrology ([Kratzert et al. 2019](https://doi.org/10.5194/hess-23-5089-2019)) | An emulator that carries memory from step to step | Demo: a ConvLSTM ([Shi et al. 2015](https://arxiv.org/abs/1506.04214)) trained through truncated rollouts |
| A column that conserves heat by construction, after the mass-conserving LSTM ([Hoedt et al. 2021](https://arxiv.org/abs/2101.05186)) | A network, with the surface flux as its input | Demo: each column's heat changes by exactly the surface flux |
| WeatherNext 2's network from Hugging Face `transformers` ([Alet et al. 2025](https://arxiv.org/abs/2506.10772)), on ocean points only, optionally starting from its atmospheric weights | A network, with noise as a keyword input | Ran forward and backward on a toy 2° ocean; demo page planned |
| Stochastic interpolants, which start from the current state instead of noise ([Chen et al. 2024](https://arxiv.org/abs/2403.13724)) | An emulator subclass and its objective | A few lines' change from the flow-matching demo |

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

The whole design in one example, as built:

```python
import samudra as sam

data = sam.data.om4("om4_twodeg", prognostic="thermo_dynamic_5", forcing="tau_hfds",
                    train=("1975-01-03", "1975-03-24"), val=("1975-03-29", "1975-04-28"))
network = sam.models.samudra2(data)                # any nn.Module with the network signature
emulator = sam.Emulator.for_data(network, data)
trainer = sam.Trainer(emulator, sam.objective.Rollout(sam.losses.mse), data,
                      curriculum=sam.Curriculum.constant(length=1, batch_size=8),
                      callbacks=[sam.callbacks.ProgressBar()])
trainer.fit(epochs=1)

with trainer.eval_weights():                       # the EMA weights
    forecast = emulator.forecast(data, steps=6)    # xr.Dataset in physical units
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

The projects building on Samudra hit the same walls. One trains CRPS ensembles and diffusion
models; [SamudraBGC](https://github.com/mkeutgen/SamudraBGC) adds biogeochemistry; another
emulates LLC4320. Each one either copies Samudra's code wholesale or forks the repository. The workarounds they needed:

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
   `BaseModel.forward` becomes the rollout objective, `BaseModel.inference` becomes the
   emulator's inference loop, and the inline W&B code becomes a callback. Old entry points delegate to
   the new objects until nothing calls them.
4. **Golden tests first.** Before any code moves, tests pin today's numbers. Every refactoring PR
   must pass them, and benchmarks gate the core loop.
5. **Fail loudly.** This is the project rule. Plug-in points validate shapes and names at
   construction time, not twenty minutes into a run.

## The objects

```mermaid
flowchart LR
    D[OceanData]:::d
    NW[Network<br/>nn.Module]:::m --> E[Emulator]:::m
    D --> E
    E --> O[Objective]:::t
    L[Loss]:::t --> O
    O --> T[Trainer]:::t
    D --> T
    CU[Curriculum]:::t --> T
    C[Callbacks]:::c --> T
    E --> F["forecast() → xr.Dataset"]:::m
    F --> M[samudra.metrics]:::c
    classDef d fill:#e8f1fb,stroke:#4a78b5
    classDef m fill:#eaf6ea,stroke:#4a9a4a
    classDef t fill:#fdf0e0,stroke:#c98a2b
    classDef c fill:#f2eaf8,stroke:#8a5bb5
```

Sections marked **As built** match the code the library pull requests merge into `main`. The rest
are still proposals.

### Variables

**Deferred to after the hackathon.** As built, `OceanData` exposes today's `DataLayout` as
`data.layout`, and the channel counts a network needs as `data.in_channels` and
`data.out_channels`.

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

**Deferred to after the hackathon.** As built, each step receives `ctx`, the step context: today's
`BatchGrid`, with the land masks and the input and output resolutions.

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

**When `Grid` lands, it wraps today's `BatchGrid`.** It keeps the 1-D `lat`/`lon`
accessors that `SamudraMini`, `SamudraMulti`, and the 3-D coordinate layer read today. Those
accessors raise on a non-rectilinear grid instead of guessing. Moving those models to 2-D
coordinates changes model code, so it is its own pull request after the hackathon. The existing
type alias `samudra.constants.Grid` (a `lat lon` tensor) is renamed so the two don't collide.

### Normalizer

**As built,** normalization stays in the loader and `forecast()` converts back to physical units.
A `Normalizer` object is deferred to after the hackathon.

`Normalizer` maps between physical and normalized units using per-channel statistics. Everything
a user sees from `forecast()` is in physical units; everything a network sees is normalized.

**Normalization stays in the loader.** Today the loading backends normalize deduplicated planes,
with `normalize_before_mask` and `masked_fill_value`, before a batch exists. Moving that into the
Emulator would change both the numbers and the throughput. So batches arrive normalized, as they
do now, and the Emulator uses the `Normalizer` only to return physical units from `forecast()`.

### OceanData

**As built.** `OceanData` is a thin adapter over today's `DataBundle`, `TrainingWindows`,
samplers, and loading backends, which stay as they are. It holds the data's sources and splits,
the number of input and output steps, and the normalization settings, and builds loaders for a
requested `Window` (see [Objective](#objective)). `sam.data.om4(...)` builds one from a published
OM4 dataset or a local copy. Input and label sources can differ, for cross-resolution training,
though no training run does that yet. An LLC constructor comes later.

### Network

**As built.** A network is any `torch.nn.Module` that maps the input history and forcing to the
next state:

```python
class Network(Protocol):
    def forward(
        self,
        history: Float[Tensor, "batch input_steps×channels lat lon"],
        forcing: Float[Tensor, "batch forcing_channels lat lon"],
        ctx: StepContext,
        **inputs: Tensor,
    ) -> Float[Tensor, "batch output_steps×channels lat lon"]: ...
```

That is all a model author writes. Several things it doesn't have to handle:

- **No base class.** A network doesn't subclass anything.
- **No rollout logic.** It never sees a batch, a loss, a rollout, or a residual.
- **No masking.** The emulator zeroes land cells in the network's output, before the target adds
  the newest state. Every model used to end with the same `torch.where(label_mask, out, 0)` at
  that point, so moving it changed no numbers.
- **Extra inputs are keyword arguments.** Noise for an ensemble, the flow time for flow matching,
  or the date reach the network as keyword arguments passed through the emulator, so FGN-style
  models and FiLM conditioning need no side channel. A network that doesn't take an input it is
  given raises a `TypeError`.
- **Existing models moved with little change.** `Samudra`, `SamudraMulti`, and `SamudraMini` are
  networks with this signature (#1094); `sam.models.samudra2(data)` builds the Samudra 2 preset
  sized for the data.

### Emulator

**As built.** An `Emulator` wraps a network with what turns one forward pass into a forecast:

- the output mask;
- the *target*: what the network predicts, states or increments on the newest input;
- the input history: how many past states go in and how outputs shift into it;
- conversion to physical units for `forecast()`.

```python
class Emulator(nn.Module):
    inputs: ClassVar[tuple[str, ...]] = ()     # data each step needs beyond history and forcing

    def __init__(self, network, *, out_channels, input_steps, target=None): ...

    @classmethod
    def for_data(cls, network, data, *, target=None) -> "Emulator": ...

    def start(self, history, ctx) -> RolloutState:
        """The state a rollout begins from."""

    def predict(self, state, forcing, ctx, **inputs) -> tuple[Tensor, Any]:
        """The network's raw output and the new memory. Override this."""

    @final
    def step(self, state, forcing, ctx, **inputs) -> tuple[Tensor, RolloutState]:
        """One model call: mask land, apply the target, advance the history."""

    def loss_coordinates(self, prognostic, prediction, label) -> tuple[Tensor, Tensor]:
        """The prediction and label in the coordinates the target compares."""

    def forecast(self, data, steps, *, start=None) -> xr.Dataset:
        """A free-running forecast from data, in physical units with coordinates."""
```

**A rollout carries a `RolloutState(history, memory)`.** `start` builds it from the input history.
The memory is empty for most models; an LSTM or state-space model keeps its memory there, so a
recurrent emulator needs no loop of its own.

**Subclasses override `predict`, not `step`.** `step` masks land, applies the target and advances
the history the same way for every emulator, so it is final: a subclass that overrides it fails
when the class is defined. `predict` returns the raw output and the new memory. Diffusion and
flow-matching samplers, ensembles, baselines with no weights, and recurrent models are each a
`predict` override. `rollout` and `forecast` don't change for any of them.

**The target replaces `residual=`.** `sam.targets.States()` (the default) has the network predict
states. `sam.targets.Increments.for_data(data)` has it predict increments on the newest input.
Built with a scale, `Increments` predicts increments divided by each variable's typical one-step
change, the Δ-norm recipe.
`loss_coordinates` gives the prediction and label in the target's coordinates, so a new objective
trains residual models correctly without knowing about targets. A checkpoint records its target,
and loading it into an emulator with a different one fails.

**An emulator declares the data its steps need.** `inputs = ("time",)` makes training, validation
and forecasts supply each step's date, which arrives in `predict` as a keyword argument. A learned
climatology needs nothing else.

**Training rollouts belong to objectives; the inference loop is private.** The loop that reads
forcing one step at a time and hands the final state from one chunk to the next is `_inference`.
`forecast()` is the public way to run a model, and `emulator.device` says where it runs.

**`forecast()` returns one forecast, in memory,** from a start date in the data's validation split.
It uses the emulator's current weights; inside `trainer.eval_weights()` it uses the EMA's. Many
start dates in one call, `members=` for ensembles, and streaming a long rollout to a Zarr `store`
come later: a nine-year rollout at 1/4° is about 180 GB.

### Objective

**As built.** An `Objective` turns an emulator and a batch of data into a loss. It also tells the
data side what each training sample must hold at each stage of the curriculum, because a 4-step
rollout needs 4 steps of labels:

```python
class Objective[B: TrainBatch](Protocol):
    def window(self, stage: TrainStage) -> Window:
        """What each sample holds at this curriculum stage: Window(steps, inputs)."""

    def loss(self, emulator: Emulator, batch: B) -> TrainBatchOutput:
        """A scalar to minimize, plus a per-channel breakdown for logging."""

    # Optional, for objectives with state: after_batch(emulator, batch, output),
    # state_dict(), load_state_dict(state).
```

**The batch type is the objective's and the data's to agree on.** `B` is a `ModelBatch` with the
library's data. A data loader may yield its own batch type instead (a step over two grids, say):
anything with `load_stats` and `counts(world_size) -> BatchCounts` is a `TrainBatch`. The trainer
takes `data: TrainerData[B]`, a protocol with `layout` and `loaders(window, ...)` that `OceanData`
satisfies, and `Trainer[B]` type-checks only when an annotated objective and annotated data agree
on `B`.

**A batch is a list of named steps.** `batch[0]` is the first step, `batch.steps` all of them, and
`batch.ctx` the step context. Each `RolloutStep` has `prognostic` (the input history), `forcing`,
`label`, and `inputs` (the data the emulator declared, by name). Fields are named, so a new kind of
input doesn't break code that reads a step.

**The trainer calls `loss` through DDP.** DDP synchronizes gradients only for work done inside
its own `forward`, which is why the old model owned the rollout. The trainer wraps the emulator
and the objective in a private module whose `forward` is `objective.loss(emulator, batch)` and
gives that module to DDP. An objective therefore calls `emulator.step` freely and never sees DDP.

**`after_batch` runs after every micro-batch,** where `_maybe_update_loss` used to run, not after
each optimizer step. With gradient accumulation the two differ, and the dynamic loss weights
would change.

**An objective can have trainable parameters.** An objective that is an `nn.Module`, with learned
loss weights for example, trains along with the emulator. Its parameters come after the
emulator's, so an emulator-only run's optimizer state keeps its layout.

**`Rollout` is today's objective, extracted from `BaseModel.forward`:**
`Rollout(loss_fn, *, detach_every=0, delayed_loss_estimate=False)`. Its loss is the sum of the
per-step losses, as before. `detach_every` is the old `gradient_detach_interval`, a training choice
that had been living on the model. The rollout length comes from the curriculum stage. The label
policies of #1067 (`ErrorPersistence()`, `Blend(λ)`) come after the hackathon, as `Rollout`
options; each is about ten lines and never touches the network.

**Other objectives slot into the same place.** The #1106 demos train a CRPS ensemble
(`EnsembleCRPS`) and a flow-matching model (`FlowMatching`) this way. `Denoising`, for diffusion,
follows the same pattern.

**One curriculum, owned by the trainer.** A curriculum stage sets the rollout length, batch size,
and gradient accumulation together, as `rollout_stages` entries did. `sam.Curriculum.constant(...)`
gives one stage for a whole run, and `sam.Curriculum.from_stages(...)` several. The objective turns
the stage into a `Window`, and the trainer rebuilds the loaders whenever the stage changes, even
when only the batch size does.

### Loss

A `Loss` is called as `loss(prediction, label, grid)` and returns one value per channel: a
vector of length `output_steps × variables`, time-major, the layout that logging and the dynamic
weights read. The grid carries the land masks. The emulator's mask covers only the prediction, so
the wet-cell losses mask the prediction and the label alike before reducing, as before; land values
in the label never reach the loss. A scalar loss is rejected when the objective is built. Today's losses keep their behavior:
the MSE and other metric losses, the dynamic variance-weighted loss, and the gradient loss. None
of them weights by cell area today; area weighting is a new option, off by default. Losses with
state (the dynamic weights) expose `state_dict()` so checkpoints carry them, as they do today.

### Trainer

**As built.** The trainer is the loop and the state that is part of the math: the optimizer, the
learning-rate schedule, the exponential moving average (EMA) of the weights, gradient clipping,
the curriculum, and how the work is split across GPUs (see [Parallelism](#parallelism)).

```python
trainer = sam.Trainer(
    emulator, objective, data,
    curriculum=sam.Curriculum.constant(length=1, batch_size=8),
    optimizer=partial(torch.optim.Adam, lr=6e-4),   # a factory; Adam by default
    ema=sam.EMA(),                                  # the EMA of the weights
    grad_clip=1.0,
    callbacks=[sam.callbacks.ProgressBar()],
    device="cuda",
)
trainer.fit(epochs=70)
```

`sam.Trainer.from_config(cfg)` builds the same trainer from a YAML config. Under `torchrun` or
Slurm the trainer uses DDP, as before. Validation and checkpoint selection run inside
`trainer.eval_weights()`, a context that swaps in the EMA weights and back out, unless the trainer
is built with `eval_with_ema=False` (YAML `test_using_ema: false`). The latest checkpoint keeps the
raw weights with the optimizer state, for resuming; a separate checkpoint holds the EMA weights for
inference.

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
trainer and the loaders know about ranks. As built, the trainer takes a `distributed=` setting;
the `mesh=` argument comes with the mesh.

```python
mesh = sam.parallel.mesh(data=-1, ensemble=4)        # a torch DeviceMesh; -1 = the remaining ranks
trainer = sam.Trainer(emulator, EnsembleCRPS(members=8, mesh=mesh), data, curriculum=..., mesh=mesh)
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

**As built.** A callback observes training through a small, fixed set of events. The batch and epoch events
carry small records rather than positional arguments, so fields can be added after the freeze
without breaking anyone's callback:

```python
class Callback:
    def on_fit_start(self, trainer): ...
    def on_epoch_start(self, trainer, epoch): ...
    def on_batch_end(self, trainer, end: BatchEnd): ...   # batch, output, progress, logs
                                                          # (batch: the loader's TrainBatch)
    def on_epoch_end(self, trainer, end: EpochEnd): ...   # epoch, train_logs, logs
    def on_fit_end(self, trainer): ...
```

A callback that can't work with a trainer raises in `on_fit_start`, which sees the final callback
list and runs before any data loads. One-step `Validation` does: it must be given the data the
trainer trains on, the same object, since it scores the trainer's validation batches with that
data's grid and statistics.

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
restores its best score on resume if the score still measures the same thing (the same metric and
rollout horizon); otherwise the first scored epoch becomes the best. Resuming is wired explicitly in one place.

**Validation callbacks are built with their data and loss.** `Validation` and
`RolloutValidation` score the emulator under the trainer's evaluation weights.

**W&B stays a multiton for now.** The aggregators reach it through the global logger, so the
W&B callback configures that logger rather than replacing it, until the aggregators retire.

**What moved out of `Trainer` into callbacks:**

- W&B logging (`WandBLogging`);
- checkpoint writing and reading (`Checkpoint`);
- one-step and rollout validation (`Validation`, `RolloutValidation`);
- architecture-search status files (`SearchStatus`);
- logging the dynamic loss's channel weights (`LossScales`; the objective's `after_batch` still
  updates them);
- the profiler;
- a progress bar for notebooks (`ProgressBar`).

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

These double as the acceptance tests for the design: each one should be short, and if one isn't,
the design is wrong. **As built:** each runs as a test in the
[extending-Samudra demos](https://github.com/m2lines/Samudra/pull/1106), which also hold a CRPS
ensemble, flow matching, a ConvLSTM, and a column that conserves heat.

<details>
<summary>A new network</summary>

```python
class TinyConv(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, width: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, width, 3, padding=1), nn.GELU(),
            nn.Conv2d(width, out_channels, 3, padding=1),
        )

    def forward(self, history, forcing, ctx):
        return self.net(torch.cat([history, forcing], dim=1))

emulator = sam.Emulator.for_data(TinyConv(data.in_channels, data.out_channels), data)
```

</details>

<details>
<summary>A baseline: persistence</summary>

```python
class Persistence(sam.Emulator):
    def __init__(self, data):
        super().__init__(nn.Identity(), out_channels=data.out_channels,
                         input_steps=data.input_steps)
        self.output_steps = data.output_steps

    def predict(self, state, forcing, ctx, **inputs):
        newest = state.history[:, -(self.out_channels // self.output_steps):]
        return newest.repeat(1, self.output_steps, 1, 1), state.memory
```

It has no weights, and `forecast` and the scorecard treat it like any model.

</details>

<details>
<summary>A model that reads the date: a learned climatology</summary>

```python
class SeasonalCycle(sam.Emulator):
    inputs = ("time",)                        # the data supplies each step's date

    def __init__(self, data, slots=73):
        super().__init__(nn.Identity(), out_channels=data.out_channels,
                         input_steps=data.input_steps)
        self.table = nn.Parameter(torch.zeros(slots, data.out_channels, 1, 1))

    def predict(self, state, forcing, ctx, **inputs):
        day = inputs["time"][:, 0] / 86_400 % 365.25      # seconds since 1970
        slot = (day // (365.25 / len(self.table))).long()
        return self.table[slot].expand(-1, -1, *state.history.shape[-2:]), state.memory
```

It trains with the ordinary `Rollout` objective.

</details>

<details>
<summary>A recurrent emulator</summary>

```python
class RecurrentEmulator(sam.Emulator):
    def start(self, history, ctx):
        return sam.RolloutState(history, self.network.initial_memory(history, ctx))

    def predict(self, state, forcing, ctx, **inputs):
        return self.network(state.history, forcing, ctx, state.memory)   # (output, memory)
```

</details>

<details>
<summary>A generative emulator: flow matching</summary>

```python
class FlowEmulator(sam.Emulator):
    def predict(self, state, forcing, ctx, **inputs):
        x = torch.randn_like(state.history[:, -self.out_channels:])
        for t, dt in euler_schedule(self.sample_steps):
            x = x + dt * self.network(torch.cat([x, state.history], 1), forcing, ctx, flow_time=t)
        return x, state.memory
```

Training is a `FlowMatching` objective; sampling is `predict`, so `forecast` works unchanged.

</details>

<details>
<summary>A callback</summary>

```python
class PrintLoss(sam.Callback):
    def on_epoch_end(self, trainer, end):
        print(f"epoch {end.epoch}: train {end.train_logs['train/mean/loss']:.4f}")
```

</details>

## How YAML maps to objects

**As built.** Nothing changes for YAML users. `sam.Trainer.from_config(cfg)` returns a `Trainer`
wired from the same fields as before:

| YAML | Object |
| --- | --- |
| `data:`, `data_stride` | `OceanData` |
| `model:` | A network, wrapped in an `Emulator` whose target comes from `model.residual`, with `data.input_steps`/`output_steps` |
| `loss:` (including `delayed_loss_estimate`), `model.gradient_detach_interval` | `Rollout(loss_fn, detach_every=..., delayed_loss_estimate=...)` |
| `steps:`, `rollout_stages:`, `batch_size`, `gradient_accumulation_steps` | The trainer's `Curriculum` |
| `learning_rate`, `scheduler:`, `ema_decay`, `faster_decay_at_start`, `test_using_ema`, `use_bfloat16`, `model.checkpointing` | `Trainer` arguments (`test_using_ema` becomes `eval_with_ema`; activation checkpointing stays a network setting) |
| `experiment.wandb:`, `save_freq`, `rollout_validation:`, `validation_score`, `profiler:`, `experiment.search` | Callbacks |
| `finetune`, `resume_ckpt_path`, `preemptible`, `debug`, `post_train_eval` | Handled by `Trainer.from_config()` and the CLI before and after `fit()` |

Two couplings survive and stay in the config layer, which sees everything at once: the gradient
loss reads `model.pad`, and `residual.scale: increment_rms` requires the data source to have an
increment-RMS store. Both are checked when the config is validated, as today.

`samudra train config.yaml` is, in effect, `Trainer.from_config(cfg).fit()`.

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

**As built,** the golden tests pass on every library pull request, and Samudra 2 trains as fast
through the library as on `main`: 37.7 against 37.8 samples per second on four B200 GPUs. A
full-length training run on each codebase checks that they reach the same skill.

**Checkpoints.** The old code stored a flat `BaseModel` state dict. The emulator stores the network
and the target separately, so one key adapter, used by both training and evaluation, loads the old
form. It has to map:

- the network's weights (`unet.*`, `decoder.*`, `encoder.*`, …), with any `module.` prefix that
  DDP added;
- the model's `_extra_state` marker and `residual._extra_state`, which now describe the target,
  keeping today's rules for checkpoints saved before heads were recorded (the target has no
  weights, only this state);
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

**As built.** Each step is one pull request, stacked on the one before it, reviewed (including
adversarial review), and green in CI.

| # | Pull request | State |
| --- | --- | --- |
| 0 | This RFC (#1088) | In review |
| 1 | Housekeeping: verified bugs filed as issues, dead code removed, docs drift fixed (#1092) | Merged |
| 2 | Golden tests (#1093): an unmerged experiment record; each refactoring PR runs them | Run on every PR |
| 3 | Network / `Emulator` split, and checkpoint key migration (#1094) | Merged |
| 4 | `Trainer` with callbacks: W&B, search status, profiler, validation and checkpointing (#1095, with #1096) | Merged |
| 5 | `Objective`, `Rollout`, and the `Curriculum`; DDP wraps the objective's loss (#1098) | Merged |
| 6 | `Trainer(emulator, objective, data)`, and a configurable optimizer and clipping norm (#1100, with #1097) | Merged |
| 7 | The public API (`import samudra as sam`, `sam.data.om4(...)`, `Emulator.forecast()`) and the Python quickstart (#1103) | Merged |
| 8 | The extending demos as composability tests (#1106). The design doc that guided the seams stays in that PR's history; this RFC is the record | Merged |
| 9 | Python 3.13 support, for Colab, with 3.12 as the primary version (#1107) | In review |
| 10 | From review: `Trainer.model` and `Trainer.objective` read-only; when a W&B run ends across `fit` calls | Before the freeze |
| 11 | A Sharp Edges page (#1108), revised after hands-on use of the library | By Jan 12 |

**The freeze on Jan 8 covers what hackathon users touch:** the network signature;
`Emulator.start`, `predict`, `step` and `forecast`; `RolloutState` and `RolloutStep`; the
`Objective` protocol and `Rollout`; the `Curriculum`; and `Trainer.fit` with callbacks. Everything
else in `samudra` stays provisional.

After the hackathon:

- the error-persistence and blended labels (#1067) as `Rollout` options;
- `Variables`, `Grid` with 2-D coordinates in every model, and `Normalizer`;
- open registries, and `config.py` split into a package;
- the `DeviceMesh`: the `data` dimension, then `ensemble`, and FSDP2 on `data`;
- variables read from data;
- spatial sharding (`space`) and streaming data for the full LLC4320 simulation;
- for ensembles and generative models: a seeded generator, `forecast(members=...)`, and validation
  that scores members;
- many start dates in one `forecast()` call, and streaming long forecasts to Zarr;
- WeatherNext 2 networks that work when a user installs Hugging Face Transformers alongside
  `samudra`, with no `samudra` extra;
- from design tests against other emulators (Earth2Studio, Otter, U-Cast, WeatherNext 2): a way
  for a network to report auxiliary losses that `Rollout` adds (Otter's load-balancing losses), a
  documented recipe for forecast ensembles from dropout (U-Cast), and `Normalizer`, `Grid` and
  `from_pretrained`, so that an Earth2Studio wrapper needs only public names;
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

Settled on 2026-12-20, in the review of the seams the demos needed:

9. **A rollout carries a `RolloutState(history, memory)`,** built by `Emulator.start`, so recurrent
   and state-space models need no loop of their own.
10. **Subclasses override `predict`, and `step` is final.** `step` masks land, applies the target
    and advances the history the same way for every emulator.
11. **A target replaces `residual=`:** `States` or `Increments`, optionally scaled (Δ-norm).
    Checkpoints record it.
12. **Batches are lists of named steps** (`RolloutStep`: `prognostic`, `forcing`, `label`,
    `inputs`), so a new kind of input doesn't break code that reads steps.
13. **Emulators declare the data each step needs** (`inputs = ("time",)`). The data supplies it,
    and the network receives it as a keyword argument, as it does noise and a flow time.
14. **`Objective.window` takes a curriculum stage,** and the curriculum is an object the trainer
    owns.
15. **Objectives may have trainable parameters,** such as learned loss weights, trained along with
    the emulator.
16. **The tensor-level inference loop is private.** `forecast()` is the public way to run a model,
    and `Emulator.device` says where it runs.
17. **`Variables`, `Grid` and `Normalizer` wait until after the hackathon.** `data.layout`, the
    channel counts on `OceanData`, and the step context serve until then.
