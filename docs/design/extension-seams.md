<!--
SPDX-FileCopyrightText: 2026 Samudra Authors

SPDX-License-Identifier: Apache-2.0
-->

# Extension seams: what ten experiment ports found

**Status:** proposal, for review. It builds on the [library RFC](library-rfc.md) and the type
registries (#1126, #1127, #1128, #1132).

To test the library's design, we wrote ten experiments against `main` as standalone scripts. Each
script imports only `samudra`, and none shares code with another. So whenever two scripts repeat
the same code, or a script copies code out of the library, that marks a gap in the library. Each
script marks these places with a `# Library gap:` comment and lists them in its README.

The ports were written in parallel, so no port saw another's gaps. This note collects all of them,
checks each claim against `main` at d859ba825, and groups them by the seam that would close them.
A *seam* is a place where a subclass, plugin or config can change the library's behaviour without
copying library code. The note then asks whether those seams give the library the right concepts,
not only the right hooks. The aim is to close each category of gap, not to patch each gap one at a
time.

| Experiment | PR | What it needed from the library |
| --- | --- | --- |
| LSTM vs Samudra 2: memory cells, a latent LSTM, a rolled U-Net | #1135 | memory carried across steps; a consistency term in the loss |
| Δ-norm 2→2: predicting increments scaled by their typical size (#1043), two input states to two outputs, with a fine-tune | #1136 | nothing new: it is config only |
| Axial attention in the U-Net | #1137 | new blocks added to the U-Net's levels |
| Error-persistence labels, snap-back fine-tunes (training labels that pull rollouts back to the data), a multiscale loss, a per-depth-band bias penalty | #1138 | a new label per step; a term over the whole rollout |
| Pure JEPA | #1139 | dynamics in a latent; a teacher network; several loss terms |
| CRPS ensemble | #1140 | noise inside the network; an ensemble inside the objective; ensemble scores |
| Heat budget closure | #1141 | cell areas and volumes; the forcing after the target |
| Replay buffer | #1142 | rollouts that start from stored states |
| Conditional diffusion | #1143 | training and inference that differ; a sampler inside `predict` |
| Otter Weather's Swin-transformer U-Net (Diaconu et al. 2026, a fast medium-range weather model) in place of Samudra's | #1145 | a network that isn't a U-Net; the date as an input; an auxiliary loss; Otter's optimizer and bf16 |

## What already fits

The library's machine-learning concepts are the right ones. Every port extended the object you
would expect, and none had to fork the trainer:

- **A new architecture is a network**, an `nn.Module` that the emulator wraps. Otter's Swin
  transformer reuses Samudra's emulator, targets, data, losses, trainer and exponential moving average (EMA) of the weights unchanged, and
  axial attention adds blocks to the U-Net's named levels (#1120).
- **New inference behaviour is a `predict` override:** memory (LSTM, JEPA), sampling (CRPS,
  diffusion) and a physical constraint (heat closure). `forecast`, rollout validation and
  `samudra eval` then run unchanged. All ten train with `samudra train`; none needs a command-line
  tool of its own.
- **New training behaviour is an objective:** labels, penalties, replay, denoising. Each of the six
  feature PRs these experiments depended on (#1046, #1067, #1079, #1081, #1084, #1087) fits as a
  plugin on `main`.
- **Optimizers and schedules are registered types.** Otter's optimizer (Muon, which orthogonalizes each
  matrix's update, plus AdamW) is a plugin of under 100 lines.

Where the ports struggled was the ocean itself. The step context a network or loss receives,
`BatchGrid`, holds the land mask and 1-D latitude and longitude axes, and nothing more, so five of
the ten PRs rebuilt cell areas from cos(latitude), which is wrong on OM4's tripolar grid and
LLC4320's lat-lon-cap grid. The RFC already names the missing concepts (`Grid`, `Variables` and
`Normalizer`) and defers them. The ports show they are needed now.

## How the gaps group

Each row is one seam, except the last, which bundles three categories tracked elsewhere. The count
is how many of the ten PRs hit a gap the seam would close.

| Seam | PRs | Proposal |
| --- | ---: | --- |
| A step context with the grid's geometry, variables and units | 6 | 2.1–2.3 |
| A model config chooses its emulator, and doesn't inherit U-Net fields | 6 | 1.1 |
| Named loss terms and metrics reach logging and checkpoint selection | 5 | 1.2, 1.3 |
| Conditioning reaches blocks and norms inside the U-Net | 4 | 2.5 |
| An objective sees the curriculum and the run (epoch, rank, seed, optimizer steps) | 4 | 1.5 |
| Steps that know their time interval; batches that know their samples | 4 | 2.4 |
| Hooks in the rollout loop | 3 | 1.2 |
| Public batch and rollout types | 3 | 1.5 |
| Objective-supplied validation | 2 | 1.4 |
| Randomness and ensembles in `forecast` and eval | 2 | 1.6 (later) |
| Reading a chosen window of training data | 2 | 3.1 |
| Corrections applied to each prediction | 1 | 2.6 |
| Trainer settings any network gets: precision, DDP, multi-group schedules | 1 | 1.7 |
| Growing a trained model; configs that build on configs; plugin plumbing | 5–10 each | out of scope here |

Two rows have only one port behind them and are proposed anyway. Corrections are a category of
change the project expects: members of the lab plan to build heat correctors, and land masking is
already one. The trainer settings are small, and every new network would otherwise repeat them.

## Category 1: the training path has no seam for "the same, plus a little"

### Evidence

| Gap | Ports that hit it | What they had to do |
| --- | --- | --- |
| `BaseModelConfig.build` always makes a plain `Emulator` | LSTM (×3 scripts), CRPS, diffusion, heat closure, JEPA, Otter | build the stock emulator, then move its network and target into their own class; Otter subclasses `Emulator` for one line, `inputs = ("time",)`, and overrides `build` too |
| Every model config inherits the U-Net's fields (`last_kernel_size`, `pad`, `add_3d_coordinates`) | JEPA, Otter | reject non-default values by hand |
| `Rollout.loss` has no hooks | LSTM consistency, error persistence, band bias, replay | copy the ~30-line loop to change a label, add a term, or start from a stored state |
| A loss term made inside the network has no way out | Otter (mixture-of-experts load balancing) | pass it through a mutable list the objective sets and reads |
| An objective can't report metrics | error persistence, band bias, JEPA, replay, diffusion, Otter | write them to the text log or a CSV file |
| Config callbacks run after `Checkpoint` and `WandBLogging` | JEPA, error persistence, diffusion | their metrics reach neither, so they can't select checkpoints |
| `validation_score` is one of three fixed metrics | diffusion, CRPS | a stochastic model is ranked on a single sample |
| One-step validation is fixed | diffusion | it runs the full 35-call sampler on every validation batch |
| An objective config sees neither the curriculum nor the rest of the run | diffusion, replay, error persistence | a mismatched rollout length passes validation and fails at the first epoch; error persistence warns per stage; replay can't check its schedule |
| `TrainConfig` recognizes a dynamic loss by its class | error persistence (multiscale loss) | a plugin loss that wraps `DynamicLoss` slips past the check that rejects `validation_loss` scoring |
| `after_batch` runs after every micro-batch, without saying whether the optimizer stepped | JEPA | the teacher update guesses from cleared gradients, and refuses gradient accumulation |
| An objective gets no epoch, rank or seed | replay, JEPA | carry a schedule through curriculum stages; call `get_rank()`; keep a seed of its own |
| Objective state is saved from rank 0 only | replay | each rank's buffer is lost on resume |
| `ModelBatch`, `TrainBatchOutput` and `_advance_history` aren't public | LSTM, error persistence, replay | import from internal modules |
| Mixed precision is a `type: samudra` field | Otter | the network reimplements autocast |
| DDP is built without `find_unused_parameters` | Otter | drop-path and idle experts fail on more than one GPU, so both are off |
| `cosine_with_warmup` asserts one parameter group, and schedules step per epoch | Otter | register a warmup schedule of its own, warming up over whole epochs rather than Otter's 500 steps |
| `step` and `forecast` take no random generator | CRPS, diffusion | the emulator keeps its own generator |
| `forecast` and `samudra eval` produce a single trajectory | CRPS, diffusion | each wrote its own ensemble loop and scores |
| Losses have no ensemble axis; an objective gets its loss as an opaque callable | CRPS | the CRPS loss has two entry points, and the objective checks its type |

Two claims didn't hold up against `main`. A callback can already tell when the optimizer stepped
(`BatchEnd.progress.optimizer_stepped`); only the objective's `after_batch` can't. And gradient
clipping is already a setting (`grad_clip`).

### Proposal

**1.1 A model config chooses its emulator, and carries only its own fields.** In a YAML file,
`model:` describes an emulator: a network, a target, and the kind of emulator that runs them.
`BaseModelConfig` gains a hook that its `build` calls:

```python
class BaseModelConfig:
    def build_emulator(self, network, *, data, target) -> Emulator:
        return Emulator.for_data(network, data, target=target)   # the default, as today
```

This removes the re-wrapping from six ports' scripts. Otter's date input becomes a one-line
`build_emulator` override that returns its `Emulator` subclass. It also replaces the
`# type: ignore[override]` a subclass of `SamudraConfig` needs today to return a network other
than `Samudra`. The U-Net's fields (`last_kernel_size`, `pad`, `add_3d_coordinates`) move from
`BaseModelConfig` to `SamudraConfig`, so other models don't have to refuse them.

Declaring step inputs such as the date on the network instead of the emulator was considered and
left out: with this hook it costs one line, while a `Network.inputs` attribute would need every
emulator and loader path to read it.

**1.2 `Rollout` exposes its loop as hooks.** The loop stays in one place, and a subclass
overrides only the step it changes:

```python
class Rollout(Objective):
    def start(self, emulator, batch) -> RolloutState: ...              # replay: start from stored states
    def label(self, index, state, prediction, step) -> Tensor: ...     # error persistence
    def step_terms(self, index, state, prediction, step) -> Terms: ... # LSTM consistency
    def rollout_terms(self, states, predictions, batch) -> Terms: ...  # band bias
```

`Terms` is a mapping from names to weighted scalars. The loss is their sum, and every term is also
logged under its name (1.3). A term is something the optimizer minimizes; a metric (1.3) is only
observed. Error persistence shrinks to about ten lines, and band bias, replay and the LSTM
consistency loss each to one override.

Two objectives still don't combine automatically. If a recipe needs both, such as error persistence
with band bias, it composes them in a subclass. A general way to combine objectives waits until a
second recipe needs one. Loss terms made inside a network, such as Otter's load-balancing loss, also
wait: one optional configuration of one experiment needs them, and carrying them out of `predict` would put a training concern
into the emulator's inference interface.

**1.3 Named metrics reach logging, checkpoints and selection.** This has three parts:

- `TrainBatchOutput` gains `metrics: dict[str, Tensor]`, averaged across ranks like the loss.
- Validation can return named metrics too.
- `Checkpoint` and `WandBLogging` run after the config's callbacks, so the metrics those callbacks
  add are logged and can select checkpoints.

`validation_score` then names any logged metric, for example `val/denoising_loss` or `val/crps`,
instead of choosing from a fixed set of three.

**1.4 The objective can supply one-step validation.** An optional
`Objective.validation_loss(emulator, batch)` defaults to today's one-step loss. The diffusion
objective returns its denoising loss, which is cheap. An ensemble objective returns the CRPS.

A diffusion objective calls `emulator.network` directly, because `predict` samples. That isn't
proposed as a gap: a diffusion objective and a diffusion model are designed as a pair, and a
generic "training forward" method would be a second path every emulator has to keep in sync.

**1.5 An objective sees the curriculum and the run.**

- `ObjectiveConfig.check(curriculum)` runs when the train config is validated, so a rollout length
  or schedule that can't work fails before any job starts. It receives the curriculum, the thing an
  objective depends on, rather than the whole run's config. A loss config declares
  `dynamic: ClassVar[bool]`, which replaces the class check.
- Objectives and callbacks receive a `TrainContext` with the epoch, the global step, the rank, the
  world size and the run's seed.
- `after_batch` receives the batch's progress, which says whether the optimizer stepped. That
  lets JEPA's teacher update run once per optimizer step and work with gradient accumulation.
- Objective state is saved and restored per rank when an objective asks for it (replay's
  buffers).
- `samudra` exports `ModelBatch` and `TrainBatchOutput` (it already exports `RolloutStep` and
  `RolloutState`), and `Terms` once 1.2 lands. `Emulator.advance_history` becomes public.

**1.6 Later: randomness and ensembles.** Two ports needed these. They wait until a CRPS or
diffusion model (an "arm" of those experiments) has trained, but their shape should follow one
idea: what `predict` returns is a sample from the model's forecast distribution. A deterministic model's
distribution has a single value, so one sample is all of it; CRPS and diffusion models draw
several. A batch of members is then an empirical distribution, and MSE and CRPS are both scores of
a distribution against the truth. Evaluation and checkpoint selection would treat deterministic and
probabilistic models the same way, without special cases. Otter's own forecasting model is built
this way: it returns a `Distribution`, and its deterministic models return a `Delta`.

The API that follows: `start`, `step` and `forecast` take a `generator`; `forecast(members=M)` runs
an ensemble; and `samudra eval` reports the ensemble-mean RMSE, the spread-to-error ratio and the
CRPS.

**1.7 Trainer settings any network gets.** These are small, and each is a property of the trainer
rather than of a model:

- `precision: bf16` on the trainer, which runs the objective's forward pass under autocast. `type: samudra` keeps
  `use_bfloat16`, which narrows autocast to the U-Net, and a network can still opt out locally.
- `ddp: {find_unused_parameters: true}`, off by default because it costs a pass over the graph.
- Schedules that work with several parameter groups. Optionally, a schedule may step per optimizer
  step instead of per epoch.

**Not proposed (YAGNI until a second experiment needs it):**

- state carried through `UNetBackbone.decode` (the LSTM memory cells);
- per-sample loss weights (the diffusion port avoids them with the unit-weight form of the EDM
  training loss);
- a teacher network, or an EMA the objective can run (JEPA keeps its own);
- forcing over the predicted interval as well as at the input times (JEPA). A heat corrector
  (2.6) would want it too, and 2.4's intervals make it well posed, so it is the first thing to add
  when a second user appears.

## Category 2: the library has no model of the ocean it emulates

### Evidence

| Gap | Ports that hit it | What they had to do |
| --- | --- | --- |
| No cell areas in the step context | error persistence, band bias, CRPS, diffusion, JEPA, Otter | rebuild cos(latitude) from 1-D axes, which is wrong on tripolar and LLC grids |
| Coordinates reach a model as 1-D axes | JEPA, Otter | position features that are right only on rectilinear grids |
| Sources carry no cell measures (`areacello`, `ocean_fraction`, `dz`) | heat closure | read the Python loader's internal dataset; supply a separate geometry file for the Rust loader |
| `DataLayout.dz` is a hardcoded table | heat closure | it ignores the store's thicknesses and partial bottom cells (#973) |
| No channel lookup by variable and level | band bias | parse `thetao_<k>` out of channel names |
| Physical units are out of reach | band bias, heat closure | refuse multi-source training to find the right statistics; decode to states and back by hand |
| A step knows the time it predicts, not its interval | heat closure, JEPA | rebuild step lengths (5 or 6 days) from the time axes |
| A batch doesn't say which samples it holds | band bias, replay | refuse multi-source training; seed replay from the objective |
| Blocks inside the U-Net see only features | axial attention, CRPS, diffusion, Otter | attend over land; pass noise through state shared around the U-Net call |
| Per-block activation checkpointing can't replay conditioning | CRPS, diffusion | checkpoint the whole U-Net call instead |
| Norm factories can't be set from config | CRPS, diffusion | swap the built norms after the U-Net is built |
| U-Net levels don't report their grid sizes; masks aren't coarsened per level | Otter | repeat the pooling arithmetic; max-pool the mask in every level |
| No step after the target where a correction can see the forcing | heat closure | override `predict`, decode, correct and re-encode |

The domain concepts these gaps ask for already exist in the library, on the analysis side.
`samudra.invariants.conservation` defines area and volume weights and heat and salt content,
`samudra.metrics.kernels` has area-weighted means, and `samudra.invariants.geometry` checks areas
and thicknesses, all on `xarray` objects read from the stores. The training side, on tensors, has
only the masks.

### Proposal

**2.1 A step context composes the grid, the variables and the units.** Today a network, loss or
objective receives `ctx`, a `BatchGrid`: the land mask of the predicted channels and the 1-D
latitude and longitude axes of the input and output grids. Rather than add fields to `BatchGrid` one
gap at a time, `ctx` becomes a `Context` that composes it with the other things every step of a
batch shares:

```python
@dataclass(frozen=True)
class Context:
    """What every step of a batch shares."""
    grid: BatchGrid          # the land masks and resolutions, unchanged
    geometry: Geometry       # cell areas, 2-D coordinates, thicknesses, ocean fraction (2.2)
    variables: Variables     # what each channel is (2.3)
    normalizer: Normalizer   # physical and normalized units, per channel (2.3)

    def coarsened(self, factor: int) -> "Context": ...   # for a U-Net level (2.5)
```

Each part changes for its own reasons, and a new need becomes a new part, not a new field on the
masks. `BatchGrid` and `Geometry` together are the RFC's `Grid`; keeping them as separate parts
leaves every reader of the masks unchanged except for the path (`ctx.grid.label_mask`). The context
comes from the data, one per source, and travels by reference, so it costs nothing per batch; its
coarsened versions (2.5) are computed once per source and cached. Anything that varies per sample
belongs on the batch or its steps (2.4), not here.

**2.2 `Geometry`: where the cells are and how big they are.** It holds 2-D latitude and longitude,
cell area, layer thickness per cell (including partial bottom cells) and ocean fraction, all read
from the store and never broadcast from 1-D axes. Cell volume follows from those. The losses'
reductions gain an area-weighted option that reads `ctx.geometry`. On the data side, sources expose
these measures, `to_xarray_dataset` keeps fields that have a depth axis, `DataLayout.dz` comes from
the store, and the true cell volumes (#973) are published as a static field.

`Geometry` can convert itself to an `xarray.Dataset` with the names the analysis code already
reads (`areacello`, `ocean_fraction`, `dz`). That keeps today's metrics and invariants as they are
while giving training and analysis one source of geometry. Sharing the definitions of heat and salt
content between them, and settling the two heat capacities (#975), can follow later without a
rewrite.

**2.3 `Variables` and `Normalizer`.** These are the RFC's objects, landed in their smallest form.
`Variables` describes each channel as a variable, a level and a kind (prognostic, forcing or
static), with its units and its mask: `ctx.variables.index("thetao", level=3)` replaces parsing
channel names. `Normalizer` converts between normalized and physical units with the source's own
statistics, so a loss or correction in physical units works with any number of sources. Both wrap
what exists (`DataLayout` and the per-source statistics) rather than replace it.

**2.4 Steps know their time interval; batches know their samples.**

- Each `RolloutStep` carries the interval it covers, as start and end times per sample. OM4's
  values are 5-day means, so a step is an interval rather than an instant. The step length (5
  days, or 6 across a leap-year boundary) follows from it, and so does the question of which
  forcing covers the predicted step. The Rust loader can't supply times today, which the Otter port's
  cluster run hit, so this needs a loader change.
- `ModelBatch` gains `samples`, the source and window index of each sample, which the emulator
  never sees. It records where a sample came from, and it is what replay needs (3.1).

**2.5 Each U-Net level gets its own context, and conditioning is separate.** A block in the U-Net's
third level works on a 45 × 90 map, so it needs the land mask and cell areas at that resolution, not
the 180 × 360 ones. Today nothing provides them, so Otter max-pools the mask in every level. Instead,
the U-Net hands each level `ctx.coarsened(factor)`. Coarsening keeps what the project's invariants
require to be conserved across resolutions: cell areas add up, ocean fraction is area-averaged so
ocean area is conserved, and a coarse cell is wet if any of its cells is. Each level (`DownLevel`,
`MiddleStage`, `UpLevel`) reports its grid size for a given input grid.

Conditioning is a separate argument. It carries the per-call signals a block may respond to, such
as a diffusion noise level or ensemble noise, and nothing about the grid:

```python
class Block(Protocol):
    def forward(self, x, ctx: Context | None = None, cond: Any = None) -> Tensor: ...
```

`UNetBackbone.forward`, `encode` and `decode` pass both through, and per-block checkpointing replays
them. A norm factory can return a conditional norm, `norm(x, cond)`, and norm types are registered,
so `core_block.norm` can name one in YAML. Blocks that need neither keep working as they are. With
this, axial attention and Otter's Swin blocks can mask land, and CRPS and diffusion lose their
shared state and their whole-U-Net checkpointing.

**An acceptance test for 2.5 and Rule A.** Rule A is a rule we adopted while reviewing the U-Net's
stage API (#1119, #1120): a module keeps the builders it was made from, so code can build more of
the same parts. Otter's network maps onto Samudra's U-Net almost piece for piece:

- its tokeniser is `embed`;
- a level of Swin blocks is `create_block`;
- patch merging is a level's `downsample`;
- its transposed convolution is the upsampler;
- concatenation plus a 1×1 convolution is a level's `merge`;
- un-patchifying is `head`.

Two things stop it today. Blocks can't see the land mask (2.5), and the backbone takes one
`downsampling_block` instance shared by every level, where a learned patch-merging convolution needs
its own weights per level. Applied here, Rule A means the backbone takes builders for its block,
downsample, upsample and merge. If 2.5 and Rule A can rebuild Otter as a `Samudra`, keeping its land
masking and without copying the U-Net loop, the seams are general.

**2.6 Correctors: adjustments applied to each prediction.** `Emulator.step` already adjusts every
prediction: it zeroes land in the network's output before the target decodes it. A corrector
generalizes that. It is a registered type, listed in the model config, that adjusts a prediction
after the target has turned the network's output into a state:

```python
class Corrector(Protocol):
    def __call__(self, prediction, step: RolloutStep, state: RolloutState, ctx: Context) -> Tensor:
        """The corrected prediction, from the step's forcing and interval, the input state and the grid."""
```

`step` becomes network → land mask → target → correctors, and a corrector leaves land as the
target set it. Correctors run in training as well as in forecasts, so gradients flow through them.
They see what a budget needs: the step's forcing (today, at the input times) and its interval, the
input state, the geometry, and physical units through the normalizer.

Ai2's `fme` library, which ACE and SamudrACE run on, calls this a corrector.
`fme.core.corrector.ocean` includes an ocean heat content correction that scales predicted
temperature by one uniform factor, so the change in heat content over a step equals the surface
heat flux. It also includes salt-content, sea-ice and positivity corrections. Each is a few lines
against this protocol. The heat closure port (#1141) becomes a corrector plugin rather than an
emulator subclass, and keeping corrections in plugins keeps them out of the core models.

## Category 3: an objective can't read the data it wants

Replay and JEPA's best configuration restart rollouts from the model's own stored states, so they need the
true states and forcing that follow a chosen time. The replay port showed this is possible on
`main` (the claim in #1139 that it can't be done was too strong), but only through four internal
calls and with a second read of every replayed row.

| Gap | Ports that hit it | What they had to do |
| --- | --- | --- |
| No public way to read a chosen window | replay, JEPA | rebuild the loader's read path from `TorchTrainDataset`, `collate_host_batches` and `to_model_batch` |
| The loader's samplers can't be chosen | replay | read replayed rows twice, synchronously, inside the training step |
| A split is one interval; normalization comes from the released statistics | JEPA | can't hold a decade out, or fit anomalies on the training years |
| An epoch is every window | JEPA | rescale epochs by hand |

**3.1 Proposed now:** a public `OceanData.read(window, indices, device)`. With the batch's
`samples` (2.4), it lets #1046's replay become a plugin with one read path. Choosing the loader's
sampler, splits made of several intervals, and batches per epoch wait until replay has shown it
helps.

## Order of work

Each step is a small PR. After each, update the ports to drop the code it replaces and record the
lines removed:

1. The public batch types (1.5), `build_emulator` and the U-Net fields' move (1.1), the callback
   order with named metrics (1.3), and the trainer settings (1.7).
2. `Rollout` hooks with `Terms` and its export (1.2), objective-supplied validation (1.4), and the objective's view
   of the curriculum and the run (the rest of 1.5).
3. `Context` with `Geometry`, `Variables` and `Normalizer`, and area-weighted losses (2.1–2.3). This
   touches `data/` too.
4. Time intervals on steps and samples on batches, including the Rust loader's times (2.4), then
   correctors (2.6), which use both.
5. Per-level contexts and conditioning through the U-Net, with registered norm types and
   per-level builders (2.5, Rule A), accepted when Otter can be rebuilt as a `Samudra`.
6. Window reads (3.1).
7. Later: generators and ensembles (1.6).

## Out of scope here

- **Sharing heat and salt content between training and analysis.** `Geometry.to_xarray()` (2.2)
  makes this a later, separate change, together with settling the two heat capacities (#975).
- **Growing a trained model** (axial attention, CRPS, LSTM, heat closure, Δ-norm 2→2): fine-tunes
  load weights strictly and can't be preempted; adding to a level renames its parameters;
  `start_as_identity` exists only on `ConvNeXtBlock`.
- **Configs that build on other configs or on earlier runs** (Δ-norm 2→2, error persistence, LSTM,
  heat closure, Otter, axial attention): there is no `extends:` or override on include, `!include`
  can't name a bundled preset, `--model=@file` merges rather than replaces, eval can't start from a
  run directory, and a fine-tune's base run is a hand-written path.
- **Plugin plumbing** (all ten): plugins load only by module name on `PYTHONPATH`, and can't be
  named on the command line; `plugin_sources` records no version or hash; the mock test data isn't
  public; there is no public checkpoint loader.

## Questions for review

1. Should `Terms` (1.2) replace `loss_per_channel` in `TrainBatchOutput`, or sit beside it? The
   dynamic loss and the logs read per-channel losses today.
2. Should blocks take `ctx` and `cond` as keyword arguments on `forward` (2.5), or should blocks that
   use them declare it, so the U-Net passes them only to those blocks?
3. Should `Geometry` and the data changes behind it (2.2) land in `samudra` and `data/` together, or
   `samudra` first, reading what the stores already hold?
4. Should correctors (2.6) work in normalized units and convert through the normalizer when they
   need physical ones, or always see physical units as `fme`'s do?
