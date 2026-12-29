<!--
SPDX-FileCopyrightText: 2026 Samudra Authors

SPDX-License-Identifier: Apache-2.0
-->

# Extension seams: what ten experiment ports found

**Status:** proposal, for review. It builds on the [library RFC](library-rfc.md) and the type
registries (#1126, #1127, #1128, #1132).

To test the library's design, ten experiments were written on `main` as standalone scripts. Each
script imports only `samudra`, and none shares code with another. So whenever two scripts repeat
the same code, or a script copies code out of the library, that marks a gap in the library. Each
script marks these places with a `# Library gap:` comment and lists them in its README.

The ports were written in parallel, so no port saw another's gaps. This note collects all of them
and checks each claim against `main` at d859ba825. It then groups
the gaps by the seam that would close them and proposes those seams. The aim is to close each
category of gap, not to patch each gap one at a time.

| Experiment | PR | What it needed from the library |
| --- | --- | --- |
| LSTM vs Samudra 2: memory cells, a latent LSTM, a rolled U-Net | #1135 | memory carried across steps; a consistency term in the loss |
| Δ-norm 2→2, a step curriculum and a fine-tune | #1136 | nothing new: it is config only |
| Axial attention in the U-Net | #1137 | new blocks added to the U-Net's stages |
| Error-persistence labels, snap-back fine-tunes, multiscale loss, band bias | #1138 | a new label per step; a term over the whole rollout |
| Pure JEPA | #1139 | dynamics in a latent; a teacher network; several loss terms |
| CRPS ensemble | #1140 | noise inside the network; an ensemble inside the objective; ensemble scores |
| Heat budget closure | #1141 | cell areas and volumes; the forcing after the target |
| Replay buffer | #1142 | rollouts that start from stored states |
| Conditional diffusion | #1143 | training and inference that differ; a sampler inside `predict` |
| Otter's Swin U-Net in place of Samudra's | #1145 | a network that isn't a U-Net; the date as an input; an auxiliary loss; Otter's optimizer and bf16 |

## What already fits

Most of what these experiments need already fits, and the proposals below keep it that way:

- **A new model is a config subclass** that overrides `build_network`, plus a YAML file per arm.
  All ten train with `samudra train` and evaluate with `samudra eval`. JEPA, diffusion and Otter
  need no command-line tool of their own.
- **Overriding `predict` covers every new kind of inference:** memory (LSTM, JEPA), sampling
  (CRPS, diffusion) and a physics constraint (heat closure). `forecast`, rollout validation and
  `samudra eval` then run unchanged.
- **A network that isn't a U-Net drops in.** Otter's Swin transformer reuses Samudra's emulator,
  targets, data, losses, trainer and EMA without changes.
- **An objective is a small class, and so are optimizers and schedules.** Each of the six feature
  PRs these experiments depended on (#1046, #1067, #1079, #1081, #1084, #1087) fits as a plugin on
  `main`. Otter's Muon + AdamW optimizer is a registered plugin of under 100 lines.
- **The U-Net's named stages** (#1120) let models be built out of the control's own parts, while
  keeping its parameter names.

## How the gaps group

Each row is one seam; the count is how many of the ten PRs hit a gap it would close.

| Seam | Ports | Proposal |
| --- | ---: | --- |
| Geometry in the step context: cell areas, 2-D coordinates, thickness, step length, source | 6 | 2.1 |
| A model config chooses its emulator, and doesn't inherit U-Net fields | 6 | 1.1 |
| Named loss terms and metrics reach logging and checkpoint selection | 5 | 1.3 |
| Hooks in the rollout loop | 3 | 1.2 |
| Conditioning reaches blocks and norms inside the U-Net | 4 | 2.3 |
| An objective sees the run: curriculum checks at load time, epoch, rank, seed, optimizer steps | 4 | 1.5 |
| Public batch and rollout types | 3 | 1.5 |
| Trainer settings any network gets: precision, DDP, per-step schedules | 1 | 1.7 |
| Objective-supplied validation | 2 | 1.4 |
| Randomness and ensembles in `forecast` and eval | 2 | 1.6 (later) |
| Reading a chosen window of training data | 2 | 3.1 |
| Growing a trained model; configs that build on configs; plugin plumbing | 2–10 each | out of scope here |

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
| `ModelBatch`, `TrainBatchOutput` and `_advance_history` aren't public | LSTM, error persistence, replay, JEPA | import from internal modules |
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

**1.1 A model config chooses its emulator, and carries only its own fields.** `BaseModelConfig`
gains a hook that its `build` calls:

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
left out: with 1.1 it costs one line, and every alternative adds more surface than it removes.

**1.2 `Rollout` exposes its loop as hooks.** The loop stays in one place, and a subclass
overrides only the step it changes:

```python
class Rollout(Objective):
    def start(self, emulator, batch) -> RolloutState: ...              # replay: start from stored states
    def label(self, index, state, prediction, step) -> Tensor: ...     # error persistence
    def step_terms(self, index, state, prediction, step) -> Terms: ... # LSTM consistency
    def rollout_terms(self, states, predictions, batch) -> Terms: ...  # band bias
```

`Terms` is a mapping from names to weighted scalars. The total loss is their sum. Every term is
also logged under its name, which feeds into 1.3. Error persistence shrinks to about ten lines,
and band bias, replay and the LSTM consistency loss each to one override.

A network can produce terms too, such as Otter's load-balancing loss. For that, `predict` returns a
`Prediction(output, memory, terms)` dataclass instead of an `(output, memory)` tuple, and
`Rollout` adds the network's terms to its own. This changes every `predict` override, so it should
land before the freeze if at all (question 1 below).

Two objectives still don't combine automatically. If a recipe needs both, such as error persistence
with band bias, it composes them in a subclass. We should add a general way to combine objectives
only once a second recipe needs one.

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

**1.5 An objective sees the run.**

- `ObjectiveConfig.check(run)` runs when the train config is validated, with the curriculum and
  the rest of the run's settings, so a rollout length or schedule that can't work fails before any
  job starts. A loss config declares `dynamic: ClassVar[bool]`, which replaces the class check.
- Objectives and callbacks receive a `TrainContext` with the epoch, the global step, the rank, the
  world size and the run's seed.
- `after_batch` receives the batch's progress, which says whether the optimizer stepped. That
  lets JEPA's teacher update run once per optimizer step and work with gradient accumulation.
- Objective state is saved and restored per rank when an objective asks for it (replay's
  buffers).
- `samudra` exports `ModelBatch`, `RolloutStep`, `TrainBatchOutput`, `RolloutState` and `Terms`.
  `Emulator.advance_history` becomes public.

**1.6 Later: randomness and ensembles.** These follow from 1.1–1.5 and the RFC already plans them.
`start`, `step` and `forecast` would take a `generator`; `forecast(members=M)` would run an
ensemble; `samudra eval` would report the ensemble-mean RMSE, the spread-to-error ratio and the
CRPS; and losses would take an optional member axis. Two ports needed this. I'd wait until the
CRPS or diffusion arm has trained before fixing its shape.

**1.7 Trainer settings any network gets.** Only Otter hit these, but they are small, and each is
a property of the trainer rather than of a model, so every new network would otherwise repeat them:

- `precision: bf16` on the trainer, autocasting the objective's loss. `type: samudra` keeps
  `use_bfloat16`, which narrows autocast to the U-Net, and a network can still opt out locally.
- `ddp: {find_unused_parameters: true}`, off by default because it costs a pass over the graph.
- Schedules that work with several parameter groups. Optionally, a schedule may step per optimizer
  step instead of per epoch.

**Not proposed (YAGNI until a second experiment needs it):**

- state carried through `UNetBackbone.decode` (the LSTM memory cells);
- per-sample loss weights (diffusion avoids them with EDM's unit-weight form);
- a teacher network, or an EMA the objective can run (JEPA keeps its own);
- a hook after the target that sees the forcing (heat closure works by overriding `predict`, at a
  float32 round-trip cost of 1e-8 of the budget);
- forcing over the predicted step as well as the input times (JEPA).

## Category 2: modules and losses can't see the grid

### Evidence

| Gap | Ports that hit it | What they had to do |
| --- | --- | --- |
| No cell areas in the step context | error persistence, band bias, CRPS, diffusion, JEPA, Otter | rebuild cos(latitude) from 1-D axes, which is wrong on tripolar and LLC grids |
| Coordinates reach a model as 1-D axes | JEPA, Otter | position features that are right only on rectilinear grids |
| Sources carry no cell measures (areacello, ocean_fraction, dz) | heat closure | read the Python loader's internal dataset; supply a separate geometry file for the Rust loader |
| `DataLayout.dz` is a hardcoded table | heat closure | it ignores the store's thicknesses and partial bottom cells (#973) |
| A step knows the time it predicts, not its length | heat closure | rebuild step lengths (5 or 6 days) from the time axes |
| A batch doesn't say which source it came from | band bias | refuse multi-source training |
| No channel lookup by variable and level | band bias | parse `thetao_<k>` out of channel names |
| Blocks inside the U-Net see only features | axial attention, CRPS, diffusion, Otter | attend over land; pass noise through state shared around the U-Net call |
| Per-block activation checkpointing can't replay conditioning | CRPS, diffusion | checkpoint the whole U-Net call instead |
| Norm factories can't be set from config | CRPS, diffusion | swap the built norms after the U-Net is built |
| U-Net stages don't report their grid sizes | Otter | repeat the pooling arithmetic to fit a 15-cell attention window |

### Proposal

**2.1 The step context carries the grid's geometry, from the data.** `BatchGrid` gains:

- 2-D `cell_area` and `lat`/`lon`, read from the store, never broadcast from 1-D axes;
- `cell_thickness` (dz per cell, including partial bottom cells) and `ocean_fraction`, from which
  cell volume follows;
- `step_seconds`, the length of each sample's step;
- `source`, which source the sample came from.

The losses' existing reductions gain an area-weighted option that reads `cell_area`. On the data
side, sources expose these measures, `to_xarray_dataset` keeps fields that have a depth axis,
`DataLayout.dz` comes from the store, and the true cell volumes (#973) are published as a static
field. This is the category's correctness fix, and CLAUDE.md's rule about non-rectilinear grids
calls for it.

**2.2 Channel lookup.** `layout.index(variable, level=k)` and `layout.channels(variable)` replace
parsing names.

**2.3 Conditioning reaches the blocks.** `UNetBackbone.forward`, `encode` and `decode` take an
optional `cond`, a pytree (a noise embedding, a noise level, or the step context's mask and
coordinates). They pass it to each block's `forward(x, cond=None)`, and per-block checkpointing
replays it. A norm factory can return a conditional norm, `norm(x, cond)`. Norm types are
registered, so `core_block.norm` can name one in YAML. Each `UNetStage` reports the grid size it
runs at for a given input grid. With this, axial attention and Otter's Swin blocks can mask land,
and CRPS and diffusion lose their shared state and their whole-U-Net checkpointing. Blocks that
ignore `cond` don't change.

**An acceptance test for 2.3 and Rule A.** Otter's network maps onto Samudra's U-Net almost piece
for piece: its tokeniser is `embed`, a stage of Swin blocks is `create_block`, patch merging is a
level's `downsample`, its transposed convolution is the upsampler, concatenation plus a 1×1
convolution is a level's `merge`, and un-patchifying is `head`. Two things stop it today. Blocks
can't see the land mask (2.3), and the backbone takes one `downsampling_block` instance shared by
every level, where a learned patch-merging convolution needs its own weights per level. Rule A,
already agreed, says a module keeps the builders it was made from; applied here, the backbone takes
builders for its block, downsample, upsample and merge. If 2.3 and Rule A can rebuild Otter as a
`Samudra` with builders, keeping its land masking and without copying the U-Net loop, the seams are
general.

## Category 3: an objective can't read the data it wants

Replay and JEPA's best arm restart rollouts from the model's own stored states, so they need the
true states and forcing that follow a chosen time. The replay port showed this is possible on
`main` (the claim in #1139 that it can't be done was too strong), but only through four internal
calls and with a second read of every replayed row.

| Gap | Ports that hit it | What they had to do |
| --- | --- | --- |
| No public way to read a chosen window | replay, JEPA | rebuild the loader's read path from `TorchTrainDataset`, `collate_host_batches` and `to_model_batch` |
| A batch doesn't say which windows it holds | replay | seed the buffer from the objective; one source at one stride |
| The loader's samplers can't be chosen | replay | read replayed rows twice, synchronously, inside the training step |
| A split is one interval; normalization comes from the released statistics | JEPA | can't hold a decade out, or fit anomalies on the training years |
| An epoch is every window | JEPA | rescale epochs by hand |

**3.1 Proposed now:** a public `OceanData.read(window, indices, device)`, and a `windows` field on
`ModelBatch` (source and index per sample) that the emulator never sees. Together they let #1046's
replay become a plugin with one read path. Choosing the loader's sampler, splits made of several
intervals, and batches per epoch wait until replay has shown it helps.

## Order of work

Each step is a small PR. Each one is followed by updating the ports to drop the code it replaces,
and recording how many lines that removed:

1. The public types (1.5), `build_emulator` and the U-Net fields' move (1.1), the callback order
   with named metrics (1.3), and the trainer settings (1.7).
2. `Rollout` hooks with `Terms` and `Prediction` (1.2), objective-supplied validation (1.4), and
   the objective's view of the run (the rest of 1.5).
3. Geometry in the step context and in the sources, with area-weighted losses (2.1, 2.2). This
   touches `data/` too.
4. Conditioning through the U-Net, with registered norm types and per-level builders (2.3, Rule
   A), accepted when Otter can be rebuilt as a `Samudra`.
5. Window reads (3.1).
6. Later: generators and ensembles (1.6).

## Out of scope here

The ports also found three other categories of gap, which are tracked separately:

- **Growing a trained model** (axial attention, CRPS, LSTM, heat closure, Δ-norm 2→2): fine-tunes
  load weights strictly and can't be preempted; adding to a stage renames its parameters;
  `start_as_identity` exists only on `ConvNeXtBlock`.
- **Configs that build on other configs or on earlier runs** (Δ-norm 2→2, error persistence, LSTM,
  heat closure, Otter, axial attention): there is no `extends:` or override on include, `!include`
  can't name a bundled preset, `--model=@file` merges rather than replaces, eval can't start from a
  run directory, and a fine-tune's base run is a hand-written path.
- **Plugin plumbing** (all ten): plugins load only by module name on `PYTHONPATH`, and can't be
  named on the command line; `plugin_sources` records no version or hash; the mock test data isn't
  public; there is no public checkpoint loader.

## Questions for review

1. Should `predict` return a `Prediction(output, memory, terms)` dataclass (1.2)? It changes every
   `predict` override, so it is cheapest before the freeze. The alternative is a side channel for
   network terms, which Otter shows is awkward.
2. Should `Terms` (1.2) replace `loss_per_channel` in `TrainBatchOutput`, or sit beside it? The
   dynamic loss and the logs read per-channel losses today.
3. Is a `cond` pytree on every block (2.3) acceptable as an interface change, or should
   conditioning stay on a separate block protocol?
4. Should geometry (2.1) land in `samudra` and `data/` together, or `samudra` first, reading what
   the stores already hold?
