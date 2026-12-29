<!--
SPDX-FileCopyrightText: 2026 Samudra Authors

SPDX-License-Identifier: Apache-2.0
-->

# Extension seams: what nine experiment ports found

**Status:** proposal, for review. It builds on the [library RFC](library-rfc.md) and the type
registries (#1126, #1127, #1128, #1132).

To test the library's design, nine experiments were written on `main` as standalone scripts. Each
script imports only `samudra`, and none shares code with another. So whenever two scripts repeat
the same code, or a script copies code out of the library, that marks a gap in the library. Each
script marks these places with a `# Library gap:` comment.

This note groups those gaps into two categories and proposes a small set of seams for each.
The aim is to close each category of gap, not to patch each gap one at a time.

| Experiment | PR | What it needed from the library |
| --- | --- | --- |
| LSTM vs Samudra 2: memory cells, a latent LSTM, a rolled U-Net | #1135 | memory carried across steps; a consistency term in the loss |
| Δ-norm 2→2, a step curriculum and a fine-tune | #1136 | nothing: it is config only |
| Axial attention in the U-Net | #1137 | new blocks added to the U-Net's stages |
| Error-persistence labels, snap-back fine-tunes, multiscale loss, band bias | #1138 | a new label per step; a term over the whole rollout |
| Pure JEPA | #1139 | dynamics in a latent; a teacher network; several loss terms |
| CRPS ensemble | #1140 | noise inside the network; an ensemble inside the objective; ensemble scores |
| Heat budget closure | #1141 | cell areas and volumes; the forcing after the target |
| Replay buffer | #1142 | rollouts that start from stored states |
| Conditional diffusion | #1143 | training and inference that differ; a sampler inside `predict` |

## What already fits

Most of what these experiments need already fits, and the proposals below keep it that way:

- **A new model is a config subclass** that overrides `build_network`, plus a YAML file per arm.
  All nine train with `samudra train` and evaluate with `samudra eval`. JEPA and diffusion need no
  command-line tool of their own.
- **Overriding `predict` covers every new kind of inference:** memory (LSTM, JEPA), sampling
  (CRPS, diffusion) and a physics constraint (heat closure). `forecast`, rollout validation and
  `samudra eval` then run unchanged.
- **An objective is a small class.** Each of the six feature PRs these experiments depended on
  (#1046, #1067, #1079, #1081, #1084, #1087) fits as a plugin on `main`. Each port recommends
  keeping it there and merging the small seams it needed, rather than the feature.
- **The U-Net's named stages** (#1120) let models be built out of the control's own parts, while
  keeping its parameter names.

## Category 1: the training path has no seam for "the same, plus a little"

### Evidence

| Gap | Ports that hit it | What they had to do |
| --- | --- | --- |
| `BaseModelConfig.build` always makes a plain `Emulator` | LSTM (×3), CRPS, diffusion, heat closure, JEPA | build the stock emulator, then move its network and target into their own class |
| `Rollout.loss` has no hooks | LSTM consistency, error persistence, band bias, replay | copy the ~30-line loop to change a label, add a term or change the starting state |
| An objective can't report metrics | error persistence, band bias, JEPA, replay, diffusion | write them to the text log or a CSV file |
| Config callbacks run after `Checkpoint` and `WandBLogging` | JEPA, error persistence, diffusion | their metrics reach neither, so they can't select checkpoints |
| `validation_score` is a fixed choice of three metrics | diffusion, CRPS | a stochastic model is ranked on a single sample |
| One-step validation is fixed | diffusion | it runs the full 35-call sampler on every validation batch |
| `ModelBatch`, `TrainBatchOutput`, `_advance_history` aren't public | LSTM, error persistence, replay | import from internal modules |
| An objective can't see the epoch, the rank or the run's seed | replay, JEPA | carry a schedule through curriculum stages; call `get_rank()` themselves |
| `step` and `forecast` take no random generator | CRPS, diffusion | the emulator keeps its own generator |
| `forecast` and `samudra eval` produce a single trajectory | CRPS, diffusion | each wrote its own ensemble loop and scores |

### Proposal

**1.1 A model config chooses its emulator.** `BaseModelConfig` gains a hook, used by its `build`:

```python
class BaseModelConfig:
    def build_emulator(self, network, *, data, target) -> Emulator:
        return Emulator.for_data(network, data, target=target)   # the default, as today
```

This removes the re-wrapping from six scripts. It also replaces the `# type: ignore[override]`
that a subclass of `SamudraConfig` needs today to return a network other than `Samudra`.

**1.2 `Rollout` exposes its loop as hooks.** The loop stays in one place, and a subclass
overrides only the step it changes:

```python
class Rollout(Objective):
    def start(self, emulator, batch) -> RolloutState: ...        # replay: start from stored states
    def label(self, index, state, prediction, step) -> Tensor: ... # error persistence
    def step_terms(self, index, state, prediction, step) -> Terms: ...  # LSTM consistency
    def rollout_terms(self, states, predictions, batch) -> Terms: ...   # band bias
```

`Terms` is a mapping from names to weighted scalars. The total loss is their sum. Every term is
also logged under its name, which feeds into 1.3. Error persistence shrinks to about ten lines,
and band bias, replay and the LSTM consistency loss each to one override. Two objectives still
don't combine automatically; if a recipe needs both, it composes them in a subclass. We should
add a general way to combine objectives only once a second recipe needs one.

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

**1.5 Training context and public types:**

- `samudra` exports `ModelBatch`, `RolloutStep`, `TrainBatchOutput` and `RolloutState`.
- `Emulator.advance_history` becomes public.
- Objectives and callbacks receive a `TrainContext` with the epoch, the global step, the rank, the
  world size and the run's seed. `BatchEnd.progress` already says whether the optimizer stepped,
  so a callback, not `after_batch`, is the right place for JEPA's teacher update. The docs should
  say so.

**1.6 Later: randomness and ensembles.** These follow from 1.1–1.5 and the RFC already plans them.
`start`, `step` and `forecast` would take a `generator`, `forecast(members=M)` would run an
ensemble, and `samudra eval` would report the ensemble-mean RMSE, the spread-to-error ratio and the
CRPS. Two ports needed this. I'd wait until the CRPS or diffusion arm has trained before fixing its
shape.

**Not proposed (YAGNI until a second experiment needs it):**

- state carried through `UNetBackbone.decode` (the LSTM memory cells);
- per-sample loss weights (diffusion avoids them with EDM's unit-weight form);
- a teacher network or replay sampler in the library (JEPA, replay; #1142 lists replay's three data
  seams separately).

## Category 2: modules and losses can't see the grid

### Evidence

| Gap | Ports that hit it | What they had to do |
| --- | --- | --- |
| No cell areas in the step context | error persistence, band bias, CRPS, diffusion, JEPA | rebuild cos(latitude) from 1-D axes, which is wrong on tripolar and LLC grids |
| Sources carry no cell measures (areacello, ocean_fraction, dz) | heat closure | read the Python loader's internal dataset; supply a separate geometry file for the Rust loader |
| `DataLayout.dz` is a hardcoded table | heat closure | it ignores the store's thicknesses and partial bottom cells (#973) |
| A step knows the time it predicts, not its length | heat closure | rebuild step lengths (5 or 6 days) from the time axes |
| A batch doesn't say which source it came from | band bias | refuse multi-source training |
| No channel lookup by variable and level | band bias | parse `thetao_<k>` out of channel names |
| Blocks inside the U-Net see only features | axial attention, CRPS, diffusion | attend over land; pass noise through state shared around the U-Net call |
| Per-block activation checkpointing can't replay conditioning | CRPS, diffusion | checkpoint the whole U-Net call instead |
| Norm factories can't be set from config | CRPS, diffusion | swap the built norms after the U-Net is built |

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
registered, so `core_block.norm` can name one in YAML. With this, axial attention can mask land,
and CRPS and diffusion lose their shared state and their whole-U-Net checkpointing. Blocks that
ignore `cond` don't change.

## Order of work

Each step is a small PR. Each one is followed by updating the ports to drop the code it replaces,
and recording how many lines that removed:

1. The public types (1.5), `build_emulator` (1.1), and the callback order with named metrics (1.3).
2. `Rollout` hooks (1.2) and objective-supplied validation (1.4).
3. Geometry in the step context and in the sources, with area-weighted losses (2.1, 2.2). This
   touches `data/` too.
4. Conditioning through the U-Net, with registered norm types (2.3).
5. Later: generators and ensembles (1.6).

## Out of scope here

The ports also found three other categories of gap. They are listed so they aren't lost:

- **Growing a trained model:** fine-tunes load weights strictly and can't be preempted; adding to
  a stage renames its parameters; `start_as_identity` exists only on `ConvNeXtBlock`.
- **Configs that build on other configs or on earlier runs:** there is no `extends:` or override on
  include, `!include` can't name a bundled preset, eval can't start from a run directory, and a
  fine-tune's base run is a hand-written path.
- **Plugin plumbing:** plugins load only by module name on `PYTHONPATH`, and can't be named on the
  command line; `plugin_sources` records no version or hash; the mock test data isn't public.

## Questions for review

1. Should `Terms` (1.2) replace `loss_per_channel` in `TrainBatchOutput`, or sit beside it? The
   dynamic loss and the logs read per-channel losses today.
2. Is a `cond` pytree on every block (2.3) acceptable as an interface change, or should
   conditioning stay on a separate block protocol?
3. Should geometry (2.1) land in `samudra` and `data/` together, or `samudra` first, reading what
   the stores already hold?
