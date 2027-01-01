<!--
SPDX-FileCopyrightText: 2026 Samudra Authors

SPDX-License-Identifier: Apache-2.0
-->

# Observation training on the proposed API: a paper port

An experiment record, not intended to merge. It is held-out experiment 1 of the Extending Samudra design note
(`docs/design/extending-samudra.md`, #1144): the core of `samudra.observations` rewritten as one
plugin script, `obs_task.py`, against the API that note proposes. The ten earlier ports were the design's training set;
this one is part of its test set, because the design wasn't derived from it.

**`obs_task.py` does not run.** Much of the API it uses didn't exist when it was written; `train_obs.py` (next section) does. Its value is in two numbers and one list: how much code
the design removes, how much it doesn't, and where the design falls short.

## Update, January 2027: a runnable port, starting with the six-hour LLC task

The API this paper port anticipated has now landed: `Trainer` takes data and batches of a task's own type
(`TrainerData`, `TrainBatch`), `StepContext` extends by subclassing, and the rollout recipe is public. The port now
runs on it, starting with the most mature observation experiment: the six-hour task, coarsened LLC4320 plus daily
SST and SSH. Main's `samudra.observations` has no LLC source, so the reference is the task's latest recipe, on
`experiment/llc-obs-multistep-finetune` (#1179, at cb8156ea4), stacked on #1074, #1056 and #1037. #1179's README
records the recipe, its results and its provenance, and the day-30 rollout scores the port should match. The five-day
OM4 + observation task (monthly IAP profiles, monthly replay) follows, with `obs_task.py` below as its starting point.

- `train_obs.py` is the whole task in one module: the networks (the library's, with a configurable history and
  tasks), `ObsContext` (a `StepContext` with the batch's task and each channel's wet area), `ObservationEmulator`
  (the evolution network as a `sam.Emulator`, plus the initializer that makes the first state), `SnapshotEvidence`
  (the objective, written from the rollout recipe, which also keeps the replay pools), the data (the prepared
  archive, read as a `TrainerData` of `SnapshotBatch`es and `ReplaySlot`s), callbacks for validation and the
  post-training phase, and a `sam.Trainer` built around them. It covers the recipe's settings: whole states or
  increments scaled by the six-hour increment RMS (the library's `Increments` target), forecast losses in state or
  increment units, replay, training windows of any whole number of days, a start from another run's EMA weights
  (multi-step fine-tuning stages), and post-training. It loads the reference's checkpoints (`evolution.*` becomes
  `network.*`; the residual head's saved scale must equal the data's).
- `check_m0.py` and `check_m0.sbatch` check M0 against the reference's code on one checkpoint: for each source, a
  training window and, with replay on, the trajectory's next window continued from the reference's stored states.
  The windows must have the same checksums; the loss, its parts (forecast, completion, reconstruction), a few
  gradient norms and the final states must match, in fp32 to 1e-5 relative and under bf16 autocast to 1e-2; and the
  EMA weights a fine-tune starts from must load identically. Two runs: the base recipe's `main-3000.pt` (Beta job
  249899, replay on) and arm A's stage 6 (`msft-A-stage6/endpoint.pt`, 120-step windows).

What the runnable port found, beyond section (c):

1. **`Objective` is generic in its batch but not its emulator.** `loss(emulator: Emulator, batch: B)` can't say
   that the objective needs `ObservationEmulator.initialize`, so the port takes an `Emulator` and asserts.
2. **Validation assumes `OceanData`.** `Validates.validate` takes a `ModelBatch`, and the `Validation` callback
   refuses other data, so a task with its own batches writes its own callback (`SnapshotValidation`).
3. **Metrics must be reported on every batch.** Reconstruction exists only for LLC batches, so it can't be a
   declared metric; the port reports forecast and completion only.
4. **Masks by depth level.** `label_mask` comes from the geometry's masks per level, which can't say that LLC's
   velocity and tracer cells differ at the same level; `ObsContext` overrides it with each channel's mask.
5. **Loaders don't know the update boundaries.** `loaders(window, batch_size, ...)` isn't given the gradient
   accumulation, so a mix that switches source per optimizer update takes it as a setting of its own.
6. **No grid type for a regular latitude-longitude grid.** `GridType` has `gaussian`, `tripolar` and `llc`; the
   port's regular grid passes as `gaussian`, the only rectilinear one.
7. **`samudra train` builds `OceanData`.** Running this task from `samudra train`, the end state, needs a way for
   a config to name a task's own data.
8. **No public way to restart the EMA mid-run.** Post-training restarts it; the `PostTraining` callback replaces
   the trainer's private `_ema`.
9. **Replay reads data inside the objective.** The replay pool is objective state (it is checkpointed with the
   objective), so the loader can't know which window a replayed example needs; it yields a `ReplaySlot` and the
   objective reads the window itself, synchronously.

Not ported yet: W&B logging, the reference's per-window persistence metrics, the stage chain of multi-step
fine-tuning (each stage is a run with `init: {path: <parent>, weights: ema}`), and `rollout_eval.py`'s 30-day
scoring. Replay pools are per rank (the reference plans examples globally, so which states are replayed depends on
the GPU count here, not there).

## The task, briefly

Samudra's observation task learns the full ocean state (temperature, salinity and velocity at 19 depths, plus sea
surface height) from gridded observations that see only part of it.

- The *initializer* builds the first two states of a rollout from 19 five-day steps of sea surface temperature (SST)
  and height (SSH), where they were observed, plus the atmospheric forcing.
- The *evolution* network steps those states forward five days at a time.
- Each prediction is compared with what was observed through an *observation operator* H per source: SST and SSH at
  every step, masked where missing, and the IAP gridded temperature and salinity profiles as a calendar-month mean of
  the steps that overlap the month. OM4, a simulation, is a source whose H is the identity.
- Training windows are calendar months: six or seven five-day steps after 19 history steps. *Replay* continues a
  rollout into the next month from states cached when the previous month's window ended, so the model learns lead
  times up to a year without year-long rollouts.

## What the plugin contains

| Part | What it is | Registered as |
| --- | --- | --- |
| `SurfaceInitializer` | The initializer, as a distribution: a point mass, or a diagonal Gaussian (a second head for the log standard deviation). Optionally a *smoother*: it also sees the window's own observations. | (inside the model) |
| `Evolution`, forcing encoders, input adapters | Imported from `samudra.models.surface_initialized`, not copied | (inside the model) |
| `ObservationEmulator` | An `Emulator` whose `start` runs the initializer from step inputs (design 1.2) and whose `predict` runs the evolution network for the batch's source | model `surface_initialized_obs` |
| Observation operators | `surface_errors` (SST, SSH), `monthly_means` and `interior_errors` (IAP, by interval overlap, 2.4), `balanced_error` (H = I) | |
| Likelihoods | `fixed_weights` (today's 0.5/0.25/0.25 and 1.0) and `learned_gaussian` (an `nn.Module` with log R per source and target) | registry `obs_likelihood` |
| Priors | `simulation_gaussian`: one Gaussian per channel, from OM4's statistics, held fixed; KL weight warmed up from 0 by epoch | registry `obs_prior` |
| Step noise | A slot for model error, with no implementation | registry `obs_step_noise` |
| `ObservationEvidence` | The one objective, written from the 1.2 recipe: initializer terms, rollout, data term, optional KL, replay | objective `observation_evidence` |
| Sources | `daily_observations` (wraps `ObservationArchive.read_intervals`) and `simulation_as_observations` (wraps the library's `om4` source), combined by a 3.2 mixture | data sources |

## M0, M1 and M2 as configs

| Config | Likelihood | Initializer | Prior | Differs from the previous by |
| --- | --- | --- | --- | --- |
| `configs/m0.yaml` | fixed weights | point mass (`model.yaml`) | none | (today's training) |
| `configs/m1.yaml` | learned Gaussian, log R per source and target | point mass | none | `objective.likelihood` only |
| `configs/m2.yaml` | learned Gaussian | diagonal Gaussian (`model_gaussian.yaml`) | `simulation_gaussian`, warm-up 5 epochs | `objective.prior` and `model.initializer.distribution` |

M0 → M1 composed cleanly: one registered part swapped. M1 → M2 did not stay in the objective. The initializer's spread
is a network head, so it belongs to the model: forecasts need it to sample an ensemble, and checkpoints must carry it.
Putting the distribution in the objective would need the objective to own part of the initializer's network. Nothing
checks that a prior is paired with a Gaussian initializer until the first batch, because an objective config can't
see the model config (1.4's `check` receives only the curriculum).

The three files repeat 30 lines each, because a YAML file can't include another and override part of it (listed as out
of scope in the design note). `diff configs/m0.yaml configs/m1.yaml` shows only the objective.

### Three options raised in review

These test the design; the README takes no side on which is right.

1. **Filter or smoother** (`objective.initializer_view`, with `model.initializer.smoother: true` for the second). A
   variational bound is tight only when the initializer approximates the posterior given the window's observations;
   today's initializer sees only the past (a filter). As a smoother, the forecast branch's initializer also sees the
   window's SST and SSH, through a zero-initialized projection padded to seven steps; the initializer terms
   (completion, reconstruction) and every forecast use the filter view of the same network, with that input empty.
   - What `Emulator.start(**inputs)` must accept: inputs that are not the first step's (19 steps of history), and
     optionally inputs drawn from the window's *targets*. 2.4 keeps targets and inputs apart, and the objective has to
     turn targets back into inputs itself (`surface_series`). That works inside a loop written from the recipe; the
     library's own `forecast` would call `start` without them, which is what a filter needs.
   - A train/forecast asymmetry fits the API as one network with masking: `start` is the same call with fewer inputs.
     Two separate initializers would also fit (the objective calls one, `start` the other), but then nothing trains
     the forecast-time filter unless the objective adds a term for it. Either way, the processor trains from smoother
     states and forecasts from filter states.
2. **Model error** (`objective.step_noise`, a registered slot with nothing registered). With deterministic dynamics, a
   learned R can absorb forecast error as well as observation noise. An implementation would add noise to each step's
   state and return a KL term. It needs: a generator in `step` (1.5 proposes one), a place in the loop after each step
   (the recipe has one; `Emulator.step` doesn't), a proposal over the noise if it is inferred rather than drawn from
   its prior (then the latent is a noise sequence per window, as in weak-constraint 4D-Var), and replay entries that
   store the noise's state. None is in the design beyond the generator.
3. **Shared or separate dynamics** (`model.dynamics: shared | per_family`). Cheap: `per_family` builds one `Evolution`
   per source family in a `ModuleDict`, and `predict` picks by the batch's source. `shared` keeps today's design (one
   core, per-source input adapters and forcing encoders). With `per_family`, observations train only their own
   dynamics on observation batches, and each family's network gets no gradient on the other's updates, so multi-GPU
   training needs `find_unused_parameters` (1.6).

## (a) What replaces each module

Line counts are whole lines on `experiment/om4-obs-best` (which adds the scaled residual head, the post-training mix
and multi-month fine-tunes to `main`'s 6,239 lines). "Port" is lines of `obs_task.py`, after `ruff format`; "kept" is
code the port imports unchanged.

| Module (lines) | Replaced by | Port | Kept |
| --- | --- | ---: | ---: |
| `training.py` (596): sources, objective, sequential loop | the objective, written from the 1.2 recipe; `Trainer` | 270 | |
| `pipeline.py` (729): prefetch, DDP, global replay plan | `Trainer` and the loader (replay becomes per rank) | 0 | |
| `state.py` (233): optimizer, EMA, RNG, checkpoints | `Trainer`; objective `state_dict` per rank (1.4) | 25 | |
| `train.py` (279): CLI, W&B, signals | `samudra train` | 0 | |
| `config.py` (267) | registered configs (the model's is counted with `surface_initialized.py`); YAML | 58 | |
| `evaluate.py` (337): annual scoring | `Objective.validate` (1.3), named metrics | 58 | |
| `samples.py` (303): normalization, loads, losses | `Normalizer` (2.3); the `daily_observations` source | 150 | |
| `model_data.py` (438): OM4/CM4 calendar months | library `om4` source with 3.2 windows; `simulation_as_observations` | 75 | |
| `archive.py` (405) | reader kept; `trajectory`, `month_intervals` → 3.2 windows; `context_planes` → `Geometry` and a season helper; `fit_statistics` is data preparation | 15 | 73 |
| `intervals.py` (50) | step intervals (2.4) and `overlap` | 15 | |
| `losses.py` (175), and the losses in `samples.py` | `structured_visibility` kept; masked losses → `Geometry` reductions and the operators | 115 | 34 |
| `replay.py` (139) | kept: the pool, its entries, `states_at`; the objective draws, reads and stores | 45 | 139 |
| `sample_types.py` (71) | `ModelBatch`, `RolloutStep`, named targets (1.4, 2.4) | 0 | |
| `constants.py` (48) | `Variables` (2.3); kept while the networks import it | 8 | 48 |
| `surface_initialized.py` (557) | networks kept; `SurfaceInitializedModel` and its config → `ObservationEmulator` and its config; `HistoryInitializer` rewritten | 338 | 190 |
| (new) likelihoods, prior, step-noise slot | M1 and M2's parts, and their registries | 165 | |
| (new) imports, docstring, distributions | | 128 | |
| `native.py`, `native_om4.py`, `shared_era5.py` (362): Rust readers, ERA5 cache | the Rust loader, once it supplies step inputs (2.4); not ported | 0 | |
| `prepare.py`, `grid.py` (392): data preparation | not training code; belongs in `data/` | 0 | 392 |
| `campaign.py`, `qualify.py`, `qualify_scaling.py`, `runtime_estimate.py` (1,119) | dropped | 0 | |
| **Total (6,504)** | | **1,465** | **876** |

So the training path goes from about 4,630 lines (6,504, less 1,119 of tooling, 392 of data preparation and 362 of Rust
readers) to 1,465 in the plugin plus 484 kept and imported: about 1,950. 1,026 of the plugin's lines are code
(no blanks, comments or docstrings). The design note estimated 1,300–1,800. Without M1 and M2's parts (165 new
lines), the plugin is 1,300 lines, and 1,784 with the kept code: inside the estimate, at its top if the kept code
counts. The largest pieces are the objective (`ObservationEvidence` carries replay, two branches for observations and
simulations, and validation) and the data sources, which stay in the plugin because the library has no source of this
shape. The configs add 207 lines of YAML against 276 today.

What went away entirely is the training machinery: the sequential and pipelined loops, DDP sharding, prefetch,
checkpoint and EMA state, the CLI, and the run manifests (about 1,700 lines). What stayed is the science: the
operators, the initializer terms, replay, and reading the archive.

## (b) Every marked item, by design section

This table grades the design as proposed in December 2026, by that note's section numbers, not the API that landed.
Section (c) says which gaps are still open.

"Covers" means the design, as written, would remove the code; "awkward" means it would with a workaround or an
extension the doc doesn't state; "misses" means the doc doesn't address it.

| Section | Item | Verdict |
| --- | --- | --- |
| 1.1 | `build` returns the plugin's emulator | covers (today's `build` override already works) |
| 1.1 | `last_kernel_size`, `add_3d_coordinates` inherited and ignored; `pad` is an untyped `str` the networks need as a `Literal` | covers the first (moving U-Net fields); misses the second |
| 1.2 | the loop written from the recipe | covers. The recipe fit with one change: the first state comes from `emulator.initial(...)` then `start_from`, not `start`, because the KL needs the distribution |
| 1.2 | `start` takes step inputs | awkward: the initializer's inputs are 19 history steps, not the first step's inputs; the port uses `batch.start_inputs` |
| 1.3 | `TrainBatchOutput.metrics`; `validate`; `validation_score` naming a metric | covers |
| 1.3 | validation every 250 updates | misses: validation runs per epoch |
| 1.4 | `after_batch(progress)` with the epoch and `optimizer_stepped` | covers replay's example index (counted from micro-batches) and the update count |
| 1.4 | the prior's warm-up by epoch | awkward: `loss` doesn't receive progress, so it reads the epoch one batch late; and today's training counts updates, not epochs |
| 1.4 | `check(curriculum)` | covers lengths; misses checks across configs (prior needs a Gaussian initializer) |
| 1.4 | the run's seed through `build` | awkward: `ObjectiveConfig.build(loss, data)` has no seed; the port adds `seed=` |
| 1.4 | objective state saved per rank | covers, but see (c): today's pool is global |
| 1.4 | an `nn.Module` objective's `state_dict` overloads the protocol's | misses: learned R and replay pools share one method |
| 1.4 | public `ModelBatch`, `TrainBatchOutput` | covers |
| 1.5 | `generator` in `start` and `step` | covers |
| 1.5 | `Delta` named, no distribution type specified; `torch.distributions` can't take a generator | misses |
| 1.5 | `start` returns a sample; the KL needs the distribution | misses |
| 1.6 | `precision: bf16` | covers |
| 1.6 | `find_unused_parameters` for per-family dynamics, per-source log R, the smoother's unused projection | covers |
| — | objective parameters (log R) get AdamW's weight decay | misses: no parameter groups for an objective |
| 2.1 | `ctx.grid`, `ctx.geometry`, `ctx.variables`, `ctx.normalizer` | covers |
| 2.1 | `ctx.source` is an index; the names it indexes aren't in the context | misses |
| 2.1 | a batch must come from one source (per-source adapters pick one module per call) | misses |
| 2.2 | 2-D latitude and longitude for position features | covers |
| 2.2 | `geometry.integral` for masked means | awkward: today's means have per-step denominators from observation masks; 2.2's "fixed denominators from the masks" assumes static masks. The port integrates the mask itself |
| 2.3 | `variables.index(name, depth_level)`, `indices(name)` | covers |
| 2.3 | `Normalizer.normalize/denormalize` | covers |
| 2.3 | one normalization shared by every source (observation stats for observed channels, OM4's for the rest); the increment scale q from OM4's increment RMS over the shared std | misses: 2.3 normalizes each source with its own statistics |
| 2.3 | a target's channel layout (IAP has 28 rows: T and S at 14 depths) | misses: `Variables` describes the state, not targets (`target_rows`) |
| 2.4 | step intervals | covers, but the season phase needs the source's calendar, which tensor times lose; the port takes the phase as a second step input |
| 2.4 | named targets with masks; optional `label` | covers |
| 2.4 | a target's interval (a monthly mean over several steps) and its own scale | misses |
| 2.4 | the name: 2.4's "targets" collide with `samudra.targets` (`model.target: increments`) | misses |
| 2.4 | `batch.origins` | covers |
| 2.4 | no dense history for observations (`prognostic=None`) | awkward: 2.4 makes `label` optional but not the input history |
| — | residual units: a target's `loss_coordinates` can't express observation-space errors | misses: `loss_units` copies `experiment/om4-obs-best`'s rule |
| 3.1 | `read` keyed by origin, for replay | awkward: 3.1 reads by window and indices; replay needs reads by (origin, month) |
| 3.2 | a mixture cycling sources per optimizer update | awkward: the mixture's rule must know update boundaries, which the loader doesn't |
| 3.2 | calendar-month windows | covers fresh windows |
| 3.2 | `register_data_source` for a source with no canonical Zarr store | misses: sources are Zarr stores of canonical channels on one time axis |
| 3.2 | `windows_per_epoch` | misses: an epoch over a mixture has no natural size |
| 4.2 | loading today's checkpoints (`evolution.*` → `network.shared.*`; new Gaussian head) | covers |
| — | a plugin's own registries (`sam.registry.new_registry`), with the library's `type: ignore[type-abstract]` | works; undocumented |

## (c) What the design doesn't cover at all

These are the findings: each needs more than a small change to the design. Each ends with its status in January 2027,
against the landed API and `train_obs.py` (which runs the six-hour task only).

1. **Windows of different lengths in a batch.** A calendar month has six or seven steps, and a k-month window more. The
   port uses `batch_size: 1`, as today. Batching would need padded steps with a per-window step mask, through the
   loader, the recipe and every operator.
   *Open. The six-hour task's windows all have one length, so it doesn't arise there; the monthly task still needs it.*
2. **Targets with shapes unlike the state.** IAP is 28 channels at 14 of 19 depths; SST and SSH are one channel each;
   each has its own mask, scale and, for monthly means, its own time interval spanning several steps. 2.4 gives targets
   names and masks; it needs a channel layout, a scale and an interval too, and a name that doesn't collide with
   `samudra.targets`.
   *Open in the library. A task's own batch type and objective carry its targets; the six-hour task's are subsets of the
   state, so it doesn't need more. IAP will.*
3. **Inputs that are not per-step.** The initializer needs 19 history steps of surface, validity, forcing and season
   phase, and as a smoother the window's observations. 1.2's "`start` takes step inputs" doesn't say where these come
   from; the port invents `batch.start_inputs`. The observations inside a window are both targets and inputs.
   *Resolved by a task's own batch type, which carries the history. `Emulator.start` still takes a history of states,
   so `ObservationEmulator` adds `initialize` and makes `start` raise.*
4. **Per-source forcing widths.** Observations are forced by 8 ERA5 fields, OM4 by its own 3 (or by ERA5 at OM4's
   bins, read from another store). `OceanData` has one forcing layout; 3.2 mentions the widths but proposes nothing.
   *Possible with a task's own data; untested, because the six-hour task forces both sources with ERA5.*
5. **One normalization across sources.** The state must mean the same thing whichever source a window came from, so
   OM4 is normalized with the observation fit. 2.3's per-source `Normalizer` does the opposite.
   *Resolved: a task's own data normalizes as it needs.*
6. **Origin-anchored time bins.** A replayed month continues the original rollout's five-day bins, which don't start on
   the month's first day; the next month's first bin straddles the boundary and is recomputed. 3.2's rule anchors bins
   at each window's start. The port asks windows for `next_month()` and `bins()`; neither is in 3.2.
   *Open for the monthly task; six-hour windows continue by whole windows, so it doesn't arise.*
7. **Reading another source, or another window, mid-step.** OM4 windows borrow a random observed month's coverage as
   their initializer's mask; with `forcing_mode: shared_era5`, OM4 windows read ERA5 from the observation archive at
   OM4's bins; a replayed observation window reads both its continuation and its month's own window. The port puts the
   first two in a source that wraps the other (a source inside a source) and the third in the objective (synchronous
   reads, the loader's batch discarded). The design has mixtures, not composition.
   *Replay hits it in the six-hour task: the objective reads its windows itself (finding 9 above). Borrowed coverage
   and forcing are untested.*
8. **Distributed replay.** Today one global pool lives on rank 0, and a plan of the next update's examples (fresh or
   replayed, by source) is prefetched and sharded across ranks, so results don't depend on the GPU count. Per-rank
   pools (1.4) change which states are replayed as the GPU count changes. Nothing in the design plans examples across
   ranks.
   *Open. `train_obs.py` keeps a pool per rank, so on several GPUs it replays different states than the reference.*
9. **Phases within a run.** Today's post-training switches the source mix to observations, resets the EMA and the
   learning-rate schedule, keeps Adam's moments, and lengthens windows to 2, 3, 4 then 6 months. A curriculum stage
   sets only lengths and batch settings. The closest the library gets is a second `samudra train` with
   `finetune: true`, which resets Adam's moments (not ported; see below).
   *Ported in `train_obs.py`: the data switches the mix, a step schedule cools the rate, and a callback restarts the
   EMA through the trainer's private `_ema` (finding 8). Windows that lengthen by stage are separate runs.*
10. **Objective parameters with their own optimizer settings**, and **checks across configs** (objective × model).
    *Untested: M1 and M2 aren't built.*

## (d) How faithful is it to today's loss

The port intends M0 to equal `objective()` in `training.py` on `experiment/om4-obs-best`, with `model.residual:
increment_rms`. An equivalence check would load one checkpoint into both, feed both the same window, seed and cached
state, and compare the loss and each named part (`monthly_ts`/`iap`, `sst`, `ssh`, `forecast`/`state`,
`reconstruction`, `completion`) to a float32 tolerance, for four cases: a fresh observation month, a replayed
observation month (month 3, say), a fresh OM4 month, and a replayed OM4 month. Gradients with respect to a few
parameters would confirm the graph. Preconditions and known differences:

- **Checkpoint.** `SurfaceInitializer` keeps `HistoryInitializer`'s parameter names and input order; the emulator
  renames `evolution.*` to `network.shared.*` (4.2's loader maps them).
- **Area weights.** Today's losses weight by cos(latitude); `geometry.integral` uses the store's cell areas. On the
  1° Gaussian grid these differ slightly, so the check would set a cos(latitude) geometry, or accept a small
  tolerance.
- **Normalization.** The shared `Normalizer` must hold the observation fit (`observation_{means,stds}.zarr`); the
  surface and interior scales come from `statistics.npz`, as targets' `scale`.
- **Residual units.** `loss_units` reproduces q over its geometric mean, applied to forecasts only, as today.
- **Same draws.** `structured_visibility` takes the same seed; the replay draw and the coverage month come from
  different generators than today's single `state.rng`, so the check fixes them by hand.
- **Multi-month windows.** Today's post-training chains one-month objectives with gradients between months, each with
  its own initializer terms. The port rolls out one k-month window with initializer terms for its first month only,
  and doesn't recompute the straddling bin. The forecasts are identical (the dynamics are deterministic); the
  initializer terms differ.
- **Validation** reproduces the selection metric's definition (per-channel area-weighted RMSE over 29 channels,
  divided by the normalization std) but not `evaluate.py`'s code, so it needs its own check against
  `AnnualObservationEvaluator` on one trajectory.

## Dropped

From `obs_task.py`: campaign generation, qualification and scaling scripts, runtime estimates, run manifests (data and code hashes,
normalization proofs), the CM4 source, the Rust native readers, the ERA5 interval cache, and the post-training phase
(see (c) 9; `train_obs.py` ports it). The run manifests are the largest loss: they are how today's runs prove which data they read, and the
library's `plugin_sources` records less.

## Type checking

`uvx pre-commit run --files ...` passes every hook but mypy. Mypy reports 13 errors, all proposed names under
`sam.data` (`CalendarWindow`, `CalendarMonths`, `Origin`, `WindowSourceConfig`), `Window(rule=)` and the objective's
`build(seed=)`. It can't see the rest: `samudra`'s lazy `__getattr__` makes any `sam.X` an `Any`, and the port types
the context and batch as `Any` because `StepContext`'s proposed fields don't exist.
