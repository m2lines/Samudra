<!--
SPDX-FileCopyrightText: 2026 Samudra Authors

SPDX-License-Identifier: Apache-2.0
-->

# Extending Samudra: what ten experiment ports asked of the library

**Status:** accepted on 2026-12-29, with the decisions at the end of this note. It builds on the
[library RFC](library-rfc.md) and the type registries (#1126, #1127, #1128, #1132).

Sketches in the collapsed sections use the proposed names. They show the shape of the code, not
finished code.

To test the library's design, we wrote ten experiments against `main` as standalone scripts. Each
script imports only `samudra`, and none shares code with another. So whenever two scripts repeat
the same code, or a script copies code out of the library, that marks a gap in the library. Each
script marks these places with a `# Library gap:` comment and lists them in its README.

The ports were written in parallel, so no port saw another's gaps. This note collects all of them,
checks each claim against `main` at d859ba825, and groups them by the seam that would close them. A
*seam* is a place where a subclass, plugin or config can change the library's behaviour without
copying library code. The note then checks the cost each seam adds. The aim is a library that
handles the problem's inherent complexity (grids, budgets, ensembles, long rollouts) with as few
concepts of its own as possible.

| Experiment | PR | What it needed from the library |
| --- | --- | --- |
| LSTM vs Samudra 2: memory cells in the U-Net, an LSTM over a latent state, and a U-Net applied step after step to that latent | #1135 | memory carried across steps; a consistency term in the loss |
| Δ-norm 2→2: predicting increments scaled by their typical size (#1043), two input states to two outputs, with a fine-tune | #1136 | nothing new beyond config plumbing |
| Axial attention in the U-Net | #1137 | new blocks added to the U-Net's levels |
| Error-persistence labels, snap-back fine-tunes (training labels that pull rollouts back to the data), a multiscale loss, a per-depth-band bias penalty | #1138 | a new label per step; a term over the whole rollout |
| JEPA (a joint-embedding predictive architecture: dynamics learned in a latent space, trained against a teacher's encoding) | #1139 | dynamics in a latent; a teacher network; several loss terms |
| An ensemble trained with the CRPS (continuous ranked probability score), a score of a forecast distribution against the truth | #1140 | noise inside the network; an ensemble inside the objective; ensemble scores |
| Heat budget closure | #1141 | cell areas and volumes; a place after the target where a correction sees the forcing |
| Replay buffer | #1142 | rollouts that start from stored states |
| Conditional diffusion | #1143 | training and inference that differ; a sampler inside `predict` |
| Otter Weather's Swin-transformer U-Net (Diaconu et al. 2026, a fast medium-range weather model) in place of Samudra's | #1145 | a network other than Samudra's U-Net; the date as an input; an auxiliary loss; Otter's optimizer and bfloat16 (bf16) mixed precision |

Counts below are of PRs, not scripts: "error persistence" and "band bias" name two scripts in #1138,
and the LSTM PR holds three. One larger body of research code was not among the ports:
`samudra.observations`, the *observation task*, which trains Samudra on gridded satellite and
in-situ observations alongside simulations. It is held out to test the design (see the end of this
note), and the proposals cite it where it adds a need.

## What already fits

The library's machine-learning concepts are the right ones. Every port extended the object you
would expect, and none had to fork the trainer:

- **A new architecture is a network**, an `nn.Module` that the emulator wraps. Otter's Swin
  transformer reuses Samudra's emulator, targets, data, losses, trainer and exponential moving
  average (EMA) of the weights unchanged, and axial attention adds blocks to the U-Net's named
  levels (#1120).
- **New inference behaviour is a `predict` override:** memory (LSTM, JEPA), sampling (CRPS,
  diffusion) and a physical constraint (heat closure). `forecast`, rollout validation and
  `samudra eval` then run unchanged. All ten train with `samudra train`; none needs a command-line
  tool of its own.
- **New training behaviour is an objective:** labels, penalties, replay, denoising. Each of the six
  feature PRs these experiments depended on (#1046, #1067, #1079, #1081, #1084, #1087) fits as a
  plugin on `main`.
- **Optimizers and schedules are registered types.** Otter's optimizer (Muon, which orthogonalizes
  each matrix's update, plus AdamW) is a plugin of under 100 lines.

Where the ports struggled was the ocean itself. The step context a network or loss receives,
`samudra.StepContext`, is today an alias of `BatchGrid`: the land mask and 1-D latitude and
longitude axes, and nothing more. So five of the ten PRs rebuilt cell areas from cos(latitude),
which is wrong on OM4's tripolar grid and LLC4320's lat-lon-cap grid. The RFC already names the
missing concepts (`Grid`, `Variables` and `Normalizer`) and defers them. The ports show they are
needed now.

## How the gaps group

Each row is one seam, except the last, which bundles two categories tracked elsewhere. The count is
how many of the ten PRs hit a gap the seam would close.

| Seam | PRs | Proposal |
| --- | ---: | --- |
| A step context with the grid's geometry, variables and units | 6 | 2.1–2.3 |
| A model config chooses its emulator, and doesn't inherit U-Net fields | 6 | 1.1 |
| Named terms and metrics reach logging and checkpoint selection | 6 | 1.2, 1.3 |
| Conditioning reaches blocks and norms inside the U-Net | 4 | 2.5 |
| An objective sees the curriculum, its progress and the optimizer's steps | 4 | 1.4 |
| Steps that know their time interval; batches that know where their windows came from | 4 | 2.4 |
| A rollout loop that is easy to change | 3 | 1.2 |
| Public batch types | 3 | 1.4 |
| Randomness and ensembles | 2 | 1.5 |
| Reading a chosen window of training data | 2 | 3.1 |
| Mixing sources; windows that follow the calendar | 0 (the observation task) | 3.2 |
| Corrections applied to each prediction | 1 | 2.6 |
| Settings any network gets: precision, multi-GPU training, schedules over several parameter groups | 1 | 1.6 |
| A plugin's own registries | 0 (the observation task) | 1.7 |
| Configs that build on configs; plugin plumbing | 6–10 each | out of scope here |

Ensembles and correctors have only one or two ports behind them. They are proposed anyway because
probabilistic models and budget constraints are common in ocean and climate emulation; ACE and
SamudrACE (ACE, Ai2's atmosphere emulator, coupled to Samudra) already use correctors. The trainer
settings are small, and every new network would otherwise repeat them.

## Category 1: the training path has no seam for "the same, plus a little"

### Evidence

| Gap | Ports that hit it | What they had to do |
| --- | --- | --- |
| `BaseModelConfig.build` always makes a plain `Emulator` | LSTM (×3 scripts), CRPS, diffusion, heat closure, JEPA, Otter | build the stock emulator, then move its network and target into their own class; Otter subclasses `Emulator` for one line, `inputs = ("time",)`, and overrides `build` too |
| Every model config inherits the U-Net's fields (`last_kernel_size`, `pad`, `add_3d_coordinates`) | JEPA, Otter | reject non-default values by hand |
| `Rollout.loss` can't be changed in part | LSTM consistency, error persistence, band bias, replay | copy the ~20-line loop, with internal pieces, to change a label, add a term, or start from a stored state |
| A loss term made inside the network has no way out | Otter (mixture-of-experts load balancing) | pass it through a mutable list the objective sets and reads |
| An objective can't report metrics | error persistence, band bias, JEPA, replay, diffusion, Otter | write them to the text log or a CSV file |
| Config callbacks run after `Checkpoint` and `WandBLogging` | JEPA, error persistence, diffusion | their metrics reach neither, so they can't select checkpoints |
| `validation_score` is one of three fixed metrics | diffusion, CRPS | a stochastic model is ranked on a single sample |
| One-step validation is fixed | diffusion | it runs the full 35-call sampler on every validation batch |
| An objective config sees neither the curriculum nor the rest of the run | diffusion, replay, error persistence | a mismatched rollout length passes validation and fails at the first epoch; error persistence warns per stage; replay can't check its schedule |
| `TrainConfig` recognizes a dynamic loss (one that reweights channels by their recent error) by its class | error persistence (multiscale loss) | a plugin loss that wraps `DynamicLoss` slips past the check that rejects `validation_loss` scoring |
| `after_batch` runs after every micro-batch, without saying whether the optimizer stepped | JEPA | the teacher update guesses from cleared gradients, and refuses gradient accumulation |
| An objective gets no epoch or seed | replay, JEPA | carry a schedule through curriculum stages; keep a seed of its own |
| An update can't be skipped, or clipped one parameter group at a time | a multiscale LLC4320 model | train in loops of its own, beside the trainer |
| Objective state is saved from rank 0 only | replay | each rank's buffer is lost on resume |
| `ModelBatch`, `TrainBatchOutput` and `_advance_history` aren't public | LSTM, error persistence, replay | import from internal modules |
| Mixed precision is a `type: samudra` field | Otter | the network reimplements autocast |
| Multi-GPU training (DDP) is built without `find_unused_parameters` | Otter | drop-path and idle experts fail on more than one GPU, so both are off |
| `cosine_with_warmup` asserts one parameter group, and schedules step per epoch | Otter | register a warmup schedule of its own, warming up over whole epochs rather than Otter's 500 steps |
| `step` and `forecast` take no random generator | CRPS, diffusion | the emulator keeps its own generator |
| `forecast` and `samudra eval` produce a single trajectory | CRPS, diffusion | each wrote its own ensemble loop and scores |
| Losses have no ensemble axis; an objective gets its loss as an opaque callable | CRPS | the CRPS loss has two entry points, and the objective checks its type |

Two claims didn't hold up against `main`. A callback can already tell when the optimizer stepped
(`BatchEnd.progress.optimizer_stepped`); only the objective's `after_batch` can't. And clipping to
one gradient norm is already a setting (`grad_clip`); clipping each parameter group separately, or
skipping an update, is not (1.8, which defers both). A third gap is not one: an objective that needs the
rank can call `torch.distributed.get_rank()`, as any PyTorch code does.

### Proposal

**1.1 A model config chooses its emulator, and carries only its own fields.** In a YAML file,
`model:` describes an emulator: a network, a target, and the kind of emulator that runs them.
`BaseModelConfig` gains a method that its `build` calls:

```python
class BaseModelConfig:
    def build_emulator(self, network, *, data, target) -> Emulator:
        return Emulator.for_data(network, data, target=target)   # the default, as today
```

This removes the re-wrapping from the ports' scripts, and replaces the `# type: ignore[override]` a
subclass of `SamudraConfig` needs today to return a network other than `Samudra`. Until 2.4 moves
step inputs to the components that use them, Otter's date input is a one-line `build_emulator`
override that returns its `Emulator` subclass. The U-Net's fields (`last_kernel_size`, `pad`,
`add_3d_coordinates`) move from `BaseModelConfig` to the configs that read them (`SamudraConfig`;
the multi-resolution and mini models also read `add_3d_coordinates`, and the multi-resolution model
`pad`), so other models don't have to refuse them; a plugin that reads one of them, as JEPA reads
`pad`, declares it. `pad` also becomes a registered type rather than a string. Blocks already accept
a `Padding` module, which a grid's topology can subclass (tripolar, or an LLC face with its
neighbours), but a config can only name a mode string (`"circular"`, `"constant"`, `"reflect"`,
`"replicate"`); with a registry, `pad: {type: tripolar}` reaches every block, and the strings stay
as shorthands. Configs written today keep loading: a validator that runs before the fields are
checked drops the moved fields when they hold their defaults on a config that no longer reads them,
as `_migrate_old_settings` already does for retired fields, so the mini and multi-resolution presets
and saved run configs that set `last_kernel_size: 3` and `pad: circular` still load, and type
inference from fields still resolves.

<details>
<summary>Sketch: a model that picks its own emulator</summary>

```python
@sam.register_model("otter")
class OtterConfig(sam.BaseModelConfig):        # no U-Net fields to refuse any more
    dim: int = 192
    window: int = 15

    def build_network(self, spec):                # a sam.NetworkSpec (#1165)
        return SwinUNet(self.dim, self.window, spec.history_channels, spec.forcing_channels,
                        spec.out_channels)

    def build_emulator(self, network, *, data, target):
        return DatedEmulator.for_data(network, data, target=target)   # its `inputs = ("time",)`
```

</details>

**1.2 The rollout loop is a short recipe built from public parts.** Three PRs (four scripts) copied
`Rollout.loss` to change one thing in it. One fix is to give the loop hooks, one per thing a port
changed. But hooks derived from four scripts cover the cases those scripts needed. A rollout
objective can vary along at least six axes, and hooks fitted to the ports cover two and a half of
them:

| What a rollout objective can vary | Examples | Hooks fitted to the ports? |
| --- | --- | --- |
| Where it starts | the data; a replayed state; a learned initializer | partly |
| What drives each step | forcing from the data; altered forcing; a coupled atmosphere that reacts to predicted SST | no |
| What the next step takes as input | its own prediction; the truth (teacher forcing); a random mix of the two (scheduled sampling); the prediction nudged toward observations | no |
| What each step is compared against | the label; a modified label; a label at some steps only; observations in their own space; nothing | partly |
| How comparisons combine | per-step weights; terms over the whole rollout | yes |
| Where gradients flow | detaching every few steps; truncated backpropagation | the existing `detach_every` only |

So the library offers parts, not a framework to plug into. Every piece the loop uses is public and
documented, and `Rollout.loss` is the reference recipe, short enough to read in one glance and to
copy and edit. This is today's `Rollout.loss`, with the parts it uses made public:

```python
def loss(self, emulator, batch):
    state = emulator.start(                                            # where it starts
        batch[0].prognostic, batch.ctx, **batch.start_inputs)
    loss_per_channel = 0
    for index, step in enumerate(batch.steps):
        if self.detach_every and index and index % self.detach_every == 0:
            state = state.detach()                                     # where gradients flow
        prediction, next_state = emulator.step(                        # what drives the step
            state, step.forcing, batch.ctx, **step.inputs)
        loss_per_channel = loss_per_channel + self.loss_fn(            # what it's compared against
            *emulator.loss_coordinates(state, prediction, step.label, batch.ctx))
        state = next_state                                             # what the next step takes
    return TrainBatchOutput(loss_per_channel.mean(), loss_per_channel)  # how comparisons combine
```

The per-channel losses add up over steps, and the loss is their mean over channels, as today. They
stay a field of `TrainBatchOutput`, which the dynamic loss reads to update its weights; any other
number the objective reports goes in its metrics (1.3).

Each variant the ports and their successors need is then a small edit to this recipe, in a class of
their own:

- error persistence adds the carried-over error to `step.label`;
- the LSTM consistency term and band bias add named terms to `metrics` and to the loss;
- replay starts from a stored state instead of `batch[0].prognostic`;
- scheduled sampling advances the history with `step.label` instead of the prediction on a random
  fraction of steps;
- supervision at some steps only weights each step's comparison by a mask of where truth exists.

<details>
<summary>Sketch: three variants, each a copy of the recipe with a line or two changed</summary>

```python
class ScheduledSampling(sam.Rollout):
    """Feed the truth instead of the prediction on a shrinking fraction of steps."""

    def loss(self, emulator, batch):
        state = emulator.start(batch[0].prognostic, batch.ctx, **batch.start_inputs)
        loss_per_channel = 0
        for index, step in enumerate(batch.steps):
            prediction, next_state = emulator.step(state, step.forcing, batch.ctx, **step.inputs)
            loss_per_channel = loss_per_channel + self.loss_fn(
                *emulator.loss_coordinates(state, prediction, step.label, batch.ctx))
            if torch.rand(()) < self.p_truth:                                           # changed
                history = emulator.advance_history(state.history, step.label)           # changed
                next_state = dataclasses.replace(next_state, history=history)           # changed
            state = next_state
        return sam.TrainBatchOutput(loss_per_channel.mean(), loss_per_channel=loss_per_channel)

# Error persistence: the comparison uses the label plus the error carried so far,
#     error = emulator.newest(state.history) - emulator.newest(batch[index].prognostic)
# (`newest` takes the latest state out of a history whose channels are flattened over input steps.)
# Supervision at some steps only: each step's comparison is weighted by a
# mask of where truth exists (see 2.4).
```

</details>

The recipe stays this short because features live in the parts, not the loop: correctors (2.6)
happen inside `step`, and an ensemble (1.5) is the same loop over a repeated batch, so a copied loop
gets them without changes. Keeping features in the parts is also what keeps copies from drifting as
the library changes. The parts are:

- `Emulator.start(history, ctx, **inputs)`. A learned initializer that builds the first state is a
  `start` override. Like `step`, `start` takes inputs the emulator declares (`start_inputs`), so an
  initializer can read observations, their masks and a forcing history, as the observation task's
  does. They arrive once per window as `batch.start_inputs`, which is empty unless something
  declares them (2.4). The history may be `None` when those inputs replace it: the observation
  initializer infers the first states from surface observations and has no history of states. Adding it after the freeze would not break an existing emulator, but it would
  break copies of the recipe: the recipe is meant to be copied, and a copy made without
  `**batch.start_inputs` would never pass an initializer its inputs. So it lands before the freeze.
- `step`; `loss_coordinates(state, prediction, label, ctx) -> (prediction, label, ctx)`, which
  puts the prediction and the label in the coordinates the loss compares (increments, for an
  increments target); `advance_history` (made public);
  and `Emulator.newest(history)`, the latest state in a history whose channels are flattened over
  input steps. It is a method because the emulator owns the history's layout; a free
  `sam.newest(x, ctx)` can follow once the context records a state's channel count (step 4).
- `RolloutState.detach`, and `dataclasses.replace(state, history=...)`, which keeps everything
  else a state records while swapping its history or memory; `ModelBatch.repeat_interleave(M)`,
  which repeats each window once per ensemble member (step 3); `ModelBatch` and `TrainBatchOutput`
  (exported, 1.4); and the loss itself, `loss_fn(prediction, label, ctx)`.

A term is a named scalar: the objective adds it to the loss with its weight and puts it in
`metrics`, which reach the logs and checkpoint selection (1.3). It needs no type of its own.

The alternative was one hook, `transition(emulator, index, state, prediction, next_state, step) ->
(terms, next_state)`, which covers every axis but the first two. It would make the library a
framework: you could plug into it, but then you would have to. The held-out experiments (see the
end of this note) write their loops from the recipe; if they repeat the same edits to it, that
repetition is the evidence for adding a helper or a hook.

Two objectives still don't combine automatically. If a recipe needs both, such as error persistence
with band bias, it composes them in a subclass. A general way to combine objectives waits until a
second recipe needs one. Loss terms made inside a network, such as Otter's load-balancing loss, also
wait: one optional configuration of one experiment needs them, and carrying them out of `predict`
would put a training concern into the emulator's inference interface.

**1.3 An objective reports named metrics, in training and in validation.** Metrics are the one
channel by which an objective's numbers reach the logs and checkpoint selection:

- `TrainBatchOutput` keeps the loss and `loss_per_channel`, which are logged and reduced as today,
  and gains `metrics: dict[str, Tensor]`. Metrics hold every named term in the loss (1.2), and
  anything else the objective wants logged. Each is a scalar.
- An objective declares its metric names up front (`metric_names`) and reports every one on every
  batch, so every rank reduces the same keys in the same order, in one `all_reduce` per step (none
  for an objective that declares none). Ranks that disagree would hang in the reduction, so a
  missing, undeclared or non-scalar metric is an error. Vector metrics are an addition for when a
  task needs them.
- **Metrics a batch has no value for** come next, and the LLC4320 port already needs them. Its
  steps alternate between fine and coarse together, fine only and coarse only, so a fine-only step
  has no coarse loss. The addition: the trainer keeps a sum and a count per declared metric, and a
  batch leaves a metric out explicitly and doesn't count toward its mean. Every rank still reduces
  the same keys, with a count of zero where a metric was left out. This relaxes today's contract,
  so an objective written now keeps working, and it can land after the freeze. Until then the port
  logs these through its own callback. The port also logs each parameter group's gradient norm
  before clipping; that belongs with clipping itself (1.8).
- An optional `Objective.validate(emulator, batch) -> dict[str, Tensor]` adds to today's one-step
  validation, which keeps logging `val/mean/loss` and the one-step RMSE that checkpointing and the
  search runner read. The diffusion objective adds its cheap denoising loss; an ensemble objective
  adds the CRPS.
- `Checkpoint` and `WandBLogging` run after the config's callbacks, so the metrics those callbacks
  add are logged and can select checkpoints.
- `validation_score` names any logged metric, with a direction: `{metric: val/crps, mode: min}`.
  The three names it takes today stay as shorthands. The direction matters: for a skill score, or a
  spread-to-error ratio that should be near 1 (`mode: {target: 1}`), keeping the lowest value would
  keep the worst checkpoint. The score is compared whenever its metric is logged, which the
  validation that produces it sets (`validation_every`, 1.6, or `rollout_validation.frequency`).
  The search runner ranks by the same setting; today it always sorts ascending.

A diffusion objective calls `emulator.network` directly, because `predict` samples. That isn't
proposed as a gap: a diffusion objective and a diffusion model are designed as a pair, and a
generic "training forward" method would be a second path every emulator has to keep in sync.

<details>
<summary>Sketch: an objective's own validation and a metric that selects checkpoints</summary>

```python
class Denoising(sam.Objective):
    metric_names = ("denoising_loss",)

    def validate(self, emulator, batch):
        sigma = self.sample_noise_level(batch)
        noisy = batch[0].label + sigma * torch.randn_like(batch[0].label)
        with emulator.autocast():                  # the model's precision (1.6)
            return {"denoising_loss": self.denoise_loss(emulator.network, noisy, sigma, batch.ctx)}

# train.yaml
#   validation_score: {metric: val/denoising_loss, mode: min}   # any logged metric
```

</details>

**1.4 An objective sees the curriculum and its progress.**

- `ObjectiveConfig.build(loss, data, spec)` receives a `sam.ObjectiveSpec` with the run's curriculum and seed,
  so a rollout length that can't work fails when the trainer is built, before the first epoch. The spec gains
  fields with defaults, as `NetworkSpec` does, so adding the model config later (a prior over the initial state
  needs an initializer that returns a distribution) won't break objectives. *Landed in place of the
  `ObjectiveConfig.check(curriculum, model)` first proposed here, which would run when the config is validated;
  such a check can still be added, compatibly.*
- A loss that reweights its channels implements a small protocol (`update`, `raw_loss`,
  `loss_scale_per_channel`), and the config validator, `Rollout.after_batch` and the `LossScales`
  callback test for the protocol instead of the `DynamicLoss` class, so a loss that wraps it works
  everywhere.
- `after_batch` receives the same `TrainBatchProgress` that callbacks already get, extended with the
  epoch. Its `optimizer_stepped` says whether the batch ended in an update, so JEPA's
  teacher update runs once per update and works with gradient accumulation. The run's seed reaches an objective through its
  config's `build`, in the spec.
- Objective state is saved and restored per rank when an objective asks for it (replay's
  buffers).
- `samudra` exports `ModelBatch` and `TrainBatchOutput` (it already exports `RolloutStep` and
  `RolloutState`), which the rollout recipe (1.2) uses.

<details>
<summary>Sketch: checking the curriculum early, and acting once per optimizer step</summary>

```python
@sam.register_objective("jepa")
class JEPAConfig(sam.ObjectiveConfig):
    min_steps: int = 2

    def build(self, loss, data, spec):            # runs when the trainer is built, not at epoch 1
        if any(stage.length < self.min_steps for stage in spec.curriculum.stages):
            raise ValueError(f"JEPA needs rollouts of at least {self.min_steps} steps")
        return JEPA(loss, min_steps=self.min_steps)


class JEPA(sam.Objective):
    def after_batch(self, emulator, batch, output, progress):
        if progress.optimizer_stepped:              # once per update, with accumulation
            self.teacher.update_from(emulator.network)
        self.kl_weight = min(1.0, progress.epoch / self.warmup_epochs)
```

</details>

**1.5 Randomness and ensembles: settle the shape now.** Two ports needed these. Their shape must be
fixed before the API freeze on 2027-01-08, after which the public API changes only compatibly:
changing tensor shapes later would break every network and loss. The evaluation tooling can come
later. The shape follows one idea: what `predict` returns is a sample from the model's forecast
distribution. A deterministic model's distribution has a single value, so one sample is all of it;
CRPS and diffusion models draw several. A set of members is then an empirical distribution, and MSE
and CRPS are both scores of a distribution against the truth. Evaluation and checkpoint selection
treat deterministic and probabilistic models the same way, without special cases. Otter's own
forecasting model is built this way: it returns a `Distribution`, and its deterministic models
return a `Delta` (`otter/models/distributions.py` in
[cambridge-mlg/otter](https://github.com/cambridge-mlg/otter)).

The API that follows changes no `Emulator` signature. An earlier version (#1169's first) added a
member count and a generator to `start` and member bookkeeping to the rollout state, `step` and
`loss_coordinates`; that served one experiment by changing a contract every emulator is written
against. Each concern already had an owner:

- **Members are the objective's.** The objective owns the batch, so it makes the ensemble:
  `batch.repeat_interleave(M)` repeats each window M times on the batch axis, each window's members
  together, and the objective rolls the repeated batch out as usual. A network sees an ordinary
  batch, memory built from the repeated history is per member, and a loss that compares members
  (CRPS) folds them with `x.unflatten(0, (-1, M))`. A deterministic model needs no members. The
  context's parts that have the batch size (2.1) are repeated with the batch, once a context has
  them.
- **Noise is torch's random state's.** A stochastic network draws from it, as dropout does. The
  library runs its own rollouts (validation, `samudra eval`) inside `seeded_rng(seed, device)`,
  which seeds the state from the run's seed and restores it afterwards, so their scores compare
  across epochs and validating doesn't change the noise training draws. A model that wants an
  explicit generator can carry one in an extended context (2.1). Every rank is seeded alike today,
  so ranks draw the same noise, as they draw the same dropout; seeding each rank apart fixes both
  and waits until a run needs it.
- `forecast(members=M)` runs an ensemble, and `samudra eval` reports the ensemble-mean RMSE, the
  spread-to-error ratio and the CRPS. These can land after the freeze, on the same repeated batch.

Splitting one window's members across GPUs is then splitting the batch axis, plus a gather inside
the loss (decision 2).

<details>
<summary>Sketch: an ensemble on the batch axis</summary>

```python
members = batch.repeat_interleave(4)                          # B windows become 4B rows
state = emulator.start(members[0].prognostic, members.ctx, **members.start_inputs)
prediction, next_state = emulator.step(state, members[0].forcing, members.ctx)  # noise from torch's RNG
# CRPS compares states: loss_coordinates would anchor each member's increments on its own history.
loss = crps(prediction.unflatten(0, (-1, 4)), members[0].label.unflatten(0, (-1, 4))[:, 0], members.ctx)

# A forecast, after the freeze:
#   emulator.forecast(data, steps=73, members=16)
```

</details>

**1.6 Settings any network gets.** These are small. Precision belongs to the emulator, because a
model must run the same way in training and in inference; the rest belong to the trainer.

- `precision: bf16` on the model config, applied by the emulator around the network in `predict`, so
  training, rollout validation, `forecast` and `samudra eval` all run as the model was trained. The
  emulator exposes the same context as `emulator.autocast()`, which an objective that calls
  `emulator.network` directly (diffusion, 1.3) uses, so that training path runs in the model's
  precision too. It
  replaces the `use_bfloat16` fields of the Samudra, multi-resolution and mini model configs, which
  stay for a release as deprecated aliases; setting both is an error. The multi-resolution and mini
  models, whose flash attention requires bf16, read the same setting. A module can still opt out
  locally, as Samudra's head does today by running in float32.
- `ddp: {find_unused_parameters: true}` for PyTorch's DistributedDataParallel (DDP), which trains
  on several GPUs. It's off by default because it costs a pass over the graph, and it's needed when
  some parameters get no gradient on a step, as with drop-path (randomly skipped blocks) or idle
  experts.
- Schedules that work with several parameter groups. Optionally, a schedule may step per optimizer
  step instead of per epoch. Later, parameter groups chosen by name in the optimizer config
  (`{match: "objective.*", weight_decay: 0}`), for learned noise levels, norms and biases.
- `validation_every` sets how often one-step validation (and an objective's `validate`) runs:
  every N optimizer updates, as well as every N epochs as today. When an update draws from a
  mixture of sources (3.2), an epoch has no natural length; the observation task validates every
  250 updates. Rollout validation keeps its own `frequency`.

<details>
<summary>Sketch: the settings in YAML</summary>

```yaml
model:
  precision: bf16                     # the emulator runs the network under autocast, always
ddp:
  find_unused_parameters: true        # drop-path and idle experts on several GPUs
validation_every: {updates: 250}      # proposed; or {epochs: 1}, as today
validation_score: {metric: val/crps, mode: min}   # proposed (1.3)
optimizer: {type: muon_adamw, lr: 2.0e-4}
scheduler: {type: cosine_with_warmup, warmup_steps: 500, interval: step}  # proposed; several param groups
```

</details>

**1.7 Plugins can make registries of their own.** A plugin whose parts vary, as the observation
task's likelihoods, priors and model-error terms do, wants the same `type:`-selected configs the
library's registries give. `sam.registry.new_registry` already makes one, but nothing documents it
as public, and an abstract config base needs a `# type: ignore` there, as the library's own
registries do. The proposal: document `new_registry` and the `register_*` pattern in the plugin
guide, export it from `samudra`, and fix its typing so an abstract base passes mypy.

<details>
<summary>Sketch: a plugin's own registry</summary>

```python
class LikelihoodConfig(sam.BaseConfig, abc.ABC):
    type: str = ""

    @abc.abstractmethod
    def build(self, data) -> nn.Module: ...


LIKELIHOODS = sam.new_registry("obs_likelihood", LikelihoodConfig)   # no type: ignore


@LIKELIHOODS.register("learned_gaussian")
class LearnedGaussianConfig(LikelihoodConfig):
    initial_log_variance: float = 0.0

# objective.yaml
#   likelihood: {type: learned_gaussian}
```

</details>

**Not proposed (YAGNI until a second experiment needs it):**

- state carried through `UNetBackbone.decode` (the LSTM memory cells);
- per-window loss weights (the diffusion port avoids them with the unit-weight form of the
  training loss in EDM, Karras et al.'s 2022 formulation of diffusion models);
- a teacher network, or an EMA the objective can run (JEPA keeps its own);
- forcing that depends on each predicted state during training, as a coupled fine-tune with an
  atmosphere emulator would need. A loop written from the recipe (1.2) can call an atmosphere
  model between steps, but feeding that model's output back as forcing needs a coupling interface;
  it waits for that fine-tune.
**1.8 Clipping each parameter group, and skipping an update, wait.** A later port, of a
multiscale LLC4320 model, clips the gradients of its fine, coarse and bridging parameters
separately, and skips an update after a loss spike. A first form (#1159, closed) let an objective
gate each update through an optional `before_update(emulator, optimizer) -> bool`. It put the
update rule in the objective, whose job is to say what to minimize; it answered with a `bool`, so
the trainer had to check the answer's type on every update; and because the objective sees
per-GPU values such as the loss, the GPUs had to vote to agree. Skipping isn't shown to be needed
either: on a different LLC4320 model, a rule that skipped updates after a loss spike kept skipping
until it gave up, because the weights, not the batch, caused the spike, and a lower Adam β₂ fixed
it. The category is gradient transformations ("Directions to track"). Until a port needs it,
`grad_clip` stays a number, and the port clips in a loop of its own.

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
| A batch doesn't say where its windows came from | band bias, replay | refuse multi-source training; seed replay from the objective |
| Blocks inside the U-Net see only features | axial attention, CRPS, diffusion, Otter | attend over land; pass noise through state shared around the U-Net call |
| Per-block activation checkpointing can't replay conditioning | CRPS, diffusion | checkpoint the whole U-Net call instead |
| Norm factories can't be set from config | CRPS, diffusion | swap the built norms after the U-Net is built |
| Masks aren't coarsened to the U-Net's levels | Otter | repeat the pooling arithmetic; max-pool the mask in every level |
| No step after the target where a correction can see the forcing | heat closure | override `predict`, decode, correct and re-encode |

The domain concepts these gaps ask for already exist in the library, on the analysis side.
`samudra.invariants.conservation` defines area and volume weights and heat and salt content,
`samudra.metrics.kernels` has area-weighted means, and `samudra.invariants.geometry` checks areas
and thicknesses, all on `xarray` objects read from the stores. The training side, on tensors, has
only the masks.

### Proposal

**2.1 `StepContext` composes the grid, its geometry, the variables and the units.** Today
`StepContext` is an alias of `BatchGrid`. Rather than add fields to `BatchGrid` one gap at a time,
`StepContext` becomes its own class that composes it with the other things every step of a batch
shares:

```python
@dataclass(frozen=True)
class StepContext:
    """What every step of a batch shares."""
    grid: BatchGrid          # coordinate axes and resolutions; its label mask derives from geometry
    geometry: Geometry       # cell areas, 2-D coordinates, thicknesses, wet masks (2.2)
    variables: Variables     # what each channel is (2.3)
    normalizer: Normalizer   # physical and normalized units, per channel (2.3)
    source: str              # the source the batch came from (2.4)

    def at(self, shape) -> "StepContext": ...   # coarsened to a feature map's shape (2.5)
```

Each part changes for its own reasons, and a new need becomes a new part, not a new field on the
masks. `BatchGrid` and `Geometry` together are the RFC's `Grid`. The masks have one owner,
`Geometry`, which holds the wet mask of each depth level; `ctx.grid.label_mask`, which `step` and
the losses read in the channel layout of a prediction, becomes a view derived from it rather than a
second copy. Existing code reads `BatchGrid`'s
fields through `ctx` in 13 places in `samudra` (6 of them the mask) and in 6 lines of tests; each
becomes `ctx.grid.…`. Because `StepContext` is public, that change lands before the API freeze
(see the order of work). The data builds the context, through a new `data.context()`, which
tests call on the mock data as they build a batch today.

*As built (step 4):* `StepContext` is keyword-only, so it can gain parts without breaking callers.
`label_mask` stays on `ctx` (derived from `geometry` and `variables` when the context is built)
rather than moving to the experimental `ctx.grid`, so its readers don't change. `geometry` is the
grid the emulator predicts on; an input geometry for multi-resolution models can be added. `source`
and `normalizer` come later, as parts with defaults, and so do `at`, `where=` on reductions and a
public per-cell thickness (volumes use each level's nominal thickness until the stores publish
theirs, #973). Areas, too, are computed rather than read: a rectilinear grid's are exact spherical
areas between midpoints of its centers (they tile the sphere, but a polar row differs from the
store's). A grid whose areas can't be computed (a curved grid, until sources carry their store's
`areacello` and 2-D coordinates; an axis of one cell) still builds and trains: its wet masks are
always known, its unknown coordinates and areas are None, and only the reductions, which need
areas, raise.

**Every tensor in the context broadcasts against the batch.** Its leading axis has size 1 or the
batch size. The grid's parts (geometry and masks) have a leading 1 when every window covers the same
whole grid, as for OM4 today: they are built once, travel by reference, cost nothing per batch, and
their coarsened versions are cached. When windows are regional tiles, as in native-resolution
LLC4320 training, each tile has its own coordinates, areas and masks, and the batch's context stacks
them; the derived label mask gains the same batch axis. Code that reads the context works the same
either way. A batch comes from one source, as the loader already guarantees (it groups batches by
dataset), so `source` and the normalizer's statistics are per batch. They become per window only if
a later mixture (3.2) puts several sources in one batch. Time-varying things (the date, the
interval) stay on the steps (2.4).

<details>
<summary>Sketch: the same code on a whole grid and on tiles</summary>

```python
ctx = data.context()                         # OM4: every tensor has a leading axis of 1
ctx.geometry.area.shape                      # (1, 180, 360), built once, cached

tiles = data.context(batch.origins)          # LLC4320 tiles: one geometry per window
                                             # (origins: where each window came from, 2.4)
tiles.geometry.area.shape                    # (B, 752, 752)

def loss(prediction, label, ctx):            # one function serves both
    levels = ctx.variables.prediction.levels  # each channel's depth level, for its wet mask
    return ctx.geometry.mean((prediction - label) ** 2, levels=levels)
```

</details>

**2.2 `Geometry`: where the cells are, how big they are, and how to sum over them.** It holds 2-D
latitude and longitude, cell area, layer thickness per cell (including partial bottom cells), ocean
fraction and a wet mask per depth level, all read from the store and never broadcast from 1-D axes.
Cell volume follows from those. Its horizontal axes are named `y` and `x`, not latitude and
longitude, because on a curved grid they are indices, not coordinates.

It also owns the reductions over the grid: `ctx.geometry.mean(x)` and `ctx.geometry.integral(x)`,
over area or volume, optionally over a subset (`where=` a mask). Because channels are flattened by
depth, a reduction over several channels takes each channel's depth level (`levels=`, from
`Variables`, 2.3) and uses that level's wet mask and ocean fraction; the bottom level isn't averaged
over cells that are dry at its depth. `Geometry` also gives `volume(levels=)`, the ocean volume of
those levels, and `wet_at(levels)`, their wet masks in a tensor's channel layout. Losses, correctors
and diagnostics call these instead of writing `(x * area).sum()`. Three things then have one home:

- **Ownership.** When tiles overlap, each cell is counted once, through an ownership weight.
- **Fixed denominators.** A mean's denominator comes from the masks, not from the batch, so losses
  over chunks of a batch add up to the loss over the whole batch.
- **Sums across GPUs.** When a grid is split across GPUs, these reductions are the one place that
  must sum across them, and they run their collective on the right device.

Ai2's `fme` library, the code ACE and SamudrACE run on, routes its reductions through one object in
the same way (`GriddedOperations`). Norm layers are reductions too: a GroupNorm normalizes over the
whole map, so under domain splitting it must sum across GPUs, and under tiling its output depends on
where a tile sits. That is a property of the network, not of `Geometry`, and a network meant for
tiles or shards chooses its norm accordingly.

<details>
<summary>Sketch: reductions instead of hand-written sums</summary>

```python
sst = ctx.variables.prediction.index("thetao", depth_level=0, step=-1)   # newest output step
global_sst = ctx.geometry.mean(prediction[:, [sst]], levels=[0])    # ocean-area weighted, surface mask
levels = ctx.variables.prediction.levels_of("thetao")
heat = RHO0 * CP * ctx.geometry.integral(temperature, over="volume", levels=levels)  # J, per window

# Under overlapping tiles, ownership weights count each cell once.
# With the grid split across GPUs, the same calls sum across them.
```

</details>

On the data side, sources expose these measures, `to_xarray_dataset` keeps fields that have a depth
axis, `DataLayout.dz` comes from the store, and the true cell volumes (#973) are published as a
static field. `Geometry` can convert itself to an `xarray.Dataset` with the names the analysis code
already reads (`areacello`, `ocean_fraction`, `dz`), so training and analysis share one source of
geometry while today's metrics and invariants stay as they are.

**2.3 `Variables` and `Normalizer`.** These are the RFC's objects, landed in their smallest form.
`Variables` describes each channel as a variable, a depth level and a kind (prognostic, forcing or
static), with its units and its mask, and marks which channels are the two components of a vector
(`uo` and `vo`, wind stress), which a grid with rotated faces must rotate together.
`ctx.variables.prediction.index("thetao", depth_level=3)` replaces parsing channel names. The
tensors these indices apply to have different layouts: a prediction holds output steps × prognostic
channels, a history input steps × prognostic channels, and forcing its own channels. So `Variables`
gives a view per layout (`prediction`, `history`, `forcing`, `static`), each with its channels'
depth levels (`levels`, and `levels_of(variable)`), and an index is always taken from the view of
the tensor it indexes. *As built:* an index is a plain `int`. A layout-typed index would be
checked only where Samudra's own functions take one, not where users index tensors, which accept
any int; asking the view of the tensor you index is the safeguard. So the normalizer will take the
view, not infer it from the index. `Normalizer` converts between normalized and physical units with the batch's
statistics (`to_physical(x, index)`, and `replace(tensor, index, physical)`, which writes physical
values back in normalized units), so a loss or correction in physical units works with any number of
sources; a task that normalizes every source the same way, as the observation task does, gives them
all the same statistics. Both wrap what exists (`DataLayout` and the per-source statistics) rather
than replace it.

<details>
<summary>Sketch: channels by name, and physical units</summary>

```python
v = ctx.variables.prediction                     # channels of a prediction tensor
t3 = v.index("thetao", depth_level=3)            # no parsing "thetao_3"; one-output-step models
t3_second = v.index("thetao", depth_level=3, step=1)   # the second output step, for 2-out models
u, w = v.vector_pair("uo")                       # rotated together on a curved grid
deep = v.indices("thetao", depth=(1000, None))   # every level below 1 km

temperature_c = ctx.normalizer.to_physical(prediction[:, v.indices("thetao")], v.indices("thetao"))
hf = ctx.variables.forcing.index("hfds")         # forcing has its own layout
```

</details>

**2.4 Steps know their time interval, their forcing and what was observed; batches know where
their windows came from.**

*Time and inputs.*

- Each `RolloutStep` can carry the interval it covers, as a step input with start and end times
  per window. OM4's values are 5-day means, so a step is an interval rather than an instant. The
  step length (5 days, or 6 across a leap-year boundary) follows from it. The Rust loader can't
  supply step inputs today, which the Otter port hit, so this needs a loader change.
- Step inputs are declared by whatever uses them. Today only the emulator declares them (its
  `inputs` class attribute), and the default `predict` hands all of them to the network. Later, the
  network, `start` and each corrector (2.6) declare their own, the emulator asks the data for their
  union, and each component receives only what it declared. This waits for its first user, because
  it is compatible: a network that declares nothing keeps receiving every input, as now (#1176).
  The emulator already declares the inputs `start` needs (`Emulator.start_inputs`). They arrive once
  per batch as `batch.start_inputs`, and the observation task's initializer reads 19 steps of observed
  surface fields through them. `OceanData` holds none to supply, so it refuses them; a task's own data
  supplies them.
- The forcing over the interval a step predicts, as well as at its input times, is a step input
  like any other (`forcing_over_step`). A budget corrector needs the surface flux into the ocean
  during the step it corrects.

*Labels, observations and origins.*

- `step.label` stays a tensor (#1176). Only one planned use has steps without dense truth (the
  observation task), and it doesn't need an optional label. Supervision at some steps or cells is a
  mask on the comparison. Training on observations alone is a loader's own batch type (3.3), which
  carries observations and no label, with an objective that reads them. New batch fields
  (`start_inputs`, and later observations and per-tile context tensors) join the stream bookkeeping
  that keeps the native loader from reusing memory too early.
- Later, when the observation task moves onto the library, a step also carries
  `step.observations`: named `Observation(values, mask, interval, channels)` entries, such as
  gridded SST and SSH at some steps, or a monthly mean of interior profiles that spans several
  steps and covers 14 of 19 depths (`channels` says which variables and depths). An observation's
  noise scale is not in it: that belongs to the likelihood, which may learn it. (They are not called
  targets because `samudra.targets` already names what a network predicts.) Adding the field is
  compatible, so it waits. Observation training compares a prediction with these through an
  observation operator of its own, in the loop (1.2). Masks that change from window to window or
  step to step travel with their observations, not in the context.
- `ModelBatch` gains `origins`: for each window, the window dataset it came from and its index in
  that dataset. The index alone isn't enough, because the data builds one window dataset per source
  and stride, and the same index under strides 1 and 2 selects different times. Origins record
  where a window came from, and they are what replay needs (3.1). The batch's source is also in the
  context (2.1), because a network may condition on it, as the observation task's per-source input
  adapters do.

<details>
<summary>Sketch: intervals, observations and sources in a loop</summary>

```python
for step in batch.steps:
    interval = step.inputs["interval"]                     # a declared step input
    days = (interval.end - interval.start).days            # 5, or 6 across a leap year

    loss = loss + mse(prediction, step.label, ctx)         # dense truth
    if "sst" in step.observations:                         # later: observed at some steps only
        sst = step.observations["sst"]                     # an Observation
        err = surface_temperature(prediction) - sst.values
        loss = loss + ctx.geometry.mean(err ** 2, where=sst.mask)   # over the observed area

batch.origins          # which window dataset and index each sample came from
batch.ctx.source       # which source the batch came from, for a network that conditions on it


class HeatBudget(sam.Corrector):
    inputs = ("interval",)        # the emulator asks the data for the union of declared inputs
```

</details>

**2.5 Blocks can see the grid at their own resolution, and conditioning is separate.** A block in
the U-Net's third level (a resolution of the U-Net, not a depth level) works on a 45 × 90 map, so it
needs the land mask and cell areas at that resolution, not the 180 × 360 ones. Today nothing
provides them, so Otter max-pools the mask in every level. Instead, a block receives
`ctx.at(x.shape)`, the context coarsened to its feature map. Coarsening keeps what the project's
invariants require to be conserved across resolutions: cell areas add up, ocean fraction is
area-averaged so ocean area is conserved, and a coarse cell is wet if any of its cells is. A shape
the U-Net reaches by flooring an odd size (the stock U-Net goes 180 × 360 → 90 × 180 → 45 × 90 → 22
× 45 at 1°) is coarsened the same way the pooling does it, dropping the remainder row or column; any
other shape is an error. Asking by shape rather than by a factor means a network that patches its
input first, as Otter does, needs no bookkeeping.

Conditioning is a separate argument. It carries the per-call signals a block may respond to, such as
a diffusion noise level or ensemble noise, and nothing about the grid. A block that wants either
declares it by taking `ctx` or `cond` as a keyword argument of `forward`. The U-Net reads each
block's signature the first time it calls the block, and caches it per module, so a block swapped in
later through the level setters (as axial attention does) is read too; it passes `ctx` and `cond`
only to blocks that take them. Existing blocks keep working unchanged. So does a block composed with
`nn.Sequential`, as axial attention composes its blocks today, but `nn.Sequential` takes only one
input; to mask land, axial attention replaces it with a five-line wrapper that takes `ctx`. A stock
block takes `cond` only when one of its modules is conditional, such as a conditional norm chosen in
config; so a `cond` that no module uses is an error, and conditioning can't be silently dropped.

`UNetBackbone.forward`, `encode` and `decode` pass both through, and per-block checkpointing replays
them. A norm factory can return a conditional norm, `norm(x, cond)`, and norm types are registered,
so `core_block.norm` can name one in YAML. With this, CRPS and diffusion lose their shared state
and their whole-U-Net checkpointing, about 130 lines in CRPS alone.

<details>
<summary>Sketch: a block that wants the land mask, and a conditional norm</summary>

```python
class AxialAttention(nn.Module):
    def forward(self, x, *, ctx):                  # takes `ctx`, so the U-Net passes it
        land = ~ctx.at(x.shape).geometry.wet[:, 0] # surface land, at this level's resolution
        return x + self.attend(x, key_padding_mask=land)


@sam.register_norm("noise_film")
class NoiseFiLM(nn.Module):
    def forward(self, x, cond):                    # cond: the diffusion noise level
        gamma, beta = self.film(cond).chunk(2, dim=1)
        return (1 + gamma) * self.norm(x) + beta

# model.yaml
#   core_block: {norm: {type: noise_film}}
```

</details>

The acceptance test is the variant of Otter that puts its Swin blocks inside Samudra's U-Net: it
should mask land with no shared state. A larger test, rebuilding all of Otter's network as a
`Samudra`, was considered and dropped: it costs about as many lines of adapters as it saves, and
the U-Net's existing setters (`levels[i].downsample`, `up_levels[i].merge`) already allow a
different module at each U-Net level without new builder arguments.

**2.6 Correctors: adjustments applied to each prediction.** `Emulator.step` already adjusts every
prediction: it zeroes land in the network's output before the target decodes it. A corrector
generalizes that. It is a registered `nn.Module`, so it can learn parameters, listed in the model
config, and it adjusts a prediction after the target has turned the network's output into a state:

```python
class Corrector(nn.Module):
    def forward(self, prediction, state: RolloutState, forcing, ctx: StepContext, **inputs) -> Tensor:
        """The corrected prediction, from the input state, the forcing, the grid and the step's interval."""
```

It takes the same arguments as `predict`, plus the prediction, so `step`'s signature doesn't
change, and it never sees the label. It declares the step inputs it needs, such as the interval
(2.4). Correctors run in training as well as in forecasts, so gradients flow through them.

**Correctors see physical units,** as `fme`'s do. A correction is physics (a budget, a freezing
point, a conservation law), and every one so far would otherwise convert each channel it touches.
When a model has correctors, `step` converts the prediction, the input state and the forcing to
physical units once, runs the correctors in order, and converts the result back; with no
correctors, nothing is converted. A state's memory (a network's latent, 1.2) passes through
unchanged, since it has no physical units.

**Land stays masked once, before the target, as today.** `step` becomes network → land mask →
target → correctors. The mask is the original correction, and correctors generalize it to
adjustments that need the decoded state, the forcing and the interval. Making the mask a corrector
of its own, after the target, was considered and left out: with today's defaults
(`masked_fill_value: 0` with `normalize_before_mask: true`, which no shipped config changes) land
is already zero after decoding, for states and increments alike, so it would change nothing, and
keeping the mask before the target keeps the contract targets rely on, that `decode` sees output
with land zeroed. One inconsistency is real and becomes an error instead: with a nonzero fill
value, a model that predicts states writes zeros on land where the data has the fill value, so the
network would see different land values from the second step on. A config that combines a nonzero
fill value with a states target fails when it loads. A budget corrector sees a state with land
already set, and leaves it alone.

The main use is enforcing budgets: heat, salt and carbon inventories that change only through
surface fluxes. Each budget is a corrector that projects the predicted state onto states whose
inventory change matches the integrated flux, using `ctx.geometry.integral` (2.2), the physical
units it receives, and the interval and the forcing over it (2.4). Explicit carbonate chemistry, gas
exchange and an age tracer's clock are correctors of the same shape. `fme` calls this concept a
corrector, and offers an ocean heat content correction. A budget correction is only meaningful over
a closed domain: on a regional tile, heat also moves through the tile's edges, so budget correctors
apply to windows that cover the whole ocean and are an error on tiles. The heat closure port (#1141)
becomes a corrector plugin. The corrector itself is not much shorter than its emulator subclass; the
gain is that correctors stack, and that most of that port's code, its geometry and step lengths,
goes away with 2.2–2.4.

<details>
<summary>Sketch: a heat-budget corrector</summary>

```python
@sam.register_corrector("heat_budget")
class HeatBudget(sam.Corrector):
    inputs = ("interval", "forcing_over_step")

    def forward(self, prediction, state, forcing, ctx, *, interval, forcing_over_step):
        # Everything arrives in physical units.
        v = ctx.variables
        th, levels = v.prediction.indices("thetao"), v.prediction.levels_of("thetao")
        T0 = sam.newest(state.history, ctx)[:, th]               # °C
        T1 = prediction[:, th]
        q = forcing_over_step[:, v.forcing.index("hfds")]        # W m-2, into the ocean
        seconds = (interval.end - interval.start).total_seconds()

        heat_in = seconds * ctx.geometry.integral(q, over="area") / RHO0_CP          # K m^3
        excess = heat_in - ctx.geometry.integral(T1 - T0, over="volume", levels=levels)
        dT = excess / ctx.geometry.volume(levels=levels)          # one uniform shift, in K
        T1 = torch.where(ctx.geometry.wet_at(levels), T1 + dT[:, None, None, None], T1)  # ocean only
        return prediction.index_copy(1, th, T1)                   # still physical; step converts back

# A uniform additive shift, rather than a factor on temperature in °C, which would blow up where
# the mean temperature is near 0 °C and push water below freezing colder when heat is added.

# model.yaml
#   correctors: [{type: heat_budget}]
```

</details>

## Category 3: an objective can't read the data it wants

Replay and JEPA's best configuration restart rollouts from the model's own stored states, so they
need the true states and forcing that follow a chosen time. The replay port showed this is possible
on `main` (the claim in #1139 that it can't be done was too strong), but only through four internal
calls and with a second read of every replayed row.

| Gap | Ports that hit it | What they had to do |
| --- | --- | --- |
| No public way to read a chosen window | replay, JEPA | rebuild the loader's read path from `TorchTrainDataset`, `collate_host_batches` and `to_model_batch` |
| The loader's samplers can't be chosen | replay | read replayed rows twice, synchronously, inside the training step |
| A split is one interval; normalization comes from the released statistics | JEPA | can't hold a decade out, or fit anomalies on the training years |
| An epoch is every window | JEPA | rescale epochs by hand |
| A batch must be a `ModelBatch` | a multiscale LLC4320 model (a step over two grids) | train in loops of its own, beside the trainer |

**3.1 Proposed now:** a public `OceanData.read(window, origins, device, start=None)`, which reads
the windows that `origins` names, each from its own window dataset. With the batch's `origins`
(2.4), #1046's replay, already a plugin, reads through one public path instead of four internal
calls. It doesn't remove the second read; choosing the loader's sampler would, and
waits until replay has shown it helps.

<details>
<summary>Sketch: replay reading the truth that follows a stored state</summary>

```python
stored = self.buffer.sample(n)                          # states the model produced, with their origins
truth = data.read(sam.Window(steps=self.steps), origins=stored.origins, device=device)
state = stored.state                                     # the model's own RolloutState, not start(truth[0])
# ... then the recipe's loop over truth.steps
```

</details>

Splits made of several intervals also wait, until a model needs to hold out whole runs or scenarios
rather than a span of years. So does choosing the loader's sampler, which is also where replay
planned across GPUs belongs (a global plan of which windows are fresh and which replayed, so results
don't depend on the GPU count): the plan stays in the replaying plugin, and the sampler carries it
out.

**3.2 A mixture of sources, and windows defined by a rule.** Observation training draws each update
from one source, in a set proportion, from sources whose forcing differs (eight atmospheric fields
for observations, three for OM4). Its windows follow calendar months, so they are six or seven
steps long, and their time bins are anchored at each month's start. Today `OceanData` holds sources
of one shape, and a window is a fixed number of steps. Both have to generalize before the
observation task can move onto the library: a mixture of sources with a sampling rule, and a window
given by a rule (fixed length, or calendar-aligned) rather than a count.

Windows of different lengths, and sources of different forcing widths, never share a batch: the
loader already groups batches by dataset, and its grouping key gains the window's length. So no
tensor is padded, and no step needs a mask for being absent. Two things the observation task needs
stay in its plugin rather than the library. Re-binning time at a window's own start (a replayed
month that continues the rollout's five-day bins) only makes sense for a source finer than the
step, such as daily observations, so it is that source's behaviour; the library's part is that
`read` accepts a start time. And a source that borrows another's coverage masks or forcing is a
source that holds other sources: sources are registered types (#1132), so that is a plugin, not a
composition concept in the library.

Phases within a run (switching the source mix, resetting the EMA and the learning-rate schedule,
lengthening windows) are not proposed as a new in-run concept. A phase is a fine-tune that says
what it keeps: `finetune: {keep_optimizer_state: true, reset_ema: true, reset_schedule: true}`.
Today a fine-tune always resets the optimizer's moments, which is the only part missing. This waits
until the observation task moves.

<details>
<summary>Sketch: a mixture in YAML</summary>

```yaml
data:
  mixture:
    - {source: observations, weight: 0.5, window: {calendar: month}}   # 6 or 7 steps
    - {source: om4, weight: 0.25, window: {steps: 7}}
    - {source: cm4, weight: 0.25, window: {steps: 7}}
```

</details>
**3.3 A loader may yield its own batch type.** A step over two grids doesn't fit a `ModelBatch`, and
growing `ModelBatch` for every such case would make it every model's batch. Instead the trainer
needs only what it reads from a batch: a `TrainBatch` protocol with `load_stats` and
`progress(world_size)`, which `ModelBatch` implements. Loaders and objectives are generic over the
batch type, and the trainer takes a small data protocol rather than `OceanData` itself, so a type
checker sees whether a loader and an objective agree on their batch. A built-in part that needs a
`ModelBatch`, such as rollout validation, says so when the trainer is built.

## Category 4: running experiments with a trained model

No port needed this, because the ports train models and score them. Science with an emulator also
uses a trained model as an instrument: forecasts under altered forcing, diagnostics computed as a
long run goes, and gradients through a rollout. Today `forecast` reads the forcing from the data,
holds every field in memory and runs without gradients, so none of these is possible without copying
its loop.

**4.1 `Emulator.rollout`: the forecast loop on tensors, as a generator.**

```python
def rollout(self, state, steps: Iterable[tuple[Tensor, dict]], ctx, *,
            grad=False, checkpoint=False) -> Iterator[tuple[Tensor, RolloutState]]:
    """Yield each step's prediction and the state after it."""
```

It takes an iterable of steps, each its forcing and its step inputs (the date and interval change
every step; there is no label), and yields one prediction and state per step. By default it runs
as inference does, without gradients and in eval mode, so a century-long run holds one step at a
time. `grad=True` keeps the graph for a sensitivity study (still in eval mode, so batch statistics
and drop-path stay fixed), and `checkpoint=True` then recomputes each step's activations in the
backward pass to bound memory. Each of
the three needs is then ordinary Python:

- **Altered forcing** is a transformed iterable: add a pulse to one region's heat flux, or remove a
  trend from the wind stress, before the forcing reaches the model.
- **Running diagnostics** are the loop body: reduce each prediction with `ctx.geometry`, keep the
  sums, and drop the fields.
- **Gradients** flow when asked for: the caller marks the forcing as requiring gradients and sets
  `grad=True, checkpoint=True`.

<details>
<summary>Sketch: a pulse experiment, a running diagnostic, and a sensitivity map</summary>

```python
pulse = 20.0 * region_mask(ctx, "southern_ocean")         # W m-2 extra heat flux into the ocean

def with_pulse(steps):
    for forcing, inputs in steps:
        yield add_to(forcing, "hfds", pulse), inputs

heat = []
for prediction, state in emulator.rollout(state0, with_pulse(data.steps(start, years=100)), ctx):
    heat.append(ocean_heat(prediction, ctx))              # keep a number, drop the field

# A sensitivity map: how deep heat after one year depends on each step's surface flux.
forcing = data.forcing(start, steps=73).requires_grad_()
for last, _ in emulator.rollout(state0, as_steps(forcing), ctx, grad=True, checkpoint=True):
    pass                                                  # keep only the last prediction
deep_heat(last, ctx).backward()                           # forcing.grad: one map per step
```

</details>

`rollout` replaces the private inference loop that `forecast` and rollout validation share today,
so the RFC's "the inference loop is private" no longer holds: it becomes public, as this method.
`forecast` becomes data → `rollout` → dataset, and gains a `forcing=` transform for the common
case. Training keeps its own short loop in `Rollout.loss` (1.2), because it interleaves labels,
losses and detaching the state every few steps; once `rollout` has settled, the recipe can be
rebuilt on it.

**4.2 Loading a pretrained model into a larger one.** A fine-tune that adds channels or inputs to a
pretrained model, or starts a model at one resolution from another, needs this. Today a fine-tune
loads its weights strictly, and adding a block to a level renames its parameters. A loader takes an
explicit mapping from old parameter names to new ones, and the new parameters start as their module
defines: a module can offer `start_as_identity`, as `ConvNeXtBlock` does today, behind a small
protocol. Anything the mapping doesn't account for is an error.

<details>
<summary>Sketch: growing a pretrained model with an explicit mapping</summary>

```python
model = sam.models.samudra2(data_with_tracers)            # more channels than the checkpoint
sam.load_pretrained(model, "samudra2-quarter-degree.pt", mapping={
    "network.embed.*": sam.grow(new_channels="zeros"),    # tracer inputs start at zero
    "network.head.*": sam.grow(new_channels="zeros"),     # tracer outputs start at zero
})                                                        # anything unmapped is an error
```

</details>

## What adopting it would change in the ports

Two agent reviewers, reading each port against the proposal, estimated its size after adoption:

| Ports | Non-test lines today | After 1.1–4.2 | After ensembles' evaluation tools too |
| --- | ---: | ---: | ---: |
| LSTM, Δ-norm 2→2, axial, error persistence, JEPA, CRPS | ~2,610 | ~2,330 | ~2,160 |
| Heat closure, replay, diffusion, Otter | ~2,880 | ~2,550 | ~2,370 |

These are rough estimates, made against an earlier draft that proposed hooks in the rollout loop;
category 4, the ensemble shape and the recipe came later. The recipe probably saves less than the
hooks would have in the three PRs that copied the loop, since they still copy its ten lines. About
11% of the code goes, and about 17% once ensembles can be evaluated. The larger gains are in what
goes: areas built from cos(latitude), a hardcoded thickness table, step lengths rebuilt by hand,
state shared around the U-Net, and metrics that never reached a log. The ports pay for it with about
16 edits from `ctx.label_mask` to `ctx.grid.label_mask` across five of them.

## Order of work

Each step is a small PR. After each, update the ports to drop the code it replaces and record the
lines removed. Steps 1–4 change public signatures or contracts (among them `start`'s,
`after_batch`'s new `progress` argument, precision moving to the emulator, `validation_score`'s
form, `StepContext` becoming a class, and the horizontal axes
named `y` and `x`), so they land before the API freeze on 2027-01-08. The rest only adds to public
types. Step 5 once had two parts planned before the freeze, an optional `step.label` and step
inputs declared by the components that use them; neither is needed now, and the second is
compatible when it is (#1176).

1. The public batch types (1.4), `build_emulator`, the U-Net fields' move and registered padding
   (1.1), metrics with declared names, `validation_score` with a direction, and the callback order
   (1.3), precision on the emulator and the trainer settings (1.6), and public registries for
   plugins (1.7). Then a gap a later port found: a loader's own batch type (3.3).
2. The public rollout parts and the reference recipe (1.2), with `loss_coordinates` already in its
   final form so a copied recipe doesn't break when members arrive, and the objective's view of the
   curriculum, the model and its progress (the rest of 1.4).
3. The ensemble shape (1.5): members on the batch axis, made by the objective with
   `batch.repeat_interleave`, and the library's own rollouts seeded with `seeded_rng`. No
   `Emulator` signature changes.
4. `StepContext` with `Geometry`, `Variables` and `Normalizer`, and area-weighted losses (2.1–2.3).
   This touches `data/` too. Each `Variables` view gives the indices of its own layout (a
   prediction's index is not a forcing index); the indices are plain ints (see 2.3).
5. Time intervals, declared step inputs, forcing over the predicted interval, and origins,
   including the Rust loader's step inputs (2.4); then correctors (2.6), which use them.
6. Grid-aware blocks and conditioning through the U-Net, with registered norm types (2.5), accepted
   when Otter's Swin blocks mask land inside Samudra's U-Net.
7. `Emulator.rollout` and `forecast(forcing=)` (4.1), then the loading seam (4.2).
8. Window reads (3.1), then source mixtures and windows defined by a rule (3.2).
9. After the freeze: ensemble evaluation in `forecast` and `samudra eval` (1.5); metrics a batch
   leaves out (1.3); parameter groups by name (1.6); and, when the observation task moves onto the library, `step.observations`
   (2.4), a sampler that can be chosen, and fine-tunes that say what they keep (3.2).

### Invariants in types

Where a component checks something about an object it is given, the check runs once, where the
object enters, and returns a value of a type that only the check makes; the code after it works
with that type and doesn't check again. This is the typestate pattern ("make illegal states
unrepresentable"). The first use is the objective's metrics (1.3, #1151): the trainer turns an
objective's `metric_names` into `DeclaredMetrics`, which holds only valid names, or `None`, which
is what keeps the default loop free of a collective. An objective that reports metrics implements
a `ReportsMetrics` protocol, and one that also reports them in validation implements `Validates`,
which extends it; both are checked once, when the trainer is built. A loader's own batch type
(3.3) follows the same form. The other optional members of an
objective (`after_batch`, `state_dict`) stay duck-typed: a base class with typed defaults (#1163)
cost more than it caught. Two places where it
isn't worth it yet: normalized and physical tensor types, because every torch operation returns a
plain `Tensor` and drops them, and checkpoint types, because a checkpoint comes from disk and the
check where it loads is all there is.

## A design-space check

A second kind of test is a paper that surveys a design space. Siddiqui et al. (2024, "Exploring
the design space of deep-learning-based weather forecasting systems") varies nearly every choice a
weather emulator makes, one at a time, under a fixed compute budget. Each axis should be a config
change or a plugin here, not a fork:

| Axis the paper varies | How it is expressed here | Status |
| --- | --- | --- |
| Architecture: U-Nets, Segformer, ResNet, SETR, Swin, GraphCast, Point Transformer, OctFormer, FNO, SFNO, Pangu, a graph-wrapped U-Net | a registered network (1.1); graph and point networks gather wet cells through the context's masks and coordinates (2.1, 2.2) | fits |
| Predicting the state or its change | the target (`States`, `Increments`) | exists |
| One, two or four input steps | `input_steps` | exists |
| Static inputs: land-sea mask, topography, sphere coordinates | static channels (2.3) and `ctx.geometry` | fits |
| Solar zenith angle, recomputed at every step | the network declares the interval as a step input (2.4) and computes it from `ctx.geometry` | fits, once the Rust loader supplies step inputs |
| Padding: zeros, circular in longitude, reflected at the poles | a registered padding type (1.1); blocks already take a `Padding` module | fits once `pad` is registered; choosing the padding from the grid's topology by default waits for a connectivity object (see "A full LLC4320 globe") |
| Pretraining: autoencoder, masked and denoising autoencoders, ImageNet weights | an objective without a rollout; loading part of a network into another (4.2) | fits; loading third-party checkpoints waits on the RFC's Hugging Face plan |
| Rollout fine-tuning: loss on the last step, discounted intermediate steps, scheduled sampling | edits to the recipe (1.2) | fits |
| Sequential fine-tunes of 1, 2 and 4 steps | curriculum stages | exists |
| Step stride: 6, 12, 24 hours | windows given by a rule (3.2) and step intervals (2.4) | fits |
| Gaussian or Perlin input noise in training | an edit to the recipe's start; Perlin noise on a curved grid needs `ctx.geometry` | fits |
| L1, L2, Huber, latitude-weighted losses | registered losses; area weighting through `ctx.geometry` (2.2) | fits |
| AdamW with cosine decay | registered optimizers and schedules | exists |
| A fixed compute budget across all of the above | the search runner's successive-halving rungs, which are budgets in epochs | **gap**: a budget in samples or GPU-hours, which is fair across batch sizes and models of different cost; a callback can't end training early, though `TrainProgress` already counts both |
| Running the grid of experiments | the search runner (`python -m samudra.search`, docs/search.md): each candidate is a config plus command-line overrides, trained under successive halving | exists; each grid point is listed as a candidate rather than generated |

So the model and training API covers the paper's space, and the search runner already runs a grid of
such configs, which keeps working because every proposal here is config-driven. Two things are
missing around it: a compute budget in samples or GPU-hours (a callback that can end `fit`, which
the runner's successive-halving rungs could then use), and padding chosen from the grid's topology
by default. When 1.3 lets `validation_score` name any metric with a direction, the runner must rank
by that direction (it sorts ascending today) and stop looking for `rollout_rmse` by name in its
check that rollout validation runs at every rung.

## Held-out experiments

The ten ports were the design's training set: every seam above was derived from them, so they can't
show what the design missed. The experiments below are its test set, chosen because the design
wasn't derived from them. Each is written against the proposed API, on a branch that implements
the parts it needs, and smoke-tested on a cluster. Where one needs more than a small change to the
design, that is the finding.

1. **Observation training, the hard acceptance test.** Port the core of `samudra.observations`
   (about 5,700 lines, of which about 4,630 are the training path) onto the library: OM4 and
   gridded observations at five-day steps, with observations at some steps only, a learned
   initializer, and per-source input adapters. A reading of the code estimated 1,300–1,800 new
   lines after the port. It exercises 1.2's recipe,
   2.4's observations and sources, and 3.2.

   *Result of a paper port (#1147, not yet run):* the training path drops from about 4,630 lines to
   about 1,950: 1,465 new (within the estimate without the empirical-Bayes parts) plus 484 existing
   lines reused unchanged. What goes is training machinery (loops, DDP sharding, prefetch,
   checkpoints, the CLI). A baseline, a variant with learned noise variances and a variant with a
   probabilistic initializer are three configs over one objective. Its findings are folded into
   1.2–1.4, 2.3, 2.4, 3.1 and 3.2.

2. **Scheduled sampling and nudging.** At each step of a training rollout, feed the next step either
   the model's own prediction or the truth, at random, or the prediction nudged toward
   observations. This is the axis of 1.2 no port touched: what the next step takes as input.
3. **An initializer and processor trained by expectation-maximization (#1040), and by empirical
   Bayes.** EM alternates estimating the full ocean from observations with training on that
   estimate. The empirical-Bayes variant optimizes directly, learning noise variances, and possibly
   the latent states themselves, with the network. Learned variances already work, because an
   objective that is an `nn.Module` is optimized with the emulator. Optimizing latent states needs a
   table of states indexed by `origins`, too large for a DDP parameter: the test finds out what
   that needs.
4. **LLC-shaped tiles.** LLC4320 coarsened by 45 gives 13 faces of 96 × 96 with their real
   coordinates, areas and masks. Train on overlapping tiles of a face, as native-resolution LLC
   training does, and check that pooled means over tiles equal the stitched face, that losses agree
   across 1, 2 and 4 GPUs, that coarsening never crosses a face edge, and that a tiled run matches
   an untiled one. This exercises 2.1's broadcasting context and 2.2's reductions.
5. **Coupled training.** A second, simple model (a slab atmosphere, say) supplies the forcing from
   the predicted sea surface temperature at each step of training. This is the "what drives each
   step" axis of 1.2.
6. **The first-time user.** Someone who knows only the quickstart writes an experiment. If the
   design made the simple path harder, this shows it.

## Directions to track

These have no design yet. Each is recorded so that decisions made now don't close it off.

- **Mixed time semantics.** Hourly snapshots (LLC4320), daily observations and five-day means
  (OM4) in one task. Each observation would carry a time kernel (an instant, or a mean over its
  interval), and the emulator would define a trajectory that observation operators query in time.
  The idea and its options are tracked in #1148.
- **A coupling interface.** Training and running the ocean with an atmosphere emulator (as with
  Ai2's ACE in SamudrACE) or other groups' models, which exchange fluxes and surface fields at
  different time steps. 4.1's `rollout` and 1.2's recipe let one loop call two models; a shared
  interface between them is the open part.
- **Emulator distillation.** A teacher supervises the rollouts of a student, scoring the student's
  own states rather than states from the data. The teacher could be a physics solver, a
  larger emulator, or an ensemble's mean. In the recipe (1.2) this is a
  comparison against the teacher's step from the student's state; the open parts are running the
  teacher in the loop and caching its outputs.
- **Several resolutions at once.** One network trained on 1°, ½° and ¼° together. 2.1's per-batch
  contexts and 2.5's `ctx.at(shape)` keep this possible; batching across resolutions is the open
  part.
- **Resuming partway through an epoch.** The LLC4320 port's epochs are long and its cluster jobs
  get stopped, so it saves on SIGTERM, SIGUSR1 and a timer, then finishes the interrupted epoch on
  resume. It works around three gaps: data has no saved state, so the port keeps its count of
  yielded batches in the objective's `state_dict` (an optional `state_dict` / `load_state_dict` on
  the trainer's data protocol, 3.3, would be the right home); `Checkpoint`'s `mid_epoch` saves are
  for evaluation and fine-tuning, and the trainer refuses to resume from them; and a callback can't
  end `fit` (see "A design-space check"), so the port exits the process. Each can be added
  compatibly.
- **Gradient transformations.** What happens between the reduced gradients and the optimizer's
  step: clipping to one norm (today's `grad_clip`), clipping each parameter group by name, skipping
  a non-finite update, logging gradient norms. Optax, JAX's optimizer library, models these as a
  chain of stateful transformations. Here one would be built from config with the model's named
  parameter groups, see only gradients already reduced across GPUs (so every GPU reaches the same
  answer without a vote), keep its state in the checkpoint, and return a typed result the trainer
  acts on. `grad_clip: <number>` would become a chain of one. Adding it after the freeze is
  compatible.
- **A full LLC4320 globe.** Native training uses tiles (held-out experiment 4). A model over all 13
  faces needs the faces in the tensor shape, a connectivity object that says which face edges meet
  and how they are rotated, halo exchange that rotates vector pairs (2.3) across those edges, and
  norms that are safe under splitting (2.2).

## Out of scope here

- **Sharing heat and salt content between training and analysis.** `Geometry`'s reductions and its
  conversion to xarray (2.2) make this a later, separate change, together with settling the two heat
  capacities (#975).
- **Configs that build on other configs or on earlier runs** (Δ-norm 2→2, error persistence, LSTM,
  heat closure, Otter, axial attention): there is no `extends:` or override on include, `!include`
  can't name a bundled preset, `--model=@file` merges rather than replaces, eval can't start from a
  run directory, and a fine-tune's base run is a hand-written path.
- **Plugin plumbing** (all ten): plugins load only by module name on `PYTHONPATH`, and can't be
  named on the command line; `plugin_sources` records no version or hash; the mock test data isn't
  public; there is no public loader for a run directory (4.2 covers loading weights into a model).
- **Splitting one window's grid across GPUs.** 2.2 keeps the reductions in one place, but the halo
  exchange itself (each GPU copying a border of its neighbours' cells) is out of scope.
  PhysicsNeMo's `ShardTensor` provides domain-parallel convolutions, norms and pooling.

## Decisions

Settled when this note was accepted, on 2026-12-29:

1. **Per-channel losses stay a field; other metrics are declared scalars** (1.3).
   `TrainBatchOutput` keeps `loss` and `loss_per_channel` and gains `metrics`. This was first
   decided the other way, with the per-channel losses as one vector metric among others; the
   implementation (#1151) showed that general vector metrics need a reducer that agrees on sizes
   and counts across ranks, for a generality no task needs yet. Scalar metrics, reported on every
   batch, reduce in one `all_reduce`, and either restriction can be lifted later without breaking
   anything.
2. **Ensemble members live on the batch axis** (1.5), each window's members together. A member axis
   of its own is reconsidered only if this shape causes a measured performance problem.
3. **`Geometry` lands in `samudra` first** (2.2), reading what the stores already hold. The `data/`
   changes behind it follow.
4. **Correctors see physical units** (2.6), as `fme`'s do.
5. **The rollout loop stays a recipe built from public parts** (1.2), not a `transition` hook. A
   hook can be added after the freeze without breaking anything; one frozen now could not be
   removed. If the held-out experiments repeat the same edit to the recipe, that is the evidence
   for adding it.
