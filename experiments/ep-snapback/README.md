<!--
SPDX-FileCopyrightText: 2026 Samudra Authors

SPDX-License-Identifier: Apache-2.0
-->

# Error-persistence labels and snap-back fine-tunes, on the plugin API

An experiment record, not intended to merge. It ports a family of 1° experiments to today's `main` as one standalone
plugin script, `ep_snapback.py`, which imports only `samudra`, PyTorch and pydantic. It has two goals: show how a
researcher writes these experiments against the plugin API, and find out what the library makes hard. In particular,
should the three unmerged library feature PRs these experiments depend on merge, or live as plugins?


**Loss.** Every arm trains with `mse`, the per-channel mean squared error over wet cells. The original runs and the Δ-norm 2→1 control used `legacy_mse`, which averages over every cell with land as zero and so weights each channel by its wet fraction: a deep level with half the surface's ocean cells counts about half as much. Results here therefore don't compare one-to-one with runs trained with `legacy_mse`; a matched comparison needs a control trained with `mse`.

## Background

A *training rollout* feeds each of the model's predictions back in as its next input. The model here is
*Δ-norm 2→1*: the 1° Samudra U-Net, taking two input states and predicting one five-day step as an increment on the
newest state, scaled by each channel's typical one-step change (`target: {type: increments, scale: increment_rms}`).

Rollout steps can be graded two ways:

- **Snap back** (the built-in `rollout` objective) grades every step against the data's next state. From the second
  step on, the model starts from its own prediction, so this asks it to erase all its accumulated error in one step.
- **Error-persistence labels** grade each later step on the step the model takes from its own state against the step
  the data took. For a constant one-step error *b*, snap back charges step *k* for (*kb*)²; error persistence charges
  *b*² at every step.

Two extra training terms target the base's excess ocean heat uptake (about 15 ZJ/yr in the 0–700 m layer, against
OM4's 9.8):

- The **multiscale loss** adds, for every channel, the mean square of the area-weighted error averaged over blocks of
  cells (the whole grid, 30- and 10-cell tiles). Each block's term is scaled by its effective cell count, so an error
  shared by N cells costs N times what independent cell errors do. A cell MSE barely sees that shared error, and it is
  the part that becomes heat-content drift.
- The **band bias penalty** charges each depth band's signed heat-content error (0–700 m, 700–2000 m, below), averaged
  over every step of the rollout *before* it is squared, as NeuralGCM's bias loss does. Averaging first cancels
  step-to-step jitter and keeps the persistent bias.

## Questions

1. Does training the base with error-persistence labels, then fine-tuning on long rollouts with snap back, give better
   one-step and multi-step skill than the snap-back control, with a stable 8-year rollout?
2. Does adding the multiscale loss, or the band bias penalty, to the snap-back fine-tune bring heat uptake down to
   OM4's without costing skill or stability?
3. (This port's own question.) Can all of this be written as plugins on `main`, and what does the library make hard?

## Arms

| Arm | Config | Starts from | Rollouts | Labels and loss |
| --- | --- | --- | --- | --- |
| Error-persistence base | `configs/base.yaml` | scratch | 8 steps, 70 epochs | error persistence, `mse` |
| Snap back | `configs/snap_back.yaml` | the base | 12 → 64 steps, 36 epochs | snap back, `mse` |
| Snap back + multiscale loss | `configs/snap_back_multiscale.yaml` | the base | 12 → 64 steps | snap back, multiscale loss |
| Snap back + band bias penalty | `configs/snap_back_band_bias.yaml` | the base | 12 → 64 steps | snap back, `mse` + band bias (weight 0.0025; the lower arm is 0.00025) |

The base is the 1° Δ-norm 2→1 control recipe (learning rate 6e-4, cosine schedule, global batch 32, seed 15) with one
change: `objective: error_persistence`. The fine-tunes share the long-rollout recipe: constant learning rate 1e-5,
EMA decay 0.99, global batch 32. The configs share `data.yaml` (official v2026-09 1° OM4, Python loader),
`model.yaml`, `rollout_validation.yaml` and `finetune_steps.yaml` through `!include`.

## Running

Each config lists `plugins: [ep_snapback]`, so `samudra` imports the script before it validates the config. The
script's directory must be on `PYTHONPATH`. `DATA_ROOT` holds `OM4.zarr` and its statistics, copied from
`s3://m2lines-pubs/Samudra/v2026-09/om4_onedeg/` (see `docs/data.md`).

```bash
export PYTHONPATH=experiments/ep-snapback
C=experiments/ep-snapback/configs

# The error-persistence base, from scratch.
uv run samudra train $C/base.yaml --experiment.data_root $DATA_ROOT

# The three fine-tunes, each from the base's EMA weights.
BASE=.LOCAL/ep_snapback_base/saved_nets/ema_ckpt.pt
for arm in snap_back snap_back_multiscale snap_back_band_bias; do
  uv run samudra train $C/$arm.yaml --experiment.data_root $DATA_ROOT --resume_ckpt_path $BASE
done
# The band bias penalty's lower arm.
uv run samudra train $C/snap_back_band_bias.yaml --experiment.data_root $DATA_ROOT --resume_ckpt_path $BASE \
  --objective.weight 0.00025 --experiment.name ep_snapback_snap_back_band_bias_lo

# Evaluate an arm: the 8-year rollout and the observation metrics.
uv run samudra eval $C/eval.yaml --experiment.data_root $DATA_ROOT --experiment.name snap_back_eval \
  --ckpt_path .LOCAL/ep_snapback_snap_back/saved_nets/ema_ckpt.pt
```

Run multi-GPU jobs with `torchrun` as `docs/run.md` and `docs/torch.md` describe. Nothing here has been trained on
`main`; the original runs used the feature branches' code (below).

The contract tests run on a laptop in about two minutes:

```bash
PYTHONPATH=experiments/ep-snapback uv run pytest experiments/ep-snapback -m "not cuda and not manual"
```

They check that error persistence charges each step only its own increment, and snap back the accumulated error; that
the error-persistence label moves with the model's state (its gradient); that a perfect prediction costs nothing under
the multiscale loss or the band bias penalty, with non-finite values on land ignored; that the global block charges a
shared error by its cell count and a cancelling one not at all; that the band bias penalty of a constant signed error is
its square, and opposite errors on alternating steps cancel; that each plugin trains a step on the repository's mock
data; and that the experiment's configs load. Planting a detached error-persistence shift, a flipped shift, squaring
before averaging, a missing std conversion, or a missing effective cell count each fails at least one test.

## What the port leaves out

- The multiscale loss's `dynamic: true` option, which wrapped it in the dynamic loss. The experiment didn't use it.
- The multiscale feature branch's rollout-validation metrics (each variable's time-mean global-mean error, and its depth
  bands). They change rollout validation, which has no plugin hook.
- The band bias penalty's gradient-norm probe (`grad_norm_probe_batches`), which logged the data loss's and the
  penalty's gradient norms separately to choose the weight. The weights it chose are kept.
- Per-batch logging of the penalty and its band errors (see the gaps below).

## Library gaps this experiment shows

Updated for the 0.6 API. The open ones are marked `# Library gap:` in `ep_snapback.py`.

Still open:

- **Objectives don't compose.** Error-persistence labels and the band bias penalty are separate objectives; using both
  would need a third. A rollout with pluggable label and penalty parts would make them independent choices.
- **A batch doesn't name its source.** A loss in physical units can't pick the right source's statistics, so the band
  bias penalty refuses multi-source training.
- **An objective config can't see the rest of the run's config.** It can't reject error-persistence labels when no
  curriculum stage rolls out past one step, where they do nothing; this port warns per stage instead.
- **A loss can't declare that it is dynamically weighted.** `TrainConfig` checks for `DynamicLossConfig` by class, so a
  plugin loss wrapping `DynamicLoss` would slip past the check that `validation_loss` scoring can't use one.
- **No config inheritance.** `!include` can fill a field but can't extend a config, so the three fine-tune configs
  repeat their 25 shared top-level lines.
- **Metric names are fixed per objective class.** The band bias penalty's band errors depend on the configured band
  edges, so `LabelledRollout` overrides the `metric_names` class attribute with a property, under a
  `type: ignore[override]`.

Resolved by the 0.6 API:

- *No seam in the rollout loop.* Both objectives copy the documented rollout recipe (`docs/concepts/rollout-recipe.md`),
  which is how the library means a step's label or a whole-rollout term to be changed. The recipe is about 20 lines.
- *An objective couldn't report metrics.* The band bias objective reports the penalty and each band's rollout-mean
  signed error as `train/batch/band_bias` and `train/batch/band_error_<top>_<bottom>m`.
- *No cell areas in the step context.* Both area-weighted losses read each cell's area from `ctx.geometry`, so they run
  on any grid the data describes, not only a rectilinear one.
- *No channel lookup by variable and level.* The band bias penalty finds its channels with `VariableView.levels_of` and
  `index`, instead of parsing channel names.
- *`ModelBatch` and `TrainBatchOutput` weren't public.* `ModelBatch` is `samudra.ModelBatch`, and `TrainBatchOutput` is
  in the public `samudra.objective` module.

## Plugin or library? A recommendation for each feature PR

All three feature PRs patch `BaseModel.forward`, `stepper.train_batch` and the old `Trainer`. `main` has since replaced
those with the emulator, objectives and the registries, and none of the three merges cleanly. Each would need a
rewrite either way, and the rewrite is the plugin in this directory.

- **Error-persistence labels** (`feature/rollout-error-persistence`): **keep it a plugin.** With the rollout recipe, the
  objective is the recipe plus a two-line label change, so the per-step label hook this section once asked for isn't
  needed. The label is
  one of a growing family: the fine-tune experiments already added blends of the two labels at fixed and ramped
  weights. The feature PR's `rollout_label` setting would have to grow with each, while the objective registry takes
  them as they come. The evidence for it is mixed so far: one-step skill improves slightly, but the snap-back fine-tunes
  from the error-persistence base warm the ocean about 1.5 times faster than OM4.
- **Multiscale loss** (`feature/multiscale-integral-loss`): **keep it a plugin.** It is a per-step loss, the shape
  `register_loss` was built for, and it needed no workaround beyond rebuilding cell areas. The fine-tune with it made
  rollouts unstable without fixing heat uptake, so nothing argues for the library maintaining it. Its rollout-validation
  metrics, the signed global-mean error by variable and depth band, are a different matter: they are a cheap drift
  diagnostic any run could use, and deserve their own library PR.
- **Band bias penalty** (`feature/signed-band-bias-loss`): **keep it a plugin.** The seams it needed (per-batch metrics,
  cell areas in the step context, and a way to add a term over the whole rollout) have landed as declared metrics,
  `ctx.geometry` and the rollout recipe. The feature PR threads a `rollout_penalty` argument through the model, stepper and trainer, which
  is the shape the objective API was built to replace. Its results are still pending. If it fixes heat uptake, promote
  it to a built-in objective then, written on the seams above.
