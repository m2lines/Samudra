<!--
SPDX-FileCopyrightText: 2026 Samudra Authors

SPDX-License-Identifier: CC-BY-4.0
-->

# Replay-buffer training as a plugin

This experiment ports #1046's replay-buffer training to Samudra's plugin API on today's `main`, as one script
(`replay.py`) that registers an objective. It is an experiment record, not intended to merge. It asks two questions:
what does the library make hard when a researcher adds a new *training data flow*, and should #1046 merge into the
library or stay a plugin?

## The method

An ordinary training rollout always starts from a true ocean state. At inference the model starts from its own
predictions instead, and it has never trained on their errors. Training on long rollouts fixes that, at the cost of
backpropagating through every step. Replay keeps a buffer of the model's own predicted states from earlier batches and
restarts later rollouts from them. Each restart is paired with the true forcing and labels that follow the stored
state's time. The model trains on the distribution of its own outputs, and the backpropagation chain stays as short as
the ordinary rollout's.

Each rank keeps `buffer_size` entries. An entry is a *cursor*, plus a stored state once it has advanced. The cursor
holds the training window the entry started from (its *seed*) and how many model steps the model has advanced it from
there (its *lead*). Every batch, a `replay_fraction` of the rows is replaced by drawn entries. For each, the objective
reads the true window at the entry's current time (seed + lead), swaps in the stored state as the initial state, and
trains the usual rollout. Afterwards each drawn entry stores its detached state `advance_steps` model steps on. An entry
whose lead would reach the cap restarts from a random true window instead. Entries at lead 0 store nothing, because
their initial state is the true one.

**A worked example.** Take a buffer of 4 entries, a batch of 2, 4-step rollouts, a cap of 3 and five-day steps.

1. Batch 1 draws slots 1 and 3. Both are fresh, with seeds at, say, 1990-01-03 and 2001-06-10. The objective reads those
   two windows and trains from truth, like the control. Each slot then stores the model's one-step prediction at lead 1:
   slot 3 now holds the model's own forecast of 2001-06-15.
2. Batch 2 draws slots 3 and 0. For slot 3 the objective reads the true window that starts at 2001-06-15. It keeps that
   window's forcing and its labels for 06-20 through 07-05, and replaces its initial state with the stored forecast.
   The loss now measures how well the model rolls out from its own state. Slot 3 stores a two-step-old state at lead 2.
3. When slot 3 is next drawn, it trains from that two-step-old state. Its lead would then reach the cap of 3, so it
   restarts from a new random window at lead 0.

Every rollout is 4 steps long, but over the buffer's life the model trains on initial states up to `cap - 1` steps old.

## The arms

| Arm | Config | Objective |
| --- | --- | --- |
| Control | `configs/control.yaml` | `rollout`: the built-in objective, every rollout from truth |
| Replay | `configs/replay.yaml` | `replay`, with #1046's settings: `buffer_size: 32` per rank, `replay_fraction: 1` (every row, as in #1046), `max_lead_steps: [3, 5, 7]` from epochs 1, 8 and 16, `advance_steps: 1`, `refresh_every: 16` |

Both arms use the 1° Δ-norm 2→1 recipe (2 input states, 1 output, `target: {type: increments, scale: increment_rms}`,
`loss: mse` over wet cells) on #1046's 4-step rollouts. Both use a global batch of 32 (4 GPUs × 4 × accumulation 2),
learning rate 6e-4 with a cosine schedule, EMA decay 0.999, 70 epochs, and a one-year validation rollout that picks the
checkpoint. The configs share `data.yaml` (official v2026-09 1° OM4, Python loader), `model.yaml` and
`rollout_validation.yaml` through `!include`. They differ only in `objective` and in the replay arm's three equal
`steps` stages, which carry the lead-cap schedule (see the gaps below). `test_replay.py` checks that.

#1046 wrote no results for replay on the grid-state model. The evidence for it comes from the pure JEPA in #1047. There,
replay capped at one year fixed the multi-year drift as well as one-year backpropagation did, more cheaply. The best
pure JEPA combined one-year backpropagation with replay capped at two years.

## Running

The replay config lists `plugins: [replay]`, so `samudra` imports the script before it validates the config. The
script's directory must be on `PYTHONPATH`. `DATA_ROOT` holds `OM4.zarr` and its statistics, copied from
`s3://m2lines-pubs/Samudra/v2026-09/om4_onedeg/` (see `docs/data.md`).

```bash
export PYTHONPATH=experiments/replay
C=experiments/replay/configs

uv run samudra train $C/control.yaml --experiment.data_root $DATA_ROOT
uv run samudra train $C/replay.yaml --experiment.data_root $DATA_ROOT

# Evaluate an arm: the 8-year rollout and the observation metrics. The model is built-in, so no plugin is needed.
uv run samudra eval $C/eval.yaml --experiment.data_root $DATA_ROOT --experiment.name replay_eval \
  --ckpt_path .LOCAL/replay_replay/saved_nets/ema_ckpt.pt
```

Run multi-GPU jobs with `torchrun`, as `docs/run.md` and `docs/torch.md` describe. Nothing here has been trained.

The contract tests run on a laptop in about two minutes:

```bash
PYTHONPATH=experiments/replay uv run pytest experiments/replay -m "not cuda and not manual"
```

They check five things:

- A replay fraction of 0 gives exactly the stock rollout's loss and touches no buffer.
- A replayed row starts from the stored state, or from the true state at lead 0. Its forcing, labels and step times
  are the data's at seed + lead, and nothing of the loader's rows survives at fraction 1.
- A stored state is detached, on the CPU, and equal to the model's one-step prediction, and an entry restarts when it
  reaches the cap.
- The buffer keeps its size, and a refresh batch restarts as many untrained entries as it trained.
- The plugin trains an optimizer step on the repository's mock data, and the arms' configs differ only where they
  should.

Each of these planted bugs fails at least one test: reading the window at the seed and ignoring the lead, keeping the
true initial state, keeping the loader's forcing or labels, or storing the state from the wrong step. The mock data's
values don't change over time once they are cast to float32. The alignment test therefore tells windows apart by the
step times the loader attaches, and by filling the loader's batch with sentinels.

## Can an objective fetch a chosen window of truth on `main`?

**Yes, through internals, at an I/O cost.** The JEPA port (#1139) said replay can't be expressed because an objective
can't ask for a particular window of truth. That overstates it. An objective's config builds it from `build(loss,
data)`, and `data` is the run's `OceanData`. From that, reading arbitrary windows takes four calls, all of which the
loader itself uses:

```python
windows, = data.training_windows(Window(steps=stage.length, inputs=emulator.inputs))
dataset = TorchTrainDataset(windows)                   # window i starts at the split's time i
host = collate_host_batches([dataset[i] for i in indices])
batch = dataset.to_model_batch(host, device)           # normalized and masked, as the loader does it
```

`Replay.read` does exactly this. The test checks that its rows match the loader's own read of the same window, and the
data's times. The real limits:

1. **The pieces are internal.** `TorchTrainDataset` is the PyTorch adapter inside the loader, and `collate_host_batches`
   lives in `samudra.utils.train`.
2. **The reads are synchronous.** They run inside the training step, which runs inside DDP's forward, with no loader
   workers and no prefetch.
3. **The loader has already read the rows replay replaces.** At `replay_fraction: 1`, as in #1046, that whole read is
   wasted, so every batch reads twice the data, and the second half is on the critical path. #1046 avoids both
   problems: it plans an epoch of cursors up front and passes the plan to the loader as its batch sampler. A plugin
   can't do that, because `OceanData.loaders` builds its own samplers.
4. **The loader's own samples can't seed the buffer.** A batch doesn't record which windows it holds. Asking for the
   `time` input would identify them, but validation passes every window input to the emulator
   (`stepper.validate_batch`), and Samudra's network takes none, so validation would fail. Seeds are therefore drawn
   by the objective, as in #1046. For the same reason, replay supports a single source at a single stride.

The loader's distributed sampler, which #1139 also named, isn't needed. Each rank draws seeds from the whole training
period with its own RNG, as #1046 does.

## Recommendation for #1046

**Keep replay as a plugin, and merge the seams instead of the feature.** #1046 adds 800 lines, mostly a training mode
wired into `Trainer` and `TrainConfig` behind `replay is not None` branches. That is the closed kind of extension the
plugin API exists to avoid. Its value for the grid-state model is also unmeasured. Here the whole method fits in a
464-line script with the trainer untouched, and validation, checkpoints, evaluation and forecasts work unchanged.

The plugin's one real cost is I/O (limits 2 and 3 above). Three small library changes would bring it level with #1046:

- A public way to read training windows by index, such as `OceanData.read(window, indices, device) -> ModelBatch`.
- A way for an objective to supply the training batch sampler, or a registered sampler type. Replay could then plan
  its windows as #1046 does, through the loader's workers and prefetch, with no wasted reads.
- Per-rank objective state in checkpoints, so each rank's buffer survives a restart.

With those three changes, #1046's `ReplayBuffer` and `ReplayBatchSampler` could move into a plugin nearly verbatim.

## Library gaps this experiment shows

Revised in January 2027 against `main` after 0.6.0rc0 (the port was written in December 2026).

**Still open**

- **An objective config's `build` gets neither the run's seed nor the rank.** `build(loss, data)` is all it sees, so
  the config has its own `seed` and the script calls `get_rank()`. Its settings also can't be checked against the
  curriculum when the config loads (the lead caps against the stages), only at the first `window(stage)`. Closing
  either changes `ObjectiveConfig.build`'s signature, as `NetworkSpec` did for model builds, so it belongs before the
  freeze.
- **Objective state is checkpointed from rank 0 only.** Each rank's buffer is lost on resume, and the run starts again
  from fresh seeds. Since #1183, state of tensors and plain values checkpoints, so the buffer could be saved now, but
  only rank 0's. Replicating one buffer on every rank, as the observation port does, avoids this.
- **No public way to read a chosen training window.** The objective rebuilds the loader's read path from
  `TorchTrainDataset`, `collate_host_batches` and `to_model_batch`.
- **An objective can't choose which windows `OceanData`'s loader reads.** Its samplers are fixed, so replayed rows
  are read a second time, and at fraction 1 the loader's read is wasted. Data of a plugin's own (#1157, #1181) could
  plan which windows are fresh and which replayed, as the observation port does, but it would have to rebuild the
  same internal read path.
- **Objective-side reads are synchronous.** They run in the training step, inside DDP's forward, outside the loader's
  workers and prefetch.
- **A batch doesn't say which windows it holds.** So the buffer can't be seeded from loader rows, and replay supports
  a single source at a single stride.
- **`Window` isn't in `samudra`'s namespace**, though every objective's `window` returns one.

**Closed since the port**

- **Per-batch metrics.** The objective declares `metric_names = ("mean_lead",)` and reports the buffer's lead with
  each batch's loss, which reaches W&B (#1151).
- **`Rollout.loss` has no seam to change the initial state.** The recipe is public and documented
  (`docs/concepts/rollout-recipe.md`, #1161), and "starting from a stored state" is one of its variants. The loop is
  still copied, as the recipe intends.
- **`ModelBatch`, `TrainBatchOutput` and `TrainStage` are public** (#1149).
- **The epoch.** `after_batch` now gets the batch's progress, with its epoch and whether the optimizer stepped
  (#1168). The lead-cap schedule still rides on curriculum stages, which say what it needs.

## What went well

- `build(loss, data)` hands the objective the run's `OceanData`. Without that, replay would have been impossible
  without touching the trainer.
- `after_batch` runs after every micro-batch, which is exactly when a buffer should commit. Gradient accumulation
  needed no special handling.
- `ModelBatch` is plain tensors per step, so splicing replayed rows into a loader batch takes a few lines.
- `Emulator.start`, `step` and `RolloutState` keep the rollout loop small, and the target (Δ-norm increments) needs no
  replay-specific code.
- Curriculum stage changes rebuild the loaders and call `window(stage)`, so a resumed run gets the right lead cap with
  no extra state.
- Training a step on the mock data from a YAML-shaped config took a dozen lines.

## What the port leaves out

- **Checkpointing the buffer.** #1046 writes `replay_buffer_rank<r>.pt` after each epoch and restores it on resume.
  Here the buffer refills from fresh seeds. An entry reaches the cap after `cap - 1` draws, so the buffer is back to
  full depth after about `(cap - 1) × buffer_size / rows per batch` batches. That is 48 at #1046's settings, against
  about 175 micro-batches per rank in an epoch on 4 GPUs. It costs replay depth, not training progress.
- **#1046's `batches_per_epoch` setting.** Epochs here are the loader's, as in the control.
- **The `train/batch/replay_mean_lead` metric.** The mean lead goes to the text log every 100 batches.
- **Replaying an emulator's memory.** The script raises if the emulator carries memory, because only input histories
  are stored.
