<!--
SPDX-FileCopyrightText: 2026 Samudra Authors

SPDX-License-Identifier: CC-BY-4.0
-->

# Systems acceptance test: the training batch protocol (#1157)

This folder records an experiment and isn't meant to merge. It tests #1157 on
Empire AI Beta, which has GB200 nodes with 4 GPUs each.

#1157 makes the training batch a protocol. A batch is anything with
`load_stats` and `counts(world_size) -> BatchCounts`, and `ModelBatch`
implements it. The loaders, `Objective` and `Trainer` are generic in the batch
type, and the trainer takes a `TrainerData` protocol. The per-batch
`progress/*` metrics come from the batch's `counts`. `train/batch/data_load_time`
is logged only when a batch has load stats. `Validation` raises in
`on_fit_start` unless `trainer.data is self.data`.

The change is mostly typing, but it sits on the training loop's hot path. So
this test runs both the default batch and a user-defined one on real
hardware. It follows the harness of
`experiments/metrics-allreduce-acceptance/` (#1151's test).

## Questions and pass criteria

These criteria were written down before the runs.

**Step time.** A run's step time is the median `train/batch/iter_time` over
every batch except the first 20 of each epoch, which leaves 312 batches. An
arm's step time is the mean over its runs. Each timing arm runs **three**
times, interleaved on one node.

**Noise.** The noise is the largest spread (max − min) among the runs of the
arms being compared. In #1151's test, one pair of baseline runs
underestimated the noise. Two runs of the same code also differed more than
runs of different code. So this test makes two changes: timing is one-sided,
because only a slowdown fails, and loss tolerances come from every same-code
pair.

| | Question | Pass if |
| --- | --- | --- |
| Q1a | Default path, step time: #1157 vs its merge-base | #1157 − base ≤ max(1% of base, noise of the base and #1157 arms) |
| Q1b | Default path, losses: the first 50 per-batch losses (rank means), same seed | Batch 0 is bit-identical across every run of every arm. Over batches 0–49, the largest relative difference between a #1157 run and a base run is ≤ 2× the largest difference between two runs of the same code (base–base, default–default, tagged–tagged). Bit-for-bit equality isn't expected: `cudnn.benchmark` is on |
| Q2a | User-defined batch, step time vs #1157's default path | tagged − default ≤ max(1% of default, noise of the default and tagged arms) |
| Q2b | User-defined batch, losses | The rule from Q1b, applied to tagged vs default. It is the same computation |
| Q3 | User-defined path under 4-GPU DDP | On every batch of every tagged run, `progress/batch_*` equals an independent count: 4 per rank × 4 ranks, × 1 step, × 180 × 360 cells, × 77 channels. Each `progress/*_seen` equals the running sum of the batch's `counts`. No `progress/*_grid_*` is logged, because the batch leaves the grids out. `train/batch/data_load_time` is logged exactly on even positions, where `load_stats` is set, and is absent where it is `None`. The default path logs the same `progress/*` as the merge-base on every batch (`gpu_seconds` aside), and `data_load_time` on every batch. Resuming from the first tagged run's epoch-1 checkpoint, the run trains epoch 2 only (176 batches). Its first loss equals the original run's first epoch-2 loss to a relative 1e-6. `optimizer_steps` (177), `sample_windows_seen` and the learning rate continue |
| Q4 | Failure mode: the stock `Validation` built with the `OceanData` that the trainer's own data wraps | The job exits non-zero by itself (not through the 600 s timeout). All 4 ranks raise the `Validation` `ValueError`, and no batch is logged. The exit comes ≤ 60 s after the logged error, and the run takes ≤ 300 s from start to exit |

## Setup

- **Code.** The baseline is #1157's merge-base with main, `c881f41c1`, from
  its own clean clone. #1157 is `980afe517` (`ed469a2ab` plus a docs commit).
  This branch adds only this folder, and `launch.sh` checks that `src/`
  matches the PR's.
- **Model and data.** The production 1° Samudra U-Net (`configs/model.yaml`)
  on 1° OM4 v2026-09 through the Rust loader, with 2 input states and 1 output,
  as in #1151's test. `hfds_anomalies` is left out, because the Rust loader
  rejects derived forcing.
- **Training.** 1-step rollouts, batch 4 per GPU, MSE, 2 epochs of 176
  optimizer steps, and one-step validation after each epoch. W&B is online, in
  group `train-batch-protocol-acceptance`. Every arm uses `configs/default.yaml`.
- **Arms.**
  - `base`: the merge-base's `samudra.train`.
  - `default`: #1157's `samudra.train`.
  - `tagged`: `tagged_train.py`, user code on #1157 (`tagged.py`):
    - `TaggedBatch` is a frozen dataclass that wraps the `ModelBatch` with its
      position in the epoch. Its own `counts` leave out the grids, and its
      `load_stats` is `None` at odd positions.
    - `TaggedLoader` wraps the stock train and validation loaders.
    - `TaggedData` is a `TrainerData[TaggedBatch]` that wraps `OceanData`.
    - `TaggedRollout` runs the built-in rollout loss on the wrapped batch.
    - `TaggedValidation` is a validation callback of its own, which computes
      the one-step loss.

    The runner builds everything else as `build_trainer` does. mypy infers
    `Trainer[TaggedBatch]` from it, and rejects `TaggedRollout` paired with
    `OceanData`.
  - `resume`: `tagged`, resumed from the first tagged run's epoch-1
    checkpoint.
  - `badval`: `tagged`, plus the stock `Validation(ocean)`.
- **Order.** One job runs base, default and tagged three times, interleaved
  on one node, then resume, then badval.

To reproduce, run this from a clean clone of this branch on a Beta login node,
with a clean clone of `c881f41c1` at `$SCR/code/samudra-c881f41c1`:

```bash
bash experiments/train-batch-protocol-acceptance/launch.sh preflight   # debug runs of every arm
bash experiments/train-batch-protocol-acceptance/launch.sh run
```

## Results

Every criterion passed. The arms ran on one 4×GB200 node, with #1157 at
`980afe517` (this branch's `6ce7afea6`) and the base at `c881f41c1`.

| Job | Arms | Elapsed |
| --- | --- | --- |
| 266297 | preflight: every arm, debug (8 batches) | 6 min 18 s |
| 266304 | base, default and tagged ×3, interleaved; resume; badval | 22 min 47 s |

Together that is 0.49 node-hours (2 GPU-hours). Logs are in
`$SCR/agent-logs/accept-batch-6ce7afea6-<job>/` and runs in
`$SCR/runs/accept-batch-*-6ce7afea6/`.

Step time is the median `iter_time` in ms, one value per run:

| | r1 | r2 | r3 | mean |
| --- | --- | --- | --- | --- |
| base (merge-base) | 142.80 | 140.67 | 140.16 | 141.21 |
| default (#1157) | 140.75 | 141.10 | 140.67 | 140.84 |
| tagged (#1157, user batch) | 140.35 | 140.69 | 140.03 | 140.36 |

| | Verdict | Numbers |
| --- | --- | --- |
| Q1a default path step time | **Pass** | #1157 − base = −0.37 ms (−0.26%). The largest slowdown allowed was 2.64 ms, the base arm's spread |
| Q1b default path losses | **Pass** | Batch 0 is 1.3687222003936768 in all 9 timing runs. The largest #1157-vs-base relative difference is 7.3e-5, against 1.1e-4 between two runs of the same code (tolerance 2.2e-4) |
| Q2a user-defined batch step time | **Pass** | tagged − default = −0.48 ms (−0.34%). The largest slowdown allowed was 1.41 ms (1%) |
| Q2b user-defined batch losses | **Pass** | Batch 0 is identical. The largest tagged-vs-default difference is 4.7e-5, against the same 2.2e-4 tolerance |
| Q3 user-defined path under DDP | **Pass**, 0 failures | Checked on all 1,056 tagged batches: `progress/batch_*` equals the independent count (16 sample windows, 16 examples, 1,036,800 cells, 79,833,600 values). Every `*_seen` equals the running sum of `counts`. No `*_grid_*` keys are logged. `data_load_time` is present on every even position and absent on every odd one. The default path's `progress/*` matches the merge-base's on all 1,056 batches, and `data_load_time` is logged on every batch. The resume trains 176 batches of epoch 2 only. Its first loss equals the original's first epoch-2 loss exactly (relative difference 0.0), and `optimizer_steps` 177, `sample_windows_seen` 2832 and lr 3e-4 continue |
| Q4 Validation with other data | **Pass** | Exit code 1 after 15.8 s from start to exit, 2.8 s after the logged error. All 4 ranks raise `ValueError: Validation scores the trainer's validation batches with its own data's grid and statistics ...` in `on_fit_start`, and no batch is logged |

### Verdict

#1157 doesn't slow down the default training loop. The default path logs
exactly what the merge-base logs, and trains to the same losses within
run-to-run noise. A user-defined batch type costs nothing measurable at this
step size (−0.3%), trains to the same losses, and reports its own counts and
load stats correctly. It also checkpoints and resumes exactly. A
`Validation` built with other data stops a 4-GPU job on every rank in under 3
seconds, before it loads a batch. mypy infers `Trainer[TaggedBatch]` for the
user's types and rejects `TaggedRollout` paired with `OceanData`.

### Observations

- **The tagged runs take 79 s, not 164 s.** That isn't a speedup of the
  loop. The stock `Validation` renders validation images for W&B in epoch 1
  (`image_every` is 10, so epochs 1, 11, ... render), which takes about 86 s
  at 1°. `TaggedValidation` renders none. Epoch 2's validation takes 0.8 s in
  the stock runs and 0.5 s in the tagged ones.
- In Q4, torchrun's summary shows one rank's exit as SIGTERM (−15), not 1.
  All four ranks printed the `ValueError` traceback first. torchrun ended that
  rank while it was exiting, after rank 0's failure.
- In this job, one pair of runs of the same code differed by 1.1e-4 within 50
  batches, more than in #1151's test (4.5e-5). Divergence from `cudnn.benchmark`
  varies from run to run. Pooling every same-code pair kept the loss criterion
  meaningful.

## Caveats

- **Small steps.** The configuration is the production 1° network with 1-step
  rollouts. A fixed per-batch cost, such as wrapping a batch, building
  `BatchCounts` or DDP walking the dataclass input, is as large a share of
  the step as it gets. Longer rollouts make it smaller.
- `TaggedBatch.counts` returns the same totals as `ModelBatch.counts`, minus
  the grids. So Q3 tells the two paths apart by the grid keys and the
  `data_load_time` pattern, and checks the totals against an independent
  count.
- The test covers one user-defined batch shape: a wrapper around
  `ModelBatch`. A batch over two grids would differ in what the objective
  reads, not in what the trainer does with it.
