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

Pending.
