<!--
SPDX-FileCopyrightText: 2026 Samudra Authors

SPDX-License-Identifier: CC-BY-4.0
-->

# Systems acceptance test: objective metrics and their all_reduce (#1151)

This folder is an experiment record and is not meant to merge. It tests #1151 on
Empire AI Beta (GB200 nodes, 4 GPUs each).

#1151 lets an objective declare scalar `metric_names` and report them from
`loss` every batch. The trainer stacks them into one vector on its device and
reduces it with one `all_reduce_mean` per step. It skips that step when no
metrics are declared, which is the case for the default `Rollout`. An optional
`Objective.validate` adds `val/<name>`, and `validation_score: {metric, mode}`
can pick the best checkpoint by any logged metric. Because the change touches
the training loop's collectives, this test checks four things on real
hardware: that the default path didn't slow down, what the feature costs per
step, that it's correct under DDP, and that a rank-inconsistent objective
fails rather than hanging.

## Questions and pass criteria

The criteria were fixed before the runs. "Step time" is the median of
`train/batch/iter_time` over each run's steady state. That is every batch
except the first 20 of each epoch, so 312 batches per run. Each timing arm runs
twice, and an arm's step time is the mean of its two medians.

| | Question | Pass if |
| --- | --- | --- |
| Q1a | Default path, step time: #1151 with the default `Rollout` vs. the merge-base | \|#1151 − base\| ≤ max(the spread between the two base runs, 0.5% of base) |
| Q1b | Default path, losses: the first 50 per-batch losses (rank means) under the same seed | Bit-for-bit equal if the two base runs are. If they aren't (`cudnn.benchmark` is on, so kernel choice can vary), the largest relative difference from #1151 to base is ≤ 2× the largest between the two base runs |
| Q2 | Feature cost: #1151 with 4 declared metrics plus `validate`, vs. #1151 default | overhead ≤ max(1% of the default step, the spread between the two default runs) |
| Q3 | Correctness under 4-GPU DDP | On every batch, `train/batch/const` = 0.25 exactly, `train/batch/rank` = 1.5 exactly (the mean of ranks 0–3), `skill` = −`loss` (relative 1e-6), and `lpc_max` ≥ `loss`. `train/mean/*` and `val/*` carry the same constants. `val/skill` is logged. The best checkpoint is the epoch with the highest `val/skill`, with that score and identity `{metric: val/skill, mode: max}` |
| Q4 | Failure mode: rank 1 leaves out a declared metric at batch 30 | The job exits non-zero, by itself (not by the 600 s timeout), within 120 s of the omission, and the log names the missing metric |

## Setup

- **Code.** The baseline is #1151's merge-base with main, `d859ba825`, from its
  own clean clone, with the default objective. #1151 moved while the test
  ran, so the arms ran at three heads: `8887ab7f0`, `c445848fe` and
  `740793659`. The results table gives each job's head. The training loop's
  metric code is the same at all three: a check, a stack, one `all_reduce`,
  and a `tolist()` for logging. Between them, the helpers became the
  `DeclaredMetrics` type and the protocols changed. This branch merges each
  head and adds only this folder, and `launch.sh` checks that `src/` matches
  the head under test.
- **Model and data.** The production 1° Samudra U-Net: the residual 2→1
  control's backbone (`configs/model.yaml`: widths 280–520, ConvNeXt blocks,
  BatchNorm, fp32, gradient checkpointing). It trains on 1° OM4 v2026-09
  through the Rust loader, 2 input states and 1 output. `hfds_anomalies` is
  left out because main's Rust loader rejects derived forcing.
- **Small compute per step.** Rollouts are 1 step long, with batch 4 per GPU,
  MSE loss, no gradient accumulation, and no rollout validation. A fixed
  per-step cost is therefore as large a share of the step as it can be in
  practice. Each run trains 2 epochs of 176 optimizer steps, with one-step
  validation after each. W&B is online (group `metrics-allreduce-acceptance`),
  as in production.
- **Arms** (`configs/`):
  - `default.yaml`: the built-in `rollout` objective. Both base and #1151 run it.
  - `metrics.yaml`: the `accept_metrics` objective (`objectives.py`). It
    declares `const` (0.25 as a CPU tensor, which exercises the device move),
    `rank` (the process's rank), `skill` (−loss) and `lpc_max` (the largest
    per-channel loss). Its `validate` reports the same names for one step, and
    `validation_score: {metric: val/skill, mode: max}` selects checkpoints.
  - `metricsfill.yaml` (added for diagnosis, after the first job): the same
    objective with `rank_from_host: false`. It builds `rank` with
    `new_full` on the device instead of `torch.tensor(x, device=cuda)`, so no
    metric copies from the host in the middle of the step.
  - `omit.yaml`: `accept_omit`, which drops `const` on rank 1's batch 30.
- **Plugins.** Both test objectives and an `accept_step_log` callback
  (`steplog.py`) load through `plugins:`. The callback writes every batch's
  scalar logs to `steplog.jsonl`, and every arm runs it, the baseline too, so
  all arms pay the same logging cost.
- **One node, interleaved.** Each job runs its arms one after another on one
  node, for example base, default, metrics, base, default, metrics, omit
  (`launch.sh run`). This removes node-to-node variation. `summarize.py`
  prints the table at the end of the job.

To reproduce, run this from a clean clone of this branch on a Beta login node,
with a clean clone of `d859ba825` at `$SCR/code/samudra-d859ba825`:

```bash
bash experiments/metrics-allreduce-acceptance/launch.sh preflight   # debug runs of each arm
bash experiments/metrics-allreduce-acceptance/launch.sh run       # all four questions
bash experiments/metrics-allreduce-acceptance/launch.sh diag      # Q2's diagnosis: default, metrics, metricsfill
bash experiments/metrics-allreduce-acceptance/launch.sh correct   # Q3 and Q4 only
```

## Results

Jobs, all on one 4×GB200 node each. Logs are in
`$SCR/agent-logs/accept-metrics-*-<job>/` and runs in
`$SCR/runs/accept-metrics-*-<tag>/`.

| Job | #1151 head | Arms (2 runs each, unless noted) |
| --- | --- | --- |
| 265630 | `8887ab7f0` | preflight. Failed at data load: main's Rust loader rejects `hfds_anomalies`, so it was removed from the config |
| 265635 | `8887ab7f0` | preflight: every arm, debug |
| 265655 | `8887ab7f0` | base, default, metrics; omit ×1 |
| 265675 | `c445848fe` | preflight: every arm, debug |
| 265676 | `c445848fe` | base, default, metrics; omit ×1 |
| 265696 | `c445848fe` | default, metrics, metricsfill (diagnosis) |
| 265735 | `740793659` | metrics ×1, omit ×1 (Q3 and Q4 only) |

Step time is the median `iter_time` in ms, one value per run:

| Job | base | #1151 default | #1151 metrics | #1151 metricsfill |
| --- | --- | --- | --- | --- |
| 265655 | 142.89, 141.20 | 141.89, 140.58 | 142.98, 142.95 | |
| 265676 | 144.63, 143.40 | 141.07, 141.41 | 142.74, 142.65 | |
| 265696 | | 143.80, 141.06 | 142.35, 144.15 | 141.19, 140.83 |

| | Verdict | Numbers |
| --- | --- | --- |
| Q1a step time, default path | **Pass: no slowdown.** The two-sided criterion fails in 265676, but only because #1151 was *faster* | 265655: #1151 −0.80 ms (−0.57%), allowed ±1.69, pass. 265676: −2.78 ms (−1.93%), allowed ±1.23, fails two-sided. Pooled over both jobs: −1.79 ms (−1.25%) |
| Q1b losses, default path | **Pass: nondeterminism only.** It fails as pre-registered in 265655 and passes in 265676 | Batch 0 is bit-identical in every pair. 265655: #1151 vs base 2.97e-5, tolerance 2.55e-5 (2 × base-vs-base 1.28e-5). 265676: 3.17e-5, tolerance 3.77e-5. Runs of the *same* code differ more: default vs default 4.31e-5, metrics vs metrics 4.45e-5 |
| Q2 feature cost | **Fails as pre-registered (+1.2% and +1.0%), but the cost is the test objective's, not #1151's** | metrics vs default: 265655 +1.72 ms (+1.22%, limit 1.41); 265676 +1.46 ms (+1.03%, limit 1.41); 265696 +0.82 ms (+0.57%, within noise). Diagnosis in 265696: metrics vs metricsfill +2.24 ms (+1.59%; metricsfill's spread is 0.36 ms), and metricsfill vs default −1.42 ms (−1.0%; default's spread is 2.74 ms) |
| Q3 correctness under DDP | **Pass** (6 runs at `8887ab7f0`/`c445848fe`, 1 at `740793659`) | All 352 batches of every run: `const` = 0.25 and `rank` = 1.5 exactly, `skill` = −`loss`, and `lpc_max` ≥ `loss`. `train/mean/*` and `val/*` carry the constants. `val/skill` equals −`val/mean/loss` exactly. The best checkpoint is epoch 2 with the top `val/skill` and identity `{metric: val/skill, mode: max}`. In preflight, `val/skill` fell in epoch 2 and the checkpoint stayed at epoch 1, as max mode should (min mode would have moved it) |
| Q4 failure mode | **Pass**: exits in 2.6 s | Exit code 1 in 2.55 s (265655), 2.67 s (265676) and 2.64 s (265735, at `740793659`) after rank 1 left out `const`, against a 120 s bound. Rank 1 raises `ValueError: An objective must report exactly its metric_names ('const', 'rank', 'skill', 'lpc_max') on every batch; missing ['const'], undeclared []`. torchrun sends SIGTERM to ranks 0, 2 and 3, which are waiting in the all_reduce, about 1.3 s later |

### What Q2's diagnosis shows

The `metrics` objective built its `rank` metric with
`torch.tensor(rank, device="cuda")` inside `loss`. That copies from pageable
host memory, and PyTorch synchronizes the stream to do it. So the host waits
for the forward pass to finish before it can queue the backward, which costs
about 2 ms per step on this model. Built on the device instead (`metricsfill`),
the same four metrics, the `const` CPU tensor that the trainer moves to the
GPU, the stack, the one `all_reduce` and the `tolist()` for logging don't add
any step time we can measure. The difference is −1.0%, inside the default
arm's spread of 1.9%. The trainer's own work is a few small kernels, one
16-byte all_reduce over NVLink and one 16-byte copy back to the host: tens of
microseconds.

The CPU constant is cheap because of where the trainer moves it: after the
batch, when the GPU is already synchronized. A metric made with a host copy
inside `loss` is expensive because it waits in the middle of the step. #1151's
docs could tell objective authors to return a CPU tensor or build on the
device (`new_full`, reductions), not `torch.tensor(x, device=...)` inside
`loss`.

### Syncs per step

The training loop on main already synchronizes CUDA twice per step:
`TrainProgress.batch` calls `torch.cuda.synchronize` before and after each
batch. It also calls `loss_value_reduce.item()`. With metrics declared, #1151
adds one GPU→CPU copy, `values.tolist()` in `DeclaredMetrics.log`, right after
the metric `all_reduce`. The GPU has already been synchronized at the end of
the batch, so that copy waits only for the small all_reduces queued after it.
With no metrics declared, it adds nothing: no collective and no copy.

### Other observations

- **The `callbacks` field's description is stale in #1151.**
  `TrainConfig.callbacks` (`src/samudra/config.py`) still says "Callbacks to
  run after Samudra's own". #1151 now runs them before `Checkpoint` and the
  loggers.
- `validate` adds about 0.15 s to each one-step validation epoch: one extra
  forward pass per validation batch (0.84 s to 1.0 s).
- Every arm, the baseline included, spends about 86 s between the last
  training batch of epoch 1 and the end of that epoch. Epoch 2 takes 0.8 s.
  #1151 didn't cause it.

## Verdict

#1151 doesn't slow down the default training loop. #1151 was 0.6% and 1.9%
faster than the merge-base in two jobs. Its losses match the baseline as
closely as two runs of the same code match each other. The feature is correct
under 4-GPU DDP, `validation_score` with `mode: max` picks the right
checkpoint, and an objective that leaves out a metric on one rank stops the job
in under 3 s. The pre-registered feature-cost criterion failed narrowly, at
1.0–1.2%. The diagnosis puts that cost in the test objective's
host-to-device copy, not in #1151's trainer code. With metrics built on the
device, the feature's cost can't be measured at this noise level, about ±1.5%
per job.

## Caveats

- **Noise is larger than one job's baseline pair suggests.** Within a job, the
  two runs of an arm differ by 0.3–2.7 ms. Across jobs and positions in the
  sequence, the default arm ranges from 140.6 to 143.8 ms. The pre-registered
  criteria used one pair as the noise estimate, which is why Q1a and Q1b each
  failed once without any change in behaviour. A finer bound would need more
  replicates.
- **Losses aren't bit-reproducible.** `set_seed` turns on
  `cudnn.benchmark`, so the backward pass isn't deterministic. Runs diverge
  from batch 1, by about 1e-5 relative within 50 batches and about 1% by
  batch 350. Batch 0's forward pass is bit-identical.
- **Small steps.** The configuration is the production 1° network, but with
  1-step rollouts and no `hfds_anomalies` channel. Production's 8-step
  rollouts take several times longer per step, so a fixed per-step cost is a
  smaller share there.
- `all_reduce_mean` reduces in place. A metric that is a view of `loss` or
  `loss_per_channel`, such as `loss.detach()`, is reduced twice: once
  through the loss and once in the metric stack. For a mean, the result is the
  same up to rounding. (The test's `skill` is `-loss`, a new tensor.)
- The `metrics` and `metricsfill` arms log 4 more scalars to W&B (online,
  group `metrics-allreduce-acceptance`) and to the step log. That is part of
  the measured cost, and it isn't distinguishable from zero.
- The test used about 1.4 node-hours of GPU time over seven jobs (about 5.5
  GPU-hours).
- Jobs 265655, 265676 and 265696 end in Slurm state FAILED. Two things cause
  that: the summarizer exits non-zero when any criterion fails, and an omit run
  is expected to fail. Every training run behaved as expected.
