<!--
SPDX-FileCopyrightText: 2026 Samudra Authors

SPDX-License-Identifier: Apache-2.0
-->

# Δ-norm 2→2 with a step curriculum and a fine-tune

This is an experiment record, not intended to merge. It ports two earlier experiment branches,
`experiment/delta-norm-2to2` and `experiment/delta-norm-2to2-step-curriculum`, to `main`. Both had patched the
library. Here the whole experiment is configuration: no plugin and no library change.


**Loss.** Every arm trains with `mse`, the per-channel mean squared error over wet cells. The original runs and the Δ-norm 2→1 control used `legacy_mse`, which averages over every cell with land as zero and so weights each channel by its wet fraction: a deep level with half the surface's ocean cells counts about half as much. Results here therefore don't compare one-to-one with runs trained with `legacy_mse`; a matched comparison needs a control trained with `mse`.

## The question

**Δ-norm** is GraphCast-style residual normalization. The network predicts a unit-scale increment `d` for each channel,
and the next state is the previous one plus `q·d`. Here `q = τ/σ`: `τ` is the channel's RMS five-day change over ocean
cells, and `σ` is the state's normalization std. The loss compares `d` with the true increment divided by `q`, so every
channel's error counts in units of its own typical change.

- **Δ-norm 2→1** takes two input states and predicts one five-day step per model call. It is the current control.
- **Δ-norm 2→2** (Yuan's residual model) takes two input states and predicts two *chained* steps per call:
  `z1 = x[t] + q·d1` and `z2 = z1 + q·d2`, with gradients flowing through `z1`. The label for the second step is
  anchored on the predicted `z1`, not the true one.

In earlier runs on v2026-09, 2→2 recovered the upper-ocean warming trend that 2→1 misses. The question here is whether
that holds when both are trained the same way: from scratch with a rollout step curriculum, then fine-tuned on long
rollouts.

## The arms

Each arm is two jobs. Job 1 trains from scratch. Job 2 fine-tunes from job 1's final EMA weights. The arms differ only
in `data.output_steps` and in rollout lengths, which are matched by horizon in days.
`test_configs.py::test_arms_differ_only_in_output_steps` checks this.

| Job | Epochs | Horizon in days by stage | 2→1 calls | 2→2 calls | Batch per GPU × accumulation |
| --- | --- | --- | --- | --- | --- |
| 1: from scratch | 70, lr 6e-4 cosine | 10 / 20 / 40 / 80 / 160, from epochs 1 / 45 / 55 / 62 / 67 | 2 → 32 | 1 → 16 | 4×1, then 2×2 at 80 days, then 1×4 at 160 |
| 2: fine-tune | 36, lr 1e-5 constant | 60 / 80 / 120 / 160 / 240 / 320, six-epoch stages | 12 → 64 | 6 → 32 | 2×2, then 1×4 from 240 days |

Shared settings:

- data: official v2026-09 1° OM4, trained on 1975–2013-09, with the Python loader;
- network: the 1° U-Net with BatchNorm, in fp32;
- target: `{type: increments, scale: increment_rms}`, where `τ` comes from the published `OM4_increment_rms.zarr`;
- loss: `mse` (over wet cells; see Loss below);
- seed 15, and EMA 0.999 in job 1 and 0.99 in job 2;
- 8 GPUs, for an effective batch of 32 in every stage.

The fine-tune follows the 2→1 two-job recipe: a fresh optimizer and a fresh EMA, epochs counted from 1, and a constant
learning rate.

The earlier 2→1 curriculum run spent epochs 1–29 on a 5-day horizon. 2→2 can't train on a horizon shorter than one call
(10 days), so this control starts at 10 days instead.

## Files

| File | What it is |
| --- | --- |
| `configs/sources.yaml` | The 1° OM4 source and splits, shared by both arms' data configs |
| `configs/data_2to1.yaml`, `configs/data_2to2.yaml` | Loader and steps per call (1 or 2 outputs) |
| `configs/model.yaml` | The network and the Δ-norm target, shared by both arms |
| `configs/train_2to{1,2}.yaml` | Job 1: training from scratch with the step curriculum |
| `configs/finetune_2to{1,2}.yaml` | Job 2: the late + long fine-tune from job 1's `ema_ckpt.pt` |
| `configs/eval_2to{1,2}.yaml` | The eight-year rollout from 2014-10, plus the observation metrics |
| `test_configs.py` | Checks that every config validates, that the arms are matched, and that each fine-tune starts from its own base run |

## Commands

Run these from the repository root, with `DATA` pointing at a local copy of `Samudra/v2026-09/om4_onedeg/`. The
fine-tune finds job 1's checkpoint under `.LOCAL/`, so run both jobs from the same directory. For one arm (replace `2to2`
with `2to1` for the control):

```bash
C=experiments/delta-norm-2to2/configs
RUN="uv run torchrun --standalone --nnodes=1 --nproc_per_node=8 -m samudra.train"

$RUN $C/train_2to2.yaml --experiment.data_root $DATA      # job 1 -> .LOCAL/delta_norm_2to2_base/
$RUN $C/finetune_2to2.yaml --experiment.data_root $DATA   # job 2 -> .LOCAL/delta_norm_2to2_finetune/

for job in base finetune; do
  uv run samudra eval $C/eval_2to2.yaml --experiment.data_root $DATA \
    --ckpt_path .LOCAL/delta_norm_2to2_$job/saved_nets/ema_ckpt.pt \
    --experiment.name delta_norm_2to2_${job}_eval
done
```

To check the configs:

```bash
uv run pytest experiments/delta-norm-2to2/test_configs.py
```

## What went well

- **2→2 is plain config.** On `main`, `target: increments` with `output_steps: 2` already chains the outputs
  (`z2 = z1 + q·d2`, with gradients through `z1`). It also anchors the label's second increment on the predicted `z1`,
  as in Yuan's objective. The earlier branch had to patch three model classes to get this. The library's
  `tests/test_normalized_delta.py::test_chained_two_heads_match_the_two_head_objective` checks it against her
  two-head loss.
- **The curriculum is a list of stages**, each with its own batch size and accumulation, so a constant effective batch
  takes no feature branch.
- **Fine-tuning is two settings.** `finetune: true` plus `resume_ckpt_path` pointed at `ema_ckpt.pt` starts from the
  EMA weights, with a fresh optimizer and a fresh EMA at this config's decay.
- **A constant learning rate is `scheduler: null`.** The earlier fine-tune had used `cosine_with_tail` with
  `tail_lr` equal to `learning_rate` to get one.
- **Mismatches fail loudly.** A checkpoint records its target and `q`, so evaluating it with the wrong `model.target`
  or another increment RMS store raises an error that names the right setting.

## Library gaps this experiment shows

Rechecked against the 0.6 API: all of these are still open. The first is the cheapest to fix: reject
`preemptible` with `finetune` when the config validates, or let a fine-tune resume from its own checkpoint.

- **Fine-tunes can't be preempted and resumed.** `preemptible` defaults to `true`, and with `finetune: true` it fails
  at job start on a bare `assert`, not at config validation. A fine-tune that restarts begins again from the base
  weights.
- **Curriculum lengths count model calls, not days.** `rollout_validation` already takes `days`, but `steps` doesn't.
  Matching horizons across arms with different `output_steps` means writing each arm's lengths by hand.
- **The batch size is per GPU.** The effective batch depends on the launch's world size, which the config doesn't
  record. "Constant effective batch 32" is arithmetic the config can't express or check.
- **Configs compose only by whole-file `!include`.** A preset can't be included with one field overridden (say
  `data.output_steps` or `model.target`), and two train configs can't share a base. So the data, model and train files
  are copies that differ in two to four lines.
- **`!include` can't name a bundled preset.** It takes only a path relative to the including file, so the eval
  configs reach the observation preset through `../../../src/`.
- **Nothing links a fine-tune to its base run.** `resume_ckpt_path` is a path relative to the working directory, built
  from the base config's `base_output_dir` and `name`. Only this experiment's test ties the two together.
- **Eval re-states the model and data.** The training run saves its `config.yaml`, but eval needs its own data and
  model sections, one eval config per arm, and `--ckpt_path` with `--experiment.name` for each checkpoint.
- **The Rust loader rejects the derived `hfds_anomalies` channel**, so these 1° runs use the Python loader. That took
  about 26 s per batch against 2.5 s of GPU time per step. An open pull request lets the Rust loader read a stored
  copy of the channel.
