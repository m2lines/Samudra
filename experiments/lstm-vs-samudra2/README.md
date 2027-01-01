<!--
SPDX-FileCopyrightText: 2026 Samudra Authors

SPDX-License-Identifier: CC-BY-4.0
-->

# Can an LSTM beat Samudra 2?

*Experiment record, not intended to merge. Written by Claude Code (Claude Opus 5.5). The pre-registration — the
literature review, baselines, metrics fixed in advance and the rule for a win — is in #1114. This copy rebuilds the
experiment's code on `main` as three standalone scripts.*


**Loss.** Every arm trains with `mse`, the per-channel mean squared error over wet cells. The original runs and the Δ-norm 2→1 control used `legacy_mse`, which averages over every cell with land as zero and so weights each channel by its wet fraction: a deep level with half the surface's ocean cells counts about half as much. Results here therefore don't compare one-to-one with runs trained with `legacy_mse`; a matched comparison needs a control trained with `mse`.

## The question

A recurrent network carries a hidden state from one step to the next; Samudra 2 sees only its two newest input
states. Samudra sees a reduced state (1° five-day means, no sea ice, no sub-grid eddies), and the dynamics of a
reduced state aren't Markovian: the unresolved part acts as a memory term (Mori–Zwanzig). The question splits in
three:

- **Q1, memory.** Does adding a hidden state to the residual 2→1 Samudra U-Net improve its 8-year rollout? The
  architecture stays the same; only the memory changes.
- **Q2, backbone.** Can an LSTM over a coarse latent, rolled forward without re-encoding its own predictions
  (WeatherMesh-3), replace the U-Net?
- **Q2b, rollout alone.** Q2 changes the rollout, the memory and the encoder at once. Q2b keeps the control's own
  U-Net, split into encoder and decoder, and changes only the rollout.

| Arm | Model (`configs/models/`) | What it isolates |
| --- | --- | --- |
| control | `control.yaml`, the stock `type: samudra` | |
| mem | `mem.yaml`: `unet_memory`, a min-gated ConvGRU after each of the decoder's 3 coarsest skip merges, carried through the whole rollout | memory |
| reset | `reset.yaml`: `mem` with `carry: false`, its state reset every call | parameters without memory |
| latent | `latent.yaml`: `latent_lstm`, its latent rolled forward | a recurrent backbone |
| markov | `markov.yaml`: `latent_lstm`, re-encoded every call | the backbone without memory |
| anchored | `anchored.yaml` with `objectives/anchored.yaml`: `latent`, its forget gate capped and a consistency loss | guards against drift |
| rolled | `rolled.yaml`: `rolled_unet`, the control's latent rolled forward by a processor | the rollout alone |
| rolled_markov | `rolled_markov.yaml`: `rolled_unet`, re-encoded every call (the control exactly) | |

Every new piece starts as the identity (the memory cells' readouts and the rolled processor's blocks start at
zero), so a memory arm starts from the control's output.

## Code

Each question is one script that imports only `samudra`, never the others:

| Script | Registers | Arms |
| --- | --- | --- |
| `memory.py` (Q1) | model `unet_memory` | mem, reset |
| `latent_lstm.py` (Q2) | model `latent_lstm`, objective `consistent_rollout` | latent, markov, anchored |
| `rolled_unet.py` (Q2b) | model `rolled_unet` | rolled, rolled_markov |

The scripts repeat what they all need, on purpose: each defines its own recurrent emulator, its own `build`, and
its own checkpointing. Comments marked "Each script repeats this" say what the library lacks; the list is below.

The two U-Net scripts are written against the U-Net's stage API (#1120) and remixable blocks (#1119):
`memory.py` runs `encode`, `middle` and each up level's `upsample`, `merge` and `block`, with a cell between merge
and block, each cell sized from `skip_channels` and padding with `unet.padding`. `rolled_unet.py`'s encoder is
`embed → unet.encode → middle` and its decoder `unet.decode → head`; its latent is `UNetFeatures`, a pytree, so the
rollout carries and detaches it without extra code; its processor builds blocks with `unet.create_block`, starts
them with `start_as_identity()`, adds only `branch(x)`, and joins levels with `SkipMerge`.

## Running an arm

Each script is a plugin, and the stage configs list all three under `plugins:`, so the experiment's directory
goes on the import path and the stock commands run every arm:

```bash
export PYTHONPATH=experiments/lstm-vs-samudra2
D=experiments/lstm-vs-samudra2/configs

# Base training (70 epochs of 8-call rollouts), then the long-rollout fine-tune (12→64 calls).
samudra train $D/train.yaml --model=@$D/models/mem.yaml --experiment.name=mem-base
samudra train $D/finetune.yaml --model=@$D/models/mem.yaml \
    --model.init_from=RUNS/mem-base/saved_nets/ema_ckpt.pt --experiment.name=mem-ft

# The 8-year free run, from the two true starting states.
samudra eval $D/eval.yaml --model=@$D/models/mem.yaml \
    --ckpt_path=RUNS/mem-ft/saved_nets/ema_ckpt.pt --experiment.name=mem-eval
```

The anchored arm adds `--objective=@$D/objectives/anchored.yaml` to both trainings. A memory arm can also start
from the control's weights (`--model.init_from=CONTROL/saved_nets/ema_ckpt.pt`); its cells start fresh. The control
fine-tunes the stock way (`--resume_ckpt_path=... --finetune=true --preemptible=false`). Eval hands each chunk's
rollout state to the next, so memory carries through the whole 8-year run.

Data goes through the Python loader (`loading: cpu`), which derives `hfds_anomalies`; main's Rust loader can't
(#1064).

## Tests

`uv run pytest experiments/lstm-vs-samudra2` (not part of the root suite). One file per script checks its
contract: the memory cells and the rolled processor start as the identity; decoding the rolled arm's encoding is
the control exactly; a latent replaces the history; memory carries only with `carry`; the control's weights warm-
start a memory arm. `test_memory.py` also trains a tiny memory arm with `samudra train`'s code and runs it through
`samudra eval`'s on the root suite's mock OM4 data (skipped until a root test has cached it).

## Library gaps this experiment shows

Each is a pattern the scripts repeat, or work around. Updated for the 0.6 API.

Still open:

1. **No recurrent emulator.** All three scripts define the same ~15-line `Emulator` subclass that threads memory
   through `predict`, with a `carry` switch. Main has one only as a test demo.
2. **`Emulator.for_data` can't pass a subclass's own settings** (here `carry`), so each script's `build_emulator`
   repeats what `for_data` reads from the data and calls `target.check_land` itself. #1185 fixes this.
3. **No per-step checkpointing on main** (#1122). The latent arms checkpoint their own blocks.
4. **`UNetBackbone._run` is private.** `memory.py` copies the five lines that apply `checkpointing: all` to its
   own loop over the stages.
5. **The U-Net keeps `create_block` but not its upsampler builder,** so `rolled_unet.py` names
   `ZonallyPeriodicBilinearUpsample` itself; and `SkipMerge` needs a `DropPath`, imported from
   `samudra.models.modules.blocks`.
6. **The stock fine-tune loads strictly,** so a memory arm warm-starts from the control through its own
   `init_from`, with a key mapping.
7. **Plugins can't be named on the command line,** so every stage config lists all three scripts; and `--model=@`
   merges into a YAML's model rather than replacing it, so no stage config names a default model.
8. **No per-step forecast callback** (#1121 closed unmerged), so the state statistics #1129 logged during a
   forecast are gone here.

Resolved by the 0.6 API:

* *`BaseModelConfig.build` always made a plain `Emulator`.* Each model now overrides `build_network(spec)` for its
  network and `build_emulator` for its emulator, instead of building the stock one and re-wrapping its pieces.
* *`Rollout` had no per-step hook, and the true history advanced through the private `_advance_history`.*
  `consistent_rollout` now copies the documented rollout recipe (`docs/concepts/rollout-recipe.md`), which is the
  intended way to add a term, and uses the public `advance_history`. It reports its consistency term as a declared
  metric (`train/batch/consistency`).
* *Each arm wrapped its U-Net calls in `Samudra.autocast`.* Precision is the emulator's (`model.precision`), and
  `step` applies it to the whole network, as it does for the control.

## What this copy drops, compared with #1129

- The unmerged branches #1129 merged: the scorecard (#991, #997), the forecast pieces (#1118, #1121), per-step
  checkpointing (#1122) and the Rust loader's stored anomalies (#1064). Score runs by merging the scorecard into
  a results branch.
- `common.py`, `forecast.py` and the state-statistics logging (they need #1121); `samudra eval` forecasts instead.
- The launchers (`launch*.sh`, `arms.sh`, `smoke.sh`, `beta.sbatch`); the commands above replace them.
- The checkpointed-rollout objective file; the latent arms checkpoint inside their networks instead.
- Two property tests (the memory state stays in [-1, 1]; the latent LSTM is periodic in longitude), keeping only
  the contract checks above.
