<!--
SPDX-FileCopyrightText: 2026 Samudra Authors

SPDX-License-Identifier: CC-BY-4.0
-->

# Axial attention in Samudra's U-Net

This experiment ports the idea of #611 to today's plugin API. #611 (closed, written against the legacy package)
added axial and full self-attention blocks to Samudra's U-Net by changing the library: a new block, three new
config classes, and new constructor arguments on the U-Net. Here the same idea is one standalone script,
`axial_attention.py`, which changes nothing in `samudra`. It is an experiment record, not intended to merge.


**Loss.** Every arm trains with `mse`, the per-channel mean squared error over wet cells. The original runs and the Δ-norm 2→1 control used `legacy_mse`, which averages over every cell with land as zero and so weights each channel by its wet fraction: a deep level with half the surface's ocean cells counts about half as much. Results here therefore don't compare one-to-one with runs trained with `legacy_mse`; a matched comparison needs a control trained with `mse`.

## The question

Does global context at the U-Net's coarsest resolutions improve forecasts? A ConvNeXt block sees a 3×3 window
(dilated up to 8 at the coarsest level). An axial-attention block lets every cell attend to its whole latitude
column and then its whole longitude row, so one block mixes information across the globe. Basin-scale signals,
such as a wave crossing the Pacific, might travel more easily that way.

## The block

`AxialAttention(channels, num_heads)` follows #611's design. Each cell's channels are its embedding. Attention
runs along latitude, then along longitude, and each pass is pre-normalized (GroupNorm with one group) and
residual. There is no positional encoding, so attention along a row treats it as a set. The block therefore
commutes with any roll in longitude: it is periodic, as the globe is, without padding. Position comes from the
convolutions around it.

Unlike #611, each block starts as the identity: its output projections are zeroed, as
`ConvNeXtBlock.start_as_identity()` does for a ConvNeXt block. At initialization, an arm then computes exactly
what the control computes with the same seed. The arms differ from the control only by what the attention learns.

## The arms

All arms share the 1° Samudra 2 U-Net (`configs/unet.yaml`: widths 280, 380, 480, 520, BatchNorm, fp32) and the
residual 2→1 recipe: two input states, one five-day output per call, scaled increments (`target: {type:
increments, scale: increment_rms}`), `mse` (over wet cells), 8-step rollouts, 70 epochs, lr 6e-4 with cosine decay, and EMA
0.999. The data is OM4 v2026-09 at 1° (`configs/data.yaml`), read by the Python loader.

| Arm | Model YAML | Attention after | Parameters |
| --- | --- | --- | --- |
| Control | `configs/models/control.yaml` (`type: samudra`) | nothing | 83.87 M |
| Middle | `configs/models/axial_middle.yaml` | the middle block (11 × 22, 520 channels) | 86.04 M |
| Coarse | `configs/models/axial_coarse.yaml` | the middle block, and the coarsest downward and upward levels' blocks (22 × 45, 520 and 480 channels) | 90.06 M |

The middle arm corresponds to #611's attention in the U-Net's bottleneck. The coarse arm corresponds to #611's
attention in the coarsest encoder level, mirrored in the decoder. #611 replaced the middle block with attention.
Here attention is appended after it, so that each arm can start as the control. The attention arms have 3–7%
more parameters than the control. If an arm wins, a control widened to the same size would show whether the gain
came from attention or from capacity.

## Running it

The model type is a plugin. `configs/train.yaml` and `configs/eval.yaml` list it under `plugins:`, so run with this
directory on the import path. `DATA` is a local copy of `s3://m2lines-pubs/Samudra/v2026-09/om4_onedeg/`,
including `OM4_increment_rms.zarr` (see `docs/data.md` for `rclone`).

```bash
cd experiments/axial-attention
export PYTHONPATH=$PWD
DATA=/path/to/om4_onedeg

# Train each arm. Without --model, train.yaml trains the control.
samudra train configs/train.yaml --experiment.data_root=$DATA --experiment.name=axial-control
samudra train configs/train.yaml --experiment.data_root=$DATA --experiment.name=axial-middle \
  --model=@configs/models/axial_middle.yaml
samudra train configs/train.yaml --experiment.data_root=$DATA --experiment.name=axial-coarse \
  --model=@configs/models/axial_coarse.yaml

# Evaluate each arm: the eight-year rollout from 2014-10, plus the observation scores.
samudra eval configs/eval.yaml --experiment.data_root=$DATA --experiment.name=axial-control-eval \
  --ckpt_path=.LOCAL/axial-control/saved_nets/ema_ckpt.pt
samudra eval configs/eval.yaml --experiment.data_root=$DATA --experiment.name=axial-middle-eval \
  --model=@configs/models/axial_middle.yaml --ckpt_path=.LOCAL/axial-middle/saved_nets/ema_ckpt.pt
samudra eval configs/eval.yaml --experiment.data_root=$DATA --experiment.name=axial-coarse-eval \
  --model=@configs/models/axial_coarse.yaml --ckpt_path=.LOCAL/axial-coarse/saved_nets/ema_ckpt.pt
```

Tests, on toy sizes and the root suite's cached mock OM4 data:

```bash
OMP_NUM_THREADS=2 uv run pytest experiments/axial-attention -m "not cuda and not manual"
```

They check that the block commutes with longitude rolls, that an arm computes exactly what the control does at
initialization, and that `type: samudra_axial` loads through `plugins:`, trains, and moves its attention off the
identity.

## Library gaps this experiment shows

Rechecked against the 0.6 API: all are still open. The port itself only moved `build_network` to take a
`NetworkSpec` and the configs to `model.precision`.

- **A stage can replace its block but not append to it.** Wrapping the block in `nn.Sequential` renames its
  parameters (`unet.layers.4.*` becomes `unet.layers.4.0.*`).
- **No warm start across architectures.** `finetune` loads checkpoints strictly, so an arm can't start from the
  trained control's weights, even though identity-started blocks exist for exactly that. The renamed and the new
  keys would both need mapping by hand.
- **Blocks inside the U-Net see only features.** They don't get the batch context (wet mask, coordinates), so
  attention attends over land cells and can't take a land mask or a latitude-aware position encoding. #611 had
  the same limit.
- **`start_as_identity` belongs to `ConvNeXtBlock` alone.** There is no protocol for residual blocks, so each new
  block reimplements it, and code can't call it on any stage's block generically.
- **Plugins load only by module name.** The directory must be on `PYTHONPATH`, `plugins:` can't name a file
  relative to the config, and the command line can't set it, so even the control's config lists the plugin.
- **A script plugin's version isn't recorded.** A run's `plugin_sources` names the module (`axial_attention`)
  with no package version or content hash, so a checkpoint doesn't say which version of the script built it.
- **`!include` reads only filesystem paths, not bundled presets.** `configs/data.yaml` and `configs/eval.yaml`
  copy blocks from `src/samudra/configs/data/` instead of including them.
- **The mock OM4 data isn't public.** `tests/conftest.py` builds it, so a plugin's tests find its cache by
  convention and skip without it.
- **The fast loader can't read derived anomalies.** The Rust loader rejects `hfds_anomalies`, which this
  recipe's forcing includes, so the Python loader is required. An earlier preflight of the residual 2→1 control
  on Torch measured it at about 26 s per batch at 1°, slow enough to starve the GPUs.

## What went well

- A new model type is a config subclass with three fields and a `build_network` that calls `super()` and edits
  the U-Net. Every `type: samudra` field still applies, so each arm is a few lines of YAML.
- The U-Net's named stages report their widths, so sizing each attention block takes one attribute. The
  coarsest upward level runs at the coarsest downward level's resolution, so "the coarsest n levels" means the
  same thing on both sides.
- A level's output is its skip, whatever its block is. #611 had to fix the U-Net so that attention output
  reached the skip connections; here that comes for free.
- Editing the network after `super().build_network()` draws the control's parameters first. With identity-started
  blocks, arm and control are exactly equal at initialization (`torch.equal`), which makes the comparison clean.
- The plugin trains through the real config path (`plugins:`, `type:`, `samudra train`) with no glue code.
