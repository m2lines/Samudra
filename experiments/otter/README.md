<!--
SPDX-FileCopyrightText: 2026 Samudra Authors

SPDX-License-Identifier: CC-BY-4.0
-->

# Otter's Swin architecture in place of Samudra's U-Net

This experiment answers a maintainer's question in code: how could we use the architecture of Otter Weather in
place of Samudra's ConvNeXt U-Net? It is a design test of the library's plugin API and an experiment record, not
intended to merge. One standalone script, `otter.py`, ports Otter's network and changes nothing in `samudra`.

Otter Weather is by Cristiana Diaconu, Jonas Scholz, Aliaksandra Shysheya, Stratis Markou, Payel Mukhopadhyay, Miles
Cranmer and Richard E. Turner ("Otter Weather: Skillful and Computationally Efficient Medium-Range Weather
Forecasting", arXiv 2606.26421; code at https://github.com/cambridge-mlg/otter under the MIT License). The code
`otter.py` adapts from it keeps Otter's copyright notice, and the file is licensed under both Apache-2.0 and MIT.

## What Otter is

Otter forecasts the atmosphere (ERA5 at 1.5°, a 121 × 240 grid) in 6-hour steps. It trains in under 3.5 A100-days,
about the budget Samudra trains with. Its network is a Swin transformer (Liu et al. 2021) shaped as a U-Net:

1. **Tokens.** A strided convolution turns each 2 × 2 patch of cells into a token, a vector of width D.
2. **Shifted-window attention.** Each token attends only to the tokens in its window of 15 × 15 tokens. A Swin
   block has two attention layers. The second rolls the grid by half a window first, so the windows straddle the
   first layer's boundaries and information crosses them. A 2-D rotary embedding (RoPE) makes attention depend on
   two tokens' offset within the window. Each attention layer is followed by a SwiGLU feed-forward layer, or
   optionally by a mixture of experts with a load-balancing loss.
3. **U-Net.** A 2 × 2 strided convolution halves the token grid between stages, and a transposed convolution
   doubles it on the way up. Each skip is concatenated and fused by a 1 × 1 convolution. Otter's released config
   (`otter/experiment/config/base.yaml`) has width 2304, 16 heads and 1, 4, 1, 4 and 1 Swin blocks per stage.
4. **Inputs and output.** A Fourier embedding of the date (16 periods, 3 hours to a year) is concatenated to the
   input channels at every cell, along with a Fourier embedding of each token's latitude and longitude. A
   transposed convolution maps tokens back to cells, and the network predicts the change from the newest input.
5. **Training.** The loss is a latitude-weighted RMSE. Training runs one-step, then fine-tunes on rollouts that
   grow from 4 to 12 steps.

### Window attention on the ocean grid

Take the 1° OM4 grid, 180 × 360 cells. With patch 2, each token covers 2° × 2°, and the tokens form a 90 × 180 grid.
Windows of 15 × 15 tokens are 30° squares, 6 rows by 12 columns of them, 72 windows of 225 tokens each. One
attention layer computes 72 × 225² ≈ 3.6 million scores, against 16,200² ≈ 262 million for full attention over all
tokens: 72 times fewer.

Follow a Gulf Stream token at 36–38°N, 72–70°W (token row 63, column 144). In the first layer its window spans
rows 60–74 and columns 135–149: 30–60°N, 90–60°W. The second layer rolls the grid by 7 tokens (14°) in both
directions, so the token's window becomes rows 53–67 and columns 143–157 of the original grid: 16–46°N, 74–44°W. The
second layer reaches 14° south and 16° east of the first window's edges.
After a downsampling convolution, a token covers 4° and a window 60°, nearly the North Atlantic's width.

The roll wraps around. In longitude that is the globe's own periodicity, so it needs no padding. In latitude it puts
the last 7 rows (76–90°N) above the first 8 (90–74°S) in one window, the Arctic beside Antarctica. Otter's
`use_attention_mask` blocks attention between the two groups; its base config leaves it off.

## The mapping

| Otter (`cambridge-mlg/otter`) | Here |
| --- | --- |
| ERA5, 1.5°, 121 × 240, 6-hour steps, 4 input states | OM4 v2026-09, 1°, 180 × 360, 5-day steps, 2 input states (`data.input_steps`) |
| History and variables flattened into channels | Samudra stacks history by time into channels already |
| `TimeEmbedding`: 16 periods, 3 hours to 365 days, of the newest input's time (the paper says the target's) | The date from `inputs = ("time",)` (the predicted state's, in the data's calendar), 16 periods from 10 to 365.25 days, as input channels |
| `ImageTokeniser`, kernel 3 × 2, stride 2 (121 rows are odd) | Kernel and stride both the patch size: 180 rows are even, and without overlap nothing needs padding |
| `SpatialEmbedding`, latitudes spaced evenly from pole to pole | `TokenPositions`, from the step context's coordinates, averaged over each patch |
| 2-D RoPE (complex numbers) | `rope_2d` (real cosines and sines, so every buffer is real) |
| `EfficientMultiHeadAttention` (xformers) | `WindowAttention` (PyTorch's scaled-dot-product attention) |
| `SwinTransformerBlock`, `use_attention_mask` | `SwinBlock`, `pole_mask`, plus a land mask |
| `SwiGLUMLP`, `MixtureOfExperts` | `SwiGLU`, `MixtureOfExperts` |
| Load-balancing losses added to the loss in `train.py` | Objective `rollout_with_aux` |
| Down and up 2 × 2 convolutions, 1 × 1 fusion, final transposed convolution | The same |
| Residual added to the newest input, in normalized units | `target: {type: increments, scale: increment_rms}`, the Δ-norm 2→1 recipe |
| Latitude-weighted RMSE, weighted by pressure level | `loss: mse`, over wet cells, as the control |
| Muon, lr 2e-4, 500 warmup steps, cosine, weight decay 0.1, fp16 | The control's recipe: Adam, lr 6e-4, cosine, EMA 0.999, fp32 |
| One-step training, then rollout fine-tuning from 4 to 12 steps | The control's 8-step rollouts throughout; `steps:` stages or a `finetune: true` run could follow Otter |
| Gradient checkpoint per rollout step | `checkpointing: all`: per Swin block |

I checked the ported RoPE, mixture of experts, window partition and pole mask against Otter's own functions on
random inputs (outputs equal), outside the test suite.

## The arms

Every arm uses the same data, target (scaled increments), loss (`mse` over wet cells) and training recipe
(`configs/train.yaml`: 70 epochs of 8-step rollouts, Adam at lr 6e-4 with cosine decay, EMA 0.999), on OM4 v2026-09
at 1° read by the Python loader (`configs/data.yaml`). Only the network differs. FLOPs are one forward call, one
five-day step, counted by `python otter.py configs/models/*.yaml`.

| Arm | Model YAML | Network | Parameters | Forward FLOPs |
| --- | --- | --- | --- | --- |
| Control | `control.yaml` (`type: samudra`) | Samudra 2's ConvNeXt U-Net | 83.87 M | 1.44 T |
| Otter | `otter.yaml` (`type: otter`) | Patch 2: 90 × 180 tokens, then a 45 × 90 bottom; 1, 4 and 1 Swin blocks; width 720, 12 heads | 80.90 M | 1.37 T |
| Otter, patch 3 | `otter_p3.yaml` (`type: otter`) | Otter's own token grids (60 × 120, 30 × 60, 15 × 30) and depth (1, 4, 1, 4, 1); width 512, 8 heads | 77.40 M | 0.44 T |
| U-Net + Swin | `samudra_swin.yaml` (`type: samudra_swin`) | The control's U-Net with a Swin block after the 90 × 180 and 45 × 90 levels' blocks, down and up | 98.33 M | 1.72 T |

The two Otter arms differ in their patch size. Patch 2 is Otter's and keeps 2 × 2 cells per token, which matters
along coasts. Patch 3 reproduces Otter's token grids and depth exactly, at a third of the FLOPs. Both arms set
drop-path to 0 rather than Otter's 0.1, because the trainer's DDP can't run blocks that skip themselves (see the
library gaps). `otter_moe.yaml` swaps SwiGLU for Otter's mixture of experts. It isn't one of the arms: at Otter's
expert sizes it has 449 M parameters, and it runs on one GPU only.

## Results at 1°

Trained at 1° on Empire AI Beta with Samudra 2's data and base-plus-fine-tune recipe, Otter (patch 2) forecasts
better than Samudra 2 in the short term and worse over long rollouts. Its one-step validation loss is 19% lower,
and its 8-year RMSE is 8–31% higher, depending on the variable. The full write-up is
[reports/beta-1deg.md](reports/beta-1deg.md).

## Running it

The model types are a plugin. `configs/train.yaml` and `configs/eval.yaml` list it under `plugins:`, so run with
this directory on the import path. `DATA` is a local copy of `s3://m2lines-pubs/Samudra/v2026-09/om4_onedeg/`,
including `OM4_increment_rms.zarr` (see `docs/data.md` for `rclone`). The YAMLs have no model, so every command
names one.

```bash
cd experiments/otter
export PYTHONPATH=$PWD
DATA=/path/to/om4_onedeg

for ARM in control otter otter_p3 samudra_swin; do
  samudra train configs/train.yaml --experiment.data_root=$DATA --experiment.name=otter-$ARM \
    --model=@configs/models/$ARM.yaml
  # The eight-year rollout from 2014-10, plus the observation scores.
  samudra eval configs/eval.yaml --experiment.data_root=$DATA --experiment.name=otter-$ARM-eval \
    --model=@configs/models/$ARM.yaml --ckpt_path=.LOCAL/otter-$ARM/saved_nets/ema_ckpt.pt
done

# The mixture of experts needs its load-balancing loss in the objective, and one GPU.
samudra train configs/train.yaml --experiment.data_root=$DATA --experiment.name=otter-moe \
  --model=@configs/models/otter_moe.yaml --objective.type=rollout_with_aux

# Parameters and forward FLOPs of each model YAML.
python otter.py configs/models/*.yaml
```

Tests, on toy sizes and the root suite's cached mock OM4 data:

```bash
OMP_NUM_THREADS=2 uv run pytest experiments/otter -m "not cuda and not manual"
```

They check that the network commutes with longitude rolls of whole bottom windows (with land, pole masks and the
date embedding on), that ocean tokens never attend to land tokens, that shifted windows cross the poles only
without the pole mask, that a zero output head forecasts persistence through scaled increments, that the date
changes the output, that the load-balancing loss joins the training loss (and that the stock objective refuses to
drop it), that the U-Net arm computes exactly what the control does at initialization, and that both model types
train from a config through `plugins:` and forecast on the mock data.

## Answers

### Can a non-U-Net network drop into Samudra's emulator?

Yes. `type: otter` subclasses `BaseModelConfig`, and its `build_network` returns the Swin U-Net. The `Emulator`,
the scaled-increments target, the data, the loss, the trainer, EMA, rollout validation and `forecast` are unchanged.
The network's `forward(prognostic, boundary, ctx)` receives the step context, so it can read the land mask, and
Otter's residual on the newest input is exactly Samudra's `Increments` target.

The date needed more. The emulator, not the network, declares the step inputs it wants, as the class attribute
`inputs = ("time",)`. So `otter.py` defines a one-line `DatedEmulator` subclass, and the config overrides `build`
as well as `build_network` to use it. After that the data supplies the date in training, validation and forecasts,
and the default `predict` passes it to the network as `time=`. The test that trains from a config would fail with
the network's own `TypeError` if the date didn't arrive.

### How does Otter fit the ocean grid?

**Windows.** With patch 2 and window 15, the 1° grid gives 90 × 180 tokens, 6 × 12 whole windows, and 45 × 90 after
one downsampling, 3 × 6 windows, all without padding. Otter's second downsampling would give 22.5 × 45 tokens, and
no window divides 22 rows. The patch-2 arm therefore stops one stage short and moves Otter's 4-block stage to the
bottom. Padding 22 rows to 30 would waste 27% of the bottom stage. Patch 3 instead gives Otter's own token grids at
1.5° (60 × 120, 30 × 60, 15 × 30), so the patch-3 arm keeps Otter's depth. `OtterConfig.check_grid` rejects a grid
that doesn't split into whole windows at every stage: each side must be a multiple of patch × 2^stages × window.

**Longitude.** The tokeniser and the down and up convolutions have kernel equal to stride, so nothing is padded, and
Swin's roll wraps longitude as the globe does. Without the position embedding, the network commutes with
any longitude roll that is a multiple of patch × 2^stages × window cells: 12 cells in the tests, 60 (60°) for the
patch-2 arm, 180 for the patch-3 arm. Otter's position embedding reads longitude, so it breaks that symmetry on
purpose, as Samudra's learned position channels do.

**Latitude.** I turned the pole mask on (`pole_mask: true`), which is Otter's `use_attention_mask`. Its base config
leaves it off. Unmasked, shifted windows would join the Arctic Ocean to the Antarctic margin. As in Otter, a stage
with a single row of windows (the patch-3 arm's 15 × 30 bottom) isn't masked, since every window spans both poles.

**Land.** About 31% of 1° surface cells are land. With patch 2, 28% of tokens are all land, 5% are partly wet and
67% all ocean (patch 3: 26%, 10%, 64%). The library does let the network see the mask: `forward` gets the step
context, whose `label_mask` marks wet cells per output channel. With `land_mask: true`, a token is ocean if any of
its cells is wet, so partly wet patches count as ocean, and queries attend only to ocean keys, unless a window
(within its pole group) has none. At patch 2, one of the 72 unshifted stage-0 windows holds no ocean. The mask makes ocean tokens
blind to land tokens within a stage, which a test checks exactly. It doesn't make the network insensitive to land
input values: the tokeniser and the downsampling convolutions still read land cells, as the control's convolutions
do. The emulator zeroes land in the output, as for every model. The finding is about the remix API, not the
network: blocks inside Samudra's U-Net receive one tensor, so the U-Net + Swin arm attends over land.

### Does it compose with Samudra's U-Net API?

Yes, with limits. `type: samudra_swin` calls `SamudraConfig.build_network` and appends Swin blocks to stages:
`stage.block = nn.Sequential(stage.block, SwinStage(stage.channels, ...))`. The blocks start as the identity
(attention output projections and SwiGLU output weights zeroed), so at initialization the arm computes exactly what
the control does (`torch.equal`). The limits:

- **One tensor in, one out.** A block can't see the land mask or the coordinates, and it can't return an
  auxiliary loss. So the U-Net arm attends over land and can't use the mixture of experts.
- **Windows must divide the stage's grid.** The control's levels run at 180 × 360, 90 × 180, 45 × 90 and 22 × 45,
  and its middle block at 11 × 22. A 15-cell window divides only the first three. The coarsest stages, where
  attention's reach would matter most, can't take Otter's window.
- **Stages report their widths but not their grid sizes**, so the config repeats the pooling's arithmetic to check
  the windows fit.
- **Widths constrain heads.** The widths 280, 380, 480 and 520 share few divisors that are multiples of 4 (2-D RoPE
  needs one). Heads of 20 channels fit all of them, where Otter's heads have 144.
- **Appending renames parameters** (`.0.`), as in the axial-attention port.

### How does the mixture of experts' load-balancing loss reach the objective?

Through a side channel. `predict` returns the output and the memory, and `TrainBatchOutput` holds one loss and its
per-channel breakdown. So the network appends each call's summed expert losses to a list (`SwinUNet.aux_sink`), and
a registered objective, `rollout_with_aux`, sets the list, runs the stock rollout, and adds the steps' mean to the
loss, as Otter averages over lead times. The term isn't logged on its own, and the dynamic loss doesn't see it. With
the stock objective, a mixture of experts that trains with gradients raises rather than silently dropping its loss.

Two more costs. Experts that receive no tokens in a batch get no gradient, and the trainer builds DDP without
`find_unused_parameters`, so the mixture of experts runs on one GPU only. Otter's drop-path, which skips a whole block
for the batch, has the same problem, so the arms set drop-path to 0. And at Otter's expert sizes (ten experts with
two hidden layers each, 16/9 of the width) the mixture of experts multiplies the parameters by more than five.

### What does it cost?

| Network | Parameters | Forward FLOPs per call | Per five simulated days |
| --- | --- | --- | --- |
| Otter's released config, ERA5 1.5° (120 × 240), 6-hour steps | 1.51 B | 8.03 T | 161 T (20 calls) |
| Control, 1° | 83.87 M | 1.44 T | 1.44 T |
| Otter arm, patch 2, 1° | 80.90 M | 1.37 T | 1.37 T |
| Otter arm, patch 3, 1° | 77.40 M | 0.44 T | 0.44 T |
| U-Net + Swin arm, 1° | 98.33 M | 1.72 T | 1.72 T |

(Otter's paper describes a base of width 1536; the released config has 2304, which I counted with this port.)

The ocean arms are sized to the control, about 80 M parameters, so Otter's width shrinks from 2304 to 720 (patch 2)
or 512 (patch 3). Their FLOPs then go mostly to the linear layers, since a window's 225 tokens make attention cheap
next to the 12 D² multiply-adds per token of each layer's projections and SwiGLU.

A training budget, back of the envelope: about 2,830 training states per epoch, 8 rollout steps each, and a forward
and backward pass with every block recomputed at about 4 forward passes, for 70 epochs. That is about 9 × 10¹⁸ FLOPs
for the control and the patch-2 arm, 3 × 10¹⁸ for the patch-3 arm, and 11 × 10¹⁸ for the U-Net + Swin arm. At 40% of
an A100's TF32 peak (about 62 TFLOP/s), that is roughly 1.7 A100-days for the control, 1.6 for the patch-2 arm, 0.5
for the patch-3 arm and 2.0 for the U-Net + Swin arm, in line with Otter's budget.
The network isn't the bottleneck, though: an earlier preflight of the control measured the Python loader at about 26
s per batch at 1°, and the Rust loader can't read the derived `hfds_anomalies` this recipe uses.

## Library gaps this experiment shows

- **Step inputs belong to the emulator class.** A network that reads the date needs an `Emulator` subclass for
  one line (`inputs = ("time",)`), and its config must override `build` as well as `build_network`.
- **No path for auxiliary losses.** `predict` returns output and memory, and `TrainBatchOutput` one loss, so a
  loss made inside the network reaches the objective through a mutable list, and isn't logged apart.
- **U-Net blocks see only features.** One tensor in and one out: no land mask, no coordinates, no auxiliary loss.
- **U-Net stages don't report their grid sizes**, so code that inserts a size-constrained block repeats the
  pooling arithmetic.
- **The step context carries 1-D coordinates only.** `BatchGrid.input_resolution_cpu` holds latitude and longitude
  axes, so a curvilinear grid's 2-D coordinates can't reach a network, and Otter's position embedding is right only
  on rectilinear grids. It holds no cell areas either, so Otter's latitude-weighted loss would have to assume a
  rectilinear grid too.
- **`BaseModelConfig` carries U-Net settings.** Every model inherits `last_kernel_size`, `pad` and
  `add_3d_coordinates`; `type: otter` rejects non-default values rather than ignoring them.
- **A command-line model merges into the YAML's.** `--model=@arm.yaml` updates the YAML's model field by field, so
  an arm of another type inherits the control's U-Net fields and fails validation. The train and eval YAMLs here
  therefore have no model.
- **DDP can't skip parameters.** The trainer builds DDP without `find_unused_parameters`, so drop-path that skips
  blocks and experts that get no tokens fail on more than one GPU.
- **Mixed precision is a model field.** `use_bfloat16` belongs to `type: samudra`, so a new network runs in fp32
  unless it reimplements autocast. Otter trains in fp16; these arms run in fp32, as the control does.
- **Warmup counts epochs.** `cosine_with_warmup` warms up over whole epochs, where Otter warms up over 500
  optimizer steps.
- Also seen in earlier ports: a stage can replace its block but not append to it (parameters gain `.0.`); plugins
  load only by module name (`PYTHONPATH`); `!include` can't name bundled presets; the mock OM4 data isn't public;
  the Rust loader can't read derived anomalies.

## What went well

- A network of a different family drops in. The emulator, target, data, loss, trainer, EMA, rollout validation and
  forecasts needed no changes, and `forward` receives the step context, so the network can use the land mask.
- The date reaches the network through `inputs` with no data code: training, validation and forecasts supply it.
- `register_objective` made the load-balancing loss pluggable without touching the trainer.
- The `Increments` target is Otter's residual prediction, so a zero head forecasts persistence exactly.
- The U-Net's stage API took Swin blocks in a few lines, identical to the control at initialization.
- Both model types train and forecast through the real config path (`plugins:`, `type:`, `samudra train`), and the
  plugin's parameter and FLOP counts reuse the configs' own `build_network`.
