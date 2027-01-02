<!--
SPDX-FileCopyrightText: 2026 Samudra Authors

SPDX-License-Identifier: CC-BY-4.0
-->

# Modules

## U-Net Backbone

A `UNetBackbone` is built from config, and changed in code through its stages:

| Stage | Holds | Reports |
| --- | --- | --- |
| `unet.levels[i]`, finest first | `block`, `downsample` | `channels`, `dilation` |
| `unet.middle` | `block` | `channels`, `dilation` |
| `unet.up_levels[j]`, coarsest first | `upsample`, `merge`, `block` | `skip_channels`, `channels`, `dilation` |

The widths and dilations are the network's as built, for sizing modules to insert;
they don't follow later changes. Assigning a stage's module replaces it in the
U-Net. For example, with `AxialAttention(channels)` an attention module of your
own (any module that keeps its input's shape), attention after the two coarsest
levels' blocks and in the middle is:

```python
import samudra as sam
from torch import nn

network = sam.models.samudra2(data)  # data: a sam.OceanData
unet = network.unet
for level in unet.levels[-2:]:
    level.block = nn.Sequential(level.block, AxialAttention(level.channels))
unet.middle.block = nn.Sequential(unet.middle.block, AxialAttention(unet.middle.channels))
```

Each level's output, whatever its block is, is both its skip and the
downsampler's input, so the attention's output reaches the decoder too. Replace an
upward level's `merge` (a `SkipMerge`, which adds the skip) to drop or gate its
skip.

`unet.encode(x)` returns `UNetFeatures`: the skips, finest first, and the
`bottleneck`, the middle block's input. `unet.decode(features)` runs the upward
levels from the middle block's output, so

```python
features = unet.encode(x)
features = dataclasses.replace(features, bottleneck=unet.middle.block(features.bottleneck))
y = unet.decode(features)  # == unet(x)
```

`UNetFeatures` is a pytree, so a rollout can carry it, or a latent state built
from it, as memory. `Samudra` splits the same way: `embed` (inputs, positional and
coordinate channels), its `unet`, and `head` (the output convolution, which
always runs in float32). The emulator sets the precision: code that calls these
stages itself runs them under `emulator.autocast()`.

The stages are views of `unet.layers`, which keeps checkpoints' parameter names.
Wrapping a block in `nn.Sequential` moves its parameters under `.0.`, so load a
trained checkpoint before changing the network, not after.

::: samudra.models.modules.unet_backbone

## Encoder

::: samudra.models.modules.encoder

## Decoder

::: samudra.models.modules.decoder

## Blocks

Blocks are built to be reused and changed in code. The building blocks are in
`samudra.models` (`sam.models.ConvNeXtBlock`, `sam.models.UNetBackbone`,
`sam.models.GlobePadding`, ...). Three things make them straightforward to
change:

- **Residual update.** A `ConvNeXtBlock` returns `skip(x) + branch(x)`. To add a
  block's update to some other tensor, use `block.branch(x)`; `block(x)` already
  includes `x`. `block.start_as_identity()` zeroes the update of a block whose
  input and output widths match, so a block inserted into a trained model starts
  as that model. (`ConvBlock`, the older `block_type: conv_block`, has neither.)
- **Padding.** Every block pads through a `Padding` (below). Pass your own for a
  grid with another topology; a string means `GlobePadding`'s longitude mode.
- **Normalization.** `norm` names a normalization or is a function that builds one
  for a number of channels, such as `lambda c: nn.GroupNorm(8, c)`.

<details>
<summary>Examples of common changes</summary>

**Another normalization.** BatchNorm's statistics depend on the batch. GroupNorm's
don't, so a model behaves the same at any batch size, including one:

```python
import torch
import torch.nn.functional as F
from torch import nn

import samudra as sam

block = sam.models.ConvNeXtBlock(
    in_channels=64, out_channels=64, dilation=2,
    norm=lambda channels: nn.GroupNorm(8, channels),
)
```

**A regional grid.** A global grid wraps around in longitude. A regional one has
open boundaries on every side, so it extends the edge values instead:

```python
class OpenBoundaries(sam.models.Padding):
    def forward(self, x, n):
        return F.pad(x, (n, n, n, n), mode="replicate") if n else x

block = sam.models.ConvNeXtBlock(in_channels=64, out_channels=64, pad=OpenBoundaries())
```

To pick it from a config, register a padding config that builds it; `model.pad` then reaches every block.
`build` receives the `sam.NetworkSpec` the network is built for (see
[Extending Samudra](../config.md#extending-samudra)), whose `grid_type` says which grid the data is on:

```python
from samudra.config import PaddingConfig

@sam.register_padding("open")
class OpenBoundariesConfig(PaddingConfig):
    def build(self, spec):
        return OpenBoundaries()
```

```yaml
model:
  pad: {type: open}
```

**A gated update.** `branch` is the block's update without its input, so a model
can decide how much of it to apply, cell by cell:

```python
class GatedBlock(nn.Module):
    def __init__(self, block: sam.models.ConvNeXtBlock):
        super().__init__()
        self.block = block
        self.gate = nn.Conv2d(block.in_channels, block.out_channels, 1)

    def forward(self, x):
        gate = torch.sigmoid(self.gate(x))
        return self.block.skip_module(x) + gate * self.block.branch(x)
```

**A new block in a trained model.** Adding a block changes a trained model's
output. A block started as the identity leaves it unchanged, so fine-tuning starts
from the trained model's skill and the block learns only what improves on it:

```python
extra = sam.models.ConvNeXtBlock(in_channels=64, out_channels=64).start_as_identity()
x = torch.randn(2, 64, 16, 32)
assert torch.equal(extra(x), x)
```

</details>

A built `UNetBackbone` keeps the function that built its blocks as
`create_block`, so new blocks can match the existing ones:

```python
import samudra as sam

unet = network.unet
extra = unet.create_block(
    in_channels=480, out_channels=480, dilation=4, n_layers=1,
    pad=unet.padding, checkpoint_simple=False,
)
assert isinstance(extra, sam.models.ConvNeXtBlock)
extra.start_as_identity()
```

::: samudra.models.modules.blocks

## Padding

::: samudra.models.modules.padding

## Activations

::: samudra.models.modules.activations
