<!--
SPDX-FileCopyrightText: 2026 Samudra Authors

SPDX-License-Identifier: CC-BY-4.0
-->

# Modules

## U-Net Backbone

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
