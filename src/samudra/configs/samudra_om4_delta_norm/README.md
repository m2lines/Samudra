<!--
SPDX-FileCopyrightText: 2026 Samudra Authors

SPDX-License-Identifier: CC-BY-4.0
-->

# Samudra OM4 Δ-norm 2→1

The Samudra UNet with a scaled residual head, two input steps and one output step: the Δ-norm recipe of
[#984](https://github.com/m2lines/Samudra/pull/984), whose results are in
[#1007](https://github.com/m2lines/Samudra/pull/1007).

The network predicts each channel's next five-day change in units of q, that channel's typical one-step change. The
model adds q times its output to the newest input (`model.residual: {scale: increment_rms}`), and the loss compares
the network's output with the true increment in the same units, so every channel's increment counts equally. q comes from `OM4_increment_rms.zarr` beside the
data, which `ocean_preprocessing.make_norm_datasets` writes. To add it beside an existing dataset without rewriting
its means and stds:

```bash
python -m ocean_preprocessing.make_norm_datasets <data_root>/OM4.zarr --statistics increment_rms \
  --start 1975-01-03 --end 2013-09-30
```

The interval must be the one the means and stds were computed over. The command reads it from the means store when
that store records it; otherwise pass it, as above for the training period of `data.yaml`.

```bash
samudra train samudra_om4_delta_norm/train.yaml --experiment.data_root <data_root>
samudra eval samudra_om4_delta_norm/eval.yaml --experiment.data_root <data_root> --ckpt_path <checkpoint>
```

Besides the loss and residual head, it differs from `samudra_om4` as #984 did: one output step per call, an 8-step
training rollout, batch norm, and float32 instead of bfloat16.

It differs from #984 in one way: #984 averaged each channel's loss over the whole grid, land included (the reduction
`loss: legacy_mse` keeps), while this preset averages over wet cells, like the default `mse`. Channels with more land,
the deep levels, weigh more than they did in #984.
