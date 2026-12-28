<!--
SPDX-FileCopyrightText: 2026 Samudra Authors

SPDX-License-Identifier: CC-BY-4.0
-->

# Pure JEPA OM4 (1 degree)

A **pure** JEPA ocean emulator (`samudra.jepa`): the free rollout lives only in a
learned latent, the only dynamics loss is in latent space, and fields come from a
readout decoder that never shapes the representation.

```text
true frame x_t ──encoder──▶ z_t ─┐                       EMA teacher(x_{t+1}) = target
true frame x_{t-1} ─encoder─▶ z_{t-1} ─┤                                │
forcing f_{t-1}, f_t, f_{t+1} ─────────┼─▶ predictor (U-Net) ─▶ z_{t+1} ┘ latent loss
geography, calendar ───────────────────┘                     │
                                                              └─▶ readout decoder ─▶ fields
                     (decoder trained on DETACHED teacher latents of true frames only)
```

* **Encoder**: 1x1 conv + blocks, per-pixel channel layer norm (`model.latent_norm`), 48 channels at 1 degree.
* **Predictor**: 3-level U-Net at 1/2/4 degrees with a dilated 4-degree core; residual latent update.
* **Losses** (`loss.*`): latent MSE vs the EMA teacher in units of the teacher's own one-step change;
  VICReg on the online encoder's latents of true frames (std >= 0.3, covariance); readout field MSE.
  Optional physics terms through a *frozen* copy of the decoder: per-level heat/salt content
  (`layer_heat`, `layer_salt`) and the forcing-perturbation heat response (`heat_response`).
* **Training** (`rollout_steps`, `replay`): full BPTT over free-rollout windows, optional replay buffer
  of the model's own free-run latent states.
* No grid state and no conservation; there is nothing to conserve between steps.

## Presets

| file | experiment | what it changes from the defaults (= PJ1) |
| --- | --- | --- |
| `pj1.yaml` | PJ1 | nothing: 36-step BPTT |
| `pj3.yaml` | PJ3 | `rollout_steps: 72` |
| `pj4.yaml` | PJ4 | replay, cap 1 yr |
| `pj8l.yaml` | PJ8L | 72-step BPTT + replay cap 2 yr (best 1990s scorecard) |
| `pj9r.yaml` | PJ9R | `loss.heat_response` (weight 0.1) |
| `scorecard.yaml` | — | held-out 1990s scorecard + 2014–22 +1 W/m² heat response |
| `data.yaml` | — | data location, cache directory and the date split shared by all presets |

Results and the full history of what has been tried are in [EXPERIMENTS.md](EXPERIMENTS.md).

## Running

The data is a 1-degree OM4 store with the layout described in `docs/data.md`. `data.data_location` takes a
path or a structured location, like `data_location` in the other configs. The store is read once to build a
cache of anomalies; training and evaluation then read only the cache (and, for the SST truth of the
scorecard, `thetao_0` of the store). The experiments in EXPERIMENTS.md used the 2025-11 1-degree store
(conservative regridding, no filter) on NYU Torch; the v2026-09 release stores have not been run through
`prepare` yet.

```bash
# 1. Build the anomaly cache (~36 GB at 1 degree, CPU, training-only statistics)
samudra jepa prepare pure_jepa_om4/pj1.yaml \
    --data.data_location /path/to/OM4.zarr --data.cache_dir /path/to/cache

# 2. Train (one node; batch_size 4 is split over the GPUs)
torchrun --nproc_per_node 2 -m samudra.jepa train pure_jepa_om4/pj8l.yaml \
    --data.data_location /path/to/OM4.zarr --data.cache_dir /path/to/cache --output_dir runs
#    continue an interrupted run: repeat the command with --resume true

# 3. Score on the held-out 1990s
samudra jepa evaluate pure_jepa_om4/scorecard.yaml \
    --data.data_location /path/to/OM4.zarr --data.cache_dir /path/to/cache \
    --checkpoints '{"PJ8L": "runs/PJ8L/best.pt"}' --output runs/scorecard.json
```

A run writes `config.yaml`, `history.csv`, `last.pt`, `best.pt` (lowest free-run error over the selection
year) and `training_complete.json` to `output_dir/name`. `samudra jepa evaluate` also loads the checkpoints
of the campaign scripts this package was ported from (see EXPERIMENTS.md), as long as they are
deterministic pure JEPAs.

Costs: PJ1 ~14 min/epoch on 2 L40S (~26 GB per GPU); 72-step presets roughly double the time.
Peak memory with the whole batch of 4 on one GPU: 45 GB (36-step), 85 GB (72-step + replay), so on a
single 48 GB L40S the 36-step presets need `--batch_size 2`.
A full scorecard (with the heat-response runs) takes about a minute per checkpoint on one GPU.

## Scope and conventions

This is experiment code, kept apart from the core emulator:

* It assumes the rectilinear 1-degree Gaussian grid (cell areas come from the 1-D latitude axis) and the
  OM4 `thermo_dynamic_all` / `tau_hfds` channels.
* It fits its own training-only statistics instead of using `OM4_means.zarr` / `OM4_stds.zarr`, because the
  1990s are held out.
* The scorecard is self-contained (`samudra.jepa.evaluate`); it does not go through `samudra.metrics` or the
  aggregators, and its heat content uses a reference density of 1025 kg m⁻³ (see `samudra.jepa.data.RHO`), so
  its heat numbers are not directly comparable with `samudra.metrics`.
