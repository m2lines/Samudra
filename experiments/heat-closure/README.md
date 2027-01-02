<!--
SPDX-FileCopyrightText: 2026 Samudra Authors

SPDX-License-Identifier: Apache-2.0
-->

# Heat budget closure as a plugin

An experiment record, not intended to merge. It ports the heat budget closure (feature PR #1084) and the closure
fine-tune recipe (experiment PR #1085) to Samudra's plugin API on today's `main`, as one standalone script. It asks
two questions: how does a researcher add a physics constraint to an emulator without changing the library, and should
#1084 and the heat redistribution operator (#1087) be library features or plugins?

## The physics

The ocean exchanges heat only through its surface. Over one step of length $\Delta t$, the change in global ocean heat
content (OHC) should equal the area-integrated net surface heat flux `hfds` (positive into the ocean) times
$\Delta t$, plus geothermal heating through the sea floor.

Our 1° rollouts take up heat about 1.5× as fast as OM4, through a nearly constant excess on every step. A cell-wise
loss barely sees an error the whole ocean shares, so the closure removes it by construction. For a predicted
temperature $\hat\theta$, starting from the newest input $\theta_0$, the step's heat change and its budget are

$$\Delta H = \rho_0 c_p \sum_{\text{wet}} V \,(\hat\theta - \theta_0), \qquad
B = \Delta t \sum_{\text{surface}} \texttt{hfds}\, A \;+\; \Delta t\, G,$$

with $V$ each cell's ocean volume, $A$ each surface cell's ocean area (`areacello × ocean_fraction` at the top
level), `hfds` taken at the newest input step, and $G$ a constant rate (`offset_zj_per_year`). The closure adds the
shortfall back as a temperature change, uniform within each level $k$:

$$\theta_k = \hat\theta_k + \frac{s_k\,(B - \Delta H)}{\rho_0 c_p V_k}, \qquad \sum_k s_k = 1,$$

where $V_k$ is level $k$'s total volume and $s_k$ its share of the correction. The corrected field's heat change,
$\rho_0 c_p \sum V (\theta - \theta_0)$, is then exactly $B$, whatever the network predicted. Land, salinity, velocities and
sea surface height are left alone, and gradients flow through the correction, so the network trains with the budget
closed. The idea is MC-LSTM's (Hoedt et al. 2021): the network decides where heat goes, never how much there is.

**Which heat capacity.** $\rho_0 c_p = 1035 \times 3992$ J m⁻³ K⁻¹, MOM6's Boussinesq reference density and heat
capacity (`samudra.constants.RHO_0` and `CP_SW`). OM4 computed `hfds` with these, so heat content counted with them is
the quantity `hfds` changes. With `samudra.metrics`' 3850 J kg⁻¹ K⁻¹ instead, the closure would ask for a temperature
change 3.7% larger than OM4's flux implies (the "two heat capacities" gotcha in `CLAUDE.md`).

**The offset.** The step-0 checks of #1085 found that the stored 1° data close their own budget with true cell volumes
(from OM4's native bathymetry) and the flux integrated over ocean area. What's left is geothermal heating (1.079 ZJ/yr,
from OM4's `hfgeou`) plus +0.009 ZJ/yr, so $G$ = 1.088 ZJ/yr. That number belongs to the true volumes. The store's own
volumes count every wet bottom cell at full thickness (#973) and leave −0.46 ZJ/yr, which would make $G$ about
0.62 ZJ/yr.

**Step length.** $\Delta t$ is each step's real length: five days, or six across each leap-year boundary. #1084 used
five days throughout.

## The plugin

`heat_closure.py` registers a model type, `heat_closed`. Its config subclasses `SamudraConfig`, so it keeps every
Samudra field and adds the closure's. `build(data)` builds Samudra's emulator and wraps it in `HeatClosedEmulator`,
which overrides `Emulator.predict`: it decodes the network's output to states, closes the budget, and encodes back
to the target's coordinates. Training rollouts, validation, rollout validation, `forecast` and `samudra eval` all
step through `Emulator.step`, so that one override covers every path.

Where the closure gets each thing it needs on `main`:

| Needs | From |
| --- | --- |
| Temperature channels, `hfds` channel | `data.layout.prognostic_var_names`, `boundary_var_names` |
| Normalization statistics | `data.primary_source.statistics([...])` |
| Wet mask | `data.primary_source.masks.prognostic` |
| Cell areas, `ocean_fraction`, `dz` | the store, through the xarray reader's dataset (a gap, below), or a geometry file |
| Step length | `Emulator.inputs = ("time",)` plus a table built from every split's time axis (a gap, below) |
| Strides, output steps, sources | `data.strides`, `data.output_steps`, `data.train_sources`, checked in `build` |

The areas and volumes come with the data rather than from `cos(lat)`, so the closure works on any grid. The
`geometry` command, which bins OM4's native cells into a 1° store, assumes a rectilinear store and says so.

A checkpoint records the closure's spread, offset, flux statistics and a hash of its geometry, and loads only into
the same closure. A checkpoint without a closure loads only with `from_unclosed_checkpoint: true`, which a fine-tune
from an ordinary base sets.

## The arms

All three fine-tune the 1° Δ-norm 2→1 model trained 70 epochs with error-persistence labels (run
`2026-12-09-rollout-ep-onedeg-2to1`), with #1085's "EP → snap back" schedule: rollouts lengthening from 12 to 64
five-day calls over 36 epochs, learning rate 1e-5, EMA decay 0.99, `legacy_mse`, a global batch of 32 (1 per GPU ×
8 GPUs × accumulation 4).

| Arm | Model | Spread |
| --- | --- | --- |
| Control | `configs/model_control.yaml` | none (this is "EP → snap back") |
| Closure, uniform | `configs/model_closure_uniform.yaml` | the same temperature change in every wet cell |
| Closure, learned | `configs/model_closure_learned.yaml` | learned level shares, starting from uniform |

#1085 launched the two closure arms on #1084's library code. Their scores weren't in that record when this was
written, so it doesn't say yet which spread works.

## Commands

From the repository root, on a GPU node (don't run these on a laptop):

```bash
export PYTHONPATH=$PWD/experiments/heat-closure   # so `plugins: [heat_closure]` imports
DATA=/path/to/v2026-09/om4_onedeg                  # OM4.zarr, its statistics and OM4_increment_rms.zarr
BASE=/path/to/2026-12-09-rollout-ep-onedeg-2to1/checkpoint.pt
C=experiments/heat-closure/configs

# True cell volumes, once (reads OM4's native 1/4° static fields from OSN).
python experiments/heat-closure/heat_closure.py geometry $DATA/OM4.zarr $DATA/om4_onedeg_closure_geometry.npz \
  --native-static https://nyu1.osn.mghpcc.org/m2lines-pubs/Samudra/raw/ocean_static_no_mask_table.zarr

# Control.
samudra train $C/train.yaml --experiment.data_root $DATA --resume_ckpt_path $BASE \
  --experiment.name heat_closure_control

# A closure arm (uniform; use model_closure_learned.yaml for the other).
samudra train $C/train.yaml --experiment.data_root $DATA --resume_ckpt_path $BASE \
  --model @$C/model_closure_uniform.yaml --model.volumes $DATA/om4_onedeg_closure_geometry.npz \
  --model.from_unclosed_checkpoint true --experiment.name heat_closure_uniform

# Eight-year rollout and scores, from the fine-tune's checkpoint.
samudra eval $C/eval.yaml --experiment.data_root $DATA --ckpt_path $CKPT \
  --model @$C/model_closure_uniform.yaml --model.volumes $DATA/om4_onedeg_closure_geometry.npz \
  --experiment.name heat_closure_uniform_eval
```

The configs use the Python loader (`loading.type: cpu`), the one that can read the store's cell measures for
`volumes: store`. #1085's runs used the Rust loader on a copy of the store with `hfds_anomalies` written in, because
the CPU loader then took about 26 s per 1° batch. The closure arms read their volumes from the geometry file, so they
can switch to the Rust loader the same way.

Tests, on a laptop:

```bash
OMP_NUM_THREADS=2 uv run pytest experiments/heat-closure/test_heat_closure.py -m "not cuda and not manual"
```

They check that a closed step changes heat by exactly the budget (a metamorphic check on random predictions, for each
spread, including a six-day step, against an independent NumPy oracle); that a step which already closes is left
unchanged; that land and the other variables are untouched, even with NaN on land; that checkpoints load only into
the same closure; and that the plugin, loaded through `plugins:`, trains an epoch on a small OM4-like store, after
which one float32 forecast step's heat change, computed from the store itself, matches the budget to 1.3e-8.

## Library gaps this experiment shows

Each is marked `# Library gap:` in `heat_closure.py`. Rechecked against the 0.6 API: all are still open, and one is new.

- **No hook after the target that sees the forcing.** `Target.decode` gets the history and the output, not the
  forcing, so a constraint on states overrides `Emulator.predict`, decodes, closes and re-encodes (a float32 round
  trip; measured error 1e-8 of the budget).
- **The data carry no cell measures from the store.** The step context's `ctx.geometry` now has cell areas and level
  thicknesses, but it computes the areas from the grid's axes and takes the thicknesses from the fixed table below, not
  the store's `areacello`, `ocean_fraction` and `dz`. The closure needs the store's, which `to_xarray_dataset` drops
  (every field with a depth axis), so the plugin reads the xarray reader's dataset, which the Rust loader doesn't have.
- **`DataLayout.dz` is a fixed table.** It's a constant per layout, not the store's `dz`, and neither knows about
  partial bottom cells (#973).
- **A model's `build` gets no paths.** A geometry file can't resolve against `experiment.data_root`, so it's given
  as an absolute path.
- **Loading can't tell a fine-tune from a resume or an eval.** The trainer loads strictly either way, so adding a
  module to a base model needs the plugin's own `from_unclosed_checkpoint` flag, set on the command line.
- **A step gets the time it predicts but not its length.** The plugin rebuilds step lengths from every split's time
  axis to budget six-day steps correctly.
- **Typing: `Emulator.for_data` can't pass a subclass's own settings** (here the closure), so `build_emulator`
  repeats what it reads from the data. #1185 fixes this.
- **A command-line object merges into the config's.** `--model @file` can add a type's fields but not remove them,
  so `train.yaml` defaults to the control and the closure arms merge over it.

## What went well

- **No library changes.** #1084 changed five library files (663 lines in `src/`) to wire the closure into
  `BaseModel`, `Trainer`, `Eval`, `TrainConfig` and checkpoint loading. Here it's one registered model type, whose
  `build_emulator` returns the closed emulator around the control's network, and one `predict` override, with the same
  checks. It finds the temperature channels with `VariableView` rather than parsing channel names.
- **One seam covers every path.** Training, validation, rollout validation, forecasts and eval all call
  `Emulator.step`, so nothing else needed touching.
- **`OceanData` has what validation needs.** Strides, output steps, sources, statistics and masks are all there
  in `build`, so the checks #1084 spread across the training config and trainer live in the plugin.
- **`Emulator.inputs` works.** Declaring `("time",)` got each step's time delivered in training, validation and
  rollouts without touching the trainer.
- **Fine-tuning is simpler on `main`.** A fine-tune starts a fresh EMA, so #1084's patch for the EMA missing the
  closure's parameters isn't needed.
- **`plugins:` and `!include` compose.** The model files share the network through a nested include, and a config
  names the plugin module it needs.

## Recommendations

**Heat budget closure (#1084): keep it as a plugin; merge the seams instead.** On `main` the closure needs no library
change, and its fine-tunes haven't been scored, so the library would take on a research layer before knowing it
helps. What should merge are the seams that made this port awkward, which any physics constraint will want: cell
measures on the data source (from every reader), a post-decode hook that sees the forcing (or forcing passed to
`Target.decode`), a way for a module to start fresh state on a fine-tune, and paths for `build`. The true-volume
geometry builder fixes a data problem (#973), so it belongs in `data/`'s pipeline as a published static field, not in
`samudra`. If the closure fine-tunes fix heat uptake without costing skill, promote it then, as a registered wrapper
like this one rather than as changes to every model.

**Heat redistribution operator (#1087): keep it as a plugin.** It's a self-contained tensor operator whose only
library dependency is the ρ₀c_p constant, and nothing in the library uses it yet. Its neighbour map is rectilinear
only, and its no-network fit showed that balanced plans need about 128 Sinkhorn iterations, too slow for training
rollouts. No trained head exists yet. It would plug into the same `predict` seam as the closure, with the network's
output channels widened to carry the proposals. Merge it once a trained head beats the closure and the neighbour map
handles tripolar and LLC grids.

This port doesn't include the redistribution operator: #1085's fine-tunes used the closure alone, and the operator
isn't wired into a model on its own branch either.
