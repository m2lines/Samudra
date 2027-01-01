<!--
SPDX-FileCopyrightText: 2026 Samudra Authors

SPDX-License-Identifier: CC-BY-4.0
-->

# The step context

Every call to a network or a loss gets three things: the tensors of this step (the ocean state, the forcing, the
label), and a *step context*, `ctx`, which holds what every step of a batch shares. This page covers what the context
holds, how to build one yourself, and how to extend it with your own fields.

## What it holds

A batch carries its context as `batch.ctx`, a `sam.StepContext`. The data builds it, and networks, emulators and losses
read it:

| Part | What it is |
| --- | --- |
| `ctx.geometry` | The cells of the grid the emulator predicts on: each depth level's wet mask (`wet`), and each cell's center (`lat`, `lon`) and area (`area`). It also has reductions over those cells (`mean`, `integral`, `volume`). |
| `ctx.variables` | What each channel of a tensor is. `ctx.variables.prediction`, `history` and `forcing` describe a prediction's, a history's and a forcing tensor's channels. |
| `ctx.label_mask` | Each prediction channel's wet mask, derived from the two above. `Emulator.step` zeroes land with it, and losses mask with it. |
| `ctx.grid` | Experimental: the input and output grids' 1-D axes. |

Every tensor in the context has a leading axis of 1, when every window of the batch covers the same whole grid (as for
OM4), or of the batch's windows, when each window has its own grid. Either way it broadcasts against the batch, so code
that reads it doesn't need to know which.

Channels are found by name, not by parsing `thetao_3`:

```python
v = ctx.variables.prediction
surface_t = v.index("thetao", depth_level=0)              # a model with one output step
surface_t = v.index("thetao", depth_level=0, step=-1)     # the newest of several output steps
levels = v.levels_of("thetao")                           # each thetao channel's depth level
```

Reductions weight by cell area and count only the cells that are wet at each channel's depth:

```python
mean_sst = ctx.geometry.mean(prediction[:, [surface_t]], levels=[0])   # (batch, 1)
```

### Grids whose areas are unknown

The wet masks are always known, and they are all a training step needs. Cell coordinates and areas are not always
known:

- On a rectilinear grid (`is_rectilinear(grid_type)`), Samudra computes exact spherical cell areas from the 1-D axes,
  except when an axis has a single cell.
- On a curved grid (tripolar, lat-lon-cap), areas must come from the data store's `areacello`, which the data doesn't
  read yet.

Where they're unknown, `lat`, `lon` and `area` are `None`, and only the reductions, which need areas, raise.

## Building one yourself

`sam.Geometry.from_grid` builds a geometry, and `sam.Variables.of` describes the channels. A test, a notebook, or a
project with its own data can build a context directly. Here each window of a batch is one face of a lat-lon-cap grid,
with its own coordinates and areas from the store:

```python
import samudra as sam

geometry = sam.Geometry.from_grid(
    lat=face_lat,          # (13, y, x): a grid per window
    lon=face_lon,
    area=face_area,        # from the store
    wet=face_wet,          # (13, levels, y, x)
    thickness=level_thickness_m,
    grid_type="llc",
)
variables = sam.Variables.of(
    prognostic=["thetao_0", "thetao_1", "zos"],
    forcing=["tauuo", "tauvo", "hfds"],
    input_steps=1,
    output_steps=1,
)
ctx = sam.StepContext(geometry=geometry, variables=variables, grid=sam.BatchGrid((y_axis, x_axis), (y_axis, x_axis)))
```

A reduction on this context gives one value per face. A global mean sums the faces' integrals and divides by their
total wet area.

## Extending it

The context is the place for anything a network or loss needs that the library doesn't know about: a tidal phase, a
learned per-region scale, a neighbour list for a mesh, a random generator. Subclass `StepContext` with keyword fields,
and derive an extended copy from the batch's context with `from_context`:

```python
import dataclasses

import torch

import samudra as sam


@dataclasses.dataclass(frozen=True, kw_only=True)
class TidalContext(sam.StepContext):
    tidal_phase: torch.Tensor      # (windows,), or (1,) if shared


class TidalRollout(sam.objective.Rollout):
    def loss(self, emulator, batch):
        ctx = TidalContext.from_context(batch.ctx, tidal_phase=phase_of(batch))
        ...  # roll out as in the recipe, passing ctx to start, step and the loss
```

`from_context` keeps the base context's parts and shares their tensors; it doesn't copy them. An extended context's
`to(device)` moves its own tensors too, whether they are fields of their own or sit in tuples, lists and dicts, and
`tensors()` lists them, so the asynchronous loader keeps their memory alive. Fields that aren't tensors, such as a
generator, are kept as they are.

The network receives the extended context as its `ctx` argument and reads `ctx.tidal_phase`. It is an ordinary
dataclass, so type checkers follow it.

### Limits

- The contexts the library builds are the base class. That includes the contexts of `OceanData`'s batches, validation
  and `samudra eval`. An extension that an objective adds reaches only the rollouts that objective runs. A network that
  requires an extension field fails in validation unless a callback or objective supplies it there too.
- `batch.repeat_interleave(M)` (ensembles) shares the context between members, so the context must be one that every
  window shares. Repeat an extension's per-window tensors yourself, after repeating the batch.

See `docs/design/extending-samudra.md` (section 2.1) for why the context is shaped this way, and the
[rollout recipe](rollout-recipe.md) for the loop that passes it along.
