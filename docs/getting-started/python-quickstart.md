<!--
SPDX-FileCopyrightText: 2026 Samudra Authors

SPDX-License-Identifier: CC-BY-4.0
-->

# Python Quickstart

Samudra can be used as a Python library as well as through YAML and the
`samudra` command. The library is made of a few objects, each with one job:

- **data** (`sam.data.om4(...)`): the variables, time splits and normalization
  of a dataset, and loaders for training samples;
- a **network**: any `torch.nn.Module` that maps the current ocean state and
  forcing to the next state;
- an **emulator** (`sam.Emulator`): the network, plus land masking, an optional
  residual, feeding predictions back in, and forecasts in physical units;
- an **objective** (`sam.objective.Rollout`): how a batch becomes a loss;
- a **trainer** (`sam.Trainer`) that runs the loop, with **callbacks** for
  validation, progress, checkpoints and logging.

The example below trains Samudra 2 for one epoch on public 2° OM4 data, which
it streams from the m2lines bucket on the Open Storage Network (OSN), and then
makes a six-step (30-day) forecast. On a CPU it is slow but finishes. A GPU is
much faster.

```python
import samudra as sam
import torch

# Five upper-ocean levels of temperature, salinity, velocity and sea-surface
# height, forced by wind stress and surface heat flux. The dates are inclusive.
data = sam.data.om4(
    "om4_twodeg",
    prognostic="thermo_dynamic_5",
    forcing="tau_hfds",
    train=("1975-01-03", "1975-03-24"),
    val=("1975-03-29", "1975-04-28"),
)

# Samudra 2's U-Net, sized for these variables and this grid. Any network that
# takes data.in_channels and returns data.out_channels works here.
network = sam.models.samudra2(data)
emulator = sam.Emulator.for_data(network, data)

trainer = sam.Trainer(
    emulator,
    sam.objective.Rollout(sam.losses.mse),
    data,
    # One-step rollouts in batches of 8 for the whole run.
    curriculum=sam.Curriculum.constant(length=1, batch_size=8),
    callbacks=[
        sam.callbacks.Validation(data, sam.losses.mse),
        sam.callbacks.ProgressBar(),
    ],
    device="cuda" if torch.cuda.is_available() else "cpu",
)
trainer.fit(epochs=1)

# A 30-day forecast from the start of the validation split, in physical units.
forecast = emulator.forecast(data, steps=6)
print(forecast)
```

The data loader starts worker processes, so in a script, put this code under
`if __name__ == "__main__":`. Notebooks don't need it.

`forecast` is an `xarray.Dataset` laid out like the source data: `thetao`,
`so`, `uo` and `vo` over `time, lev, y, x`, `zos` over `time, y, x`, with land as
NaN and 2-D `lat` and `lon` coordinates. To plot the last day's surface
temperature:

```python
forecast.thetao.isel(time=-1, lev=0).plot()
```

## Where to go next

- **A different network.** Write a `torch.nn.Module` whose
  `forward(prognostic, forcing, grid)` takes inputs with `data.in_channels`
  channels in total (the state's history, then the forcing) and returns
  `data.out_channels`, and pass it to `sam.Emulator.for_data`.
- **Longer rollouts.** `sam.Curriculum.from_stages(...)` changes the rollout
  length, batch size and gradient accumulation by epoch.
- **Samudra 2's loss.** `sam.losses.DynamicLoss` weights each channel so it
  contributes about equally.
- **Your own callbacks.** Subclass `sam.Callback` and override any of
  `on_init` (to check the trainer when it is built), `on_fit_start`,
  `on_epoch_start`, `on_batch_end`, `on_epoch_end` and `on_fit_end`.
- **Your own batches.** Data that yields a batch type of its own (a step over
  two grids, say) trains with an objective that reads it; see
  [Batches of one's own](../concepts/architecture.md#batches-of-ones-own).
- **YAML runs.** The [Quick Start](quick-start.md) trains from a YAML config.
  `sam.Trainer.from_yaml("samudra_om4/train.yaml").fit()` builds a trainer from
  a config or a packaged preset and trains it for the config's epochs.
- **The rest of the xarray world.** A forecast is an `xarray.Dataset`, so tools
  that read one work on it: save it with `forecast.to_zarr(...)`, and see
  xarray's [user guide](https://docs.xarray.dev/en/stable/user-guide/index.html)
  and [ecosystem](https://docs.xarray.dev/en/stable/user-guide/ecosystem.html)
  for plotting, regridding and statistics.
- **Other emulators.** Weather and climate emulators such as Microsoft's
  [Aurora](https://github.com/microsoft/aurora), Cambridge's
  [Otter](https://github.com/cambridge-mlg/otter), UC San Diego's
  [U-Cast](https://github.com/Rose-STL-Lab/u-cast), Google DeepMind's
  [WeatherNext 2](https://huggingface.co/docs/transformers/model_doc/weathernext2)
  (in Hugging Face Transformers) and the models in NVIDIA's
  [Earth2Studio](https://github.com/NVIDIA/earth2studio) are built from similar
  pieces: a network, a target, a rollout and a loss. Comparing their designs is
  a good source of ideas. Adapting them to Samudra is left as an exercise to
  the reader.
