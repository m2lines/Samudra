<!--
SPDX-FileCopyrightText: 2026 Samudra Authors

SPDX-License-Identifier: CC-BY-4.0
-->

# Sharp Edges

Samudra has some behaviors that surprise people the first time, and this page
collects the ones we know about. Each entry says what you see, why it happens,
and what to do. If something surprised you and it isn't here, please
[open an issue](https://github.com/m2lines/Samudra/issues) so we can add it, or
fix it.

The examples use `import samudra as sam`, as the
[Python Quickstart](python-quickstart.md) does.

## Installing

### `pip` finds no version of Samudra that installs

Samudra's releases so far support Python 3.12 only. Colab's default runtime
moved to Python 3.13 in late 2026, so `pip install samudra` there finds no
installable release. Check with `python --version`. Support for 3.13 is on its
way. Until it's released, on Colab, choose **Runtime → Change runtime version**
and pick a runtime with Python 3.12.

### Installing from a git URL takes minutes

`pip install "samudra @ git+https://github.com/m2lines/Samudra@<branch>"`
downloads the repository's whole history, which is 2.7 GB. To install an
unreleased branch, install its files as an archive instead. The archive has no
git tags to read a version from, so give it a placeholder version:

```bash
SETUPTOOLS_SCM_PRETEND_VERSION_FOR_SAMUDRA=0.0.0+dev \
  pip install "samudra @ https://github.com/m2lines/Samudra/archive/refs/heads/<branch>.zip"
```

## Data

### The first epoch takes minutes, and so does every epoch after it

`sam.data.om4` streams data from the public bucket on the Open Storage Network
(OSN). The stores keep each variable at each time step in its own small object,
so every training sample makes dozens of requests, and OSN takes a fraction of
a second to answer each one. Streaming also re-reads every sample in every
epoch.

For anything more than a quick look, copy the years you need to local disk once
and pass the copy as `location=`. The
[hackathon notebook](https://github.com/m2lines/Samudra/blob/experiment/hackathon-notebook-preview/notebooks/samudra-hackathon-preview.ipynb)
has a download cell that does this: 3.5 years of the 2° data, about 650 MB. A
local copy also keeps working when many people read the bucket at once.

If you do stream, read each sample's variables concurrently:

```python
from samudra.config import CpuDataLoadingConfig

data = sam.data.om4(..., loading=CpuDataLoadingConfig(concurrent_compute=True))
```

In our measurements that halved the time per sample.

### `ds.thetao` returns a dictionary, not data

The OM4 stores keep each depth level as its own variable: `thetao_0` is the
surface level, and `thetao_18` the deepest. There's no variable called `thetao`,
so xarray's attribute access falls through to the dataset's *attributes*, where
`thetao` names a dictionary of metadata. Read a level as `ds["thetao_0"]`, or
stack the levels back into `thetao(lev, ...)` with
`samudra.utils.data.stack_levels(ds, data.layout)`. Forecasts already come
stacked.

### Selecting a date with `method="nearest"` raises a `TypeError`

`ds.sel(time="1977-01-03", method="nearest")` fails with
`'<' not supported between instances of 'str' and 'cftime._cftime.DatetimeJulian'`.
The stores' times are `cftime` dates in the Julian calendar, and xarray can't
compare a string with them when it searches for the nearest one. Select with a
slice instead, such as `ds.sel(time=slice("1977-01-03", "1977-01-08"))`, or pass
a `cftime` date.

### Not every step is five days long

Each calendar year holds 73 five-day steps, starting from January 3. So the step
across each leap-year boundary is six days long. A model that adds a fixed
five-day increment to dates will drift by a day every four years.

### The network never sees physical units

Networks read and write *normalized* values: each channel minus its mean,
divided by its standard deviation. When you inspect a training batch, you're
looking at normalized values. `forecast` returns physical units, with land as
NaN.

Land in the network's input is zero, not NaN: by default the data is normalized
first and land is then filled with zero (`normalize_before_mask` and
`masked_fill_value` control this). The emulator zeroes land in the network's
output, and the loss counts only ocean cells, so a network shouldn't rely on
land values.

## Training and forecasting

### My forecast disagrees with the validation score

By default the trainer keeps an exponential moving average (EMA) of the
weights, and validation scores the averaged weights. `emulator.forecast` uses
the emulator's *current* weights. To forecast with the weights validation
reported on, forecast inside `trainer.eval_weights()`:

```python
with trainer.eval_weights():
    forecast = emulator.forecast(data, steps=6)
```

### A model that has learned nothing scores well in the deep ocean

Below the mixed layer the ocean barely changes over a few weeks, so the raw
error of almost any forecast is small there. Always compare against simple
baselines. Persistence says the ocean stays as it is, and climatology says it
does what it usually does at this time of year. A good emulator beats both.

### `data.in_channels` doesn't match my network's first layer

A network's `forward(prognostic, forcing, grid)` receives the state's history
and the forcing as two tensors. `data.in_channels` counts both together: the
prognostic channels times `input_steps`, plus the forcing channels. A
convolutional network usually concatenates them first:
`torch.cat([prognostic, forcing], dim=1)`.

### `forecast(steps=...)` raises for some step counts

`steps` counts five-day time steps, not model calls. An emulator that predicts
`output_steps` states per call can only forecast a multiple of that, so with
`output_steps=2`, `steps` must be even.

## Writing your own emulator or objective

### Overriding `step` raises a `TypeError`

`Emulator.step` masks land, decodes the network's output through the target,
and advances the history, so every emulator does these the same way. Override
`predict` instead. It returns a pair: the network's output and the rollout's
memory (return `state.memory` unchanged if your emulator has none).

### An emulator that declares an input gets a `TypeError` or `KeyError`

An emulator can ask for per-step data inputs, such as `inputs = ("time",)`.
Each batch step then carries them in `step.inputs`, and whatever calls `step`
has to pass them on: `emulator.step(state, step.forcing, ctx, **step.inputs)`.
The built-in objectives, validation and forecasts do. Your own objective must
too.

### `time` isn't seconds since 1970 in real time

The `time` input holds the times of the states a step predicts, as seconds since
1970-01-01 *in the data's own calendar*. For a Julian or no-leap calendar, that
differs from real elapsed time. Use it for seasonal features, and don't convert
it with `datetime`.

### A typed `predict` can't name a required input

If you annotate `predict(self, state, forcing, ctx, *, time)`, type checkers
reject it, because the base class's signature takes `**inputs`. Keep `**inputs`
and read `inputs["time"]`.

### The Rust loader raises when an emulator declares inputs

The Rust data loader doesn't yet supply per-step inputs, and it says so rather
than silently leaving them out. Use the default Python loader for an emulator
with `inputs`.

## Scripts and environments

### `DataLoader worker exited unexpectedly` on macOS or Windows

On macOS and Windows, the data loader's worker processes start by importing
your script. A script without an `if __name__ == "__main__":` guard then runs
again in every worker. Put your training code under the guard. Also check that
no file in your script's folder shares a name with a standard-library module,
such as `concurrent.py`: the workers import it in place of the real one. Colab
runs Linux, which starts workers differently, so notebooks there aren't
affected.

### Two codebases' heat contents differ by 3.7%

`samudra.constants.CP_SW` is 3992 J kg⁻¹ K⁻¹ (MOM6's value), and the metrics in
`samudra.metrics` use 3850. Ocean heat content computed through the two differs
by 3.7%, so don't compare them directly
([#975](https://github.com/m2lines/Samudra/issues/975)).
