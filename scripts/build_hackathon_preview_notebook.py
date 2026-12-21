# SPDX-FileCopyrightText: 2026 Samudra Authors
#
# SPDX-License-Identifier: Apache-2.0

"""Build ``notebooks/samudra-hackathon-preview.ipynb``, a preview of the hackathon notebook.

It installs Samudra from this preview branch, so it can be opened in Colab before a release:

    uv run python scripts/build_hackathon_preview_notebook.py
"""

from pathlib import Path

import nbformat as nbf

REPO = Path(__file__).resolve().parent.parent
OUT = REPO / "notebooks" / "samudra-hackathon-preview.ipynb"
BRANCH = "experiment/hackathon-notebook-preview"

INTRO_MD = """\
# Forecast the ocean with Samudra, then beat the baseline

*A preview of the hackathon notebook, installed from an unreleased branch.*

[Samudra](https://github.com/m2lines/Samudra) is an ocean emulator: a neural
network that learns to step a physical ocean simulation forward, five days at a
time. You'll train one on GFDL's OM4 simulation at 2° resolution, make a 30-day
forecast, and score it against the simplest possible forecast: *persistence*,
which says tomorrow looks like today. Then you'll change something and score it
again. That loop is the hackathon:

1. **Look** at the ocean you're forecasting.
2. **Train** an emulator.
3. **Forecast** 30 days ahead.
4. **Score** it against persistence.
5. **Change** something, and go back to step 2.

Each run fits in a free Colab session on a T4 GPU.
"""

SETUP_MD = """\
## Setup

Choose **Runtime → Change runtime type → T4 GPU**, then run the cell below. It
installs Samudra and checks that the GPU is there.

Colab starts with NumPy already loaded. If installing Samudra changes NumPy's
version, the cell restarts the kernel once: when Colab reconnects, choose
**Runtime → Run all** again.
"""

INSTALL_PY = f"""\
# @title Install Samudra (about a minute)
# The preview installs this branch's files as an archive: a git URL would fetch the
# repository's whole history. An archive has no git tags to version from, hence the
# placeholder version.
%env SETUPTOOLS_SCM_PRETEND_VERSION_FOR_SAMUDRA=0.0.0+preview
!pip install --quiet "samudra[cuda] @ https://github.com/m2lines/Samudra/archive/refs/heads/{BRANCH}.zip"

import importlib.metadata, os, numpy
if numpy.__version__ != importlib.metadata.version("numpy"):
    print("Restarting to load the newly installed NumPy. Then choose Runtime → Run all again.")
    os.kill(os.getpid(), 9)

import torch
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
if DEVICE == "cpu":
    print("No GPU: choose Runtime → Change runtime type → T4 GPU, or expect a slow run.")
else:
    print(f"Ready, on a {{torch.cuda.get_device_name()}}.")
"""

DATA_MD = """\
## 1. Get the data

The data is GFDL's OM4 ocean simulation, forced by the observed atmosphere from
1958 to 2022. Each time step is a five-day mean. Samudra can stream it from a
public bucket, but streaming re-reads every sample in every epoch, so we copy
the years we need to Colab's disk once (a few hundred megabytes). If Colab
reconnects, the copy is still there and this cell skips it.

Samudra predicts the ocean's **state**: temperature (`thetao`), salinity
(`so`), currents (`uo`, `vo`) and sea-surface height (`zos`). We use the top
five depth levels, from 2.5 m to 40 m. The atmosphere supplies the **forcing**
at each step: wind stress (`tauuo`, `tauvo`) and surface heat flux (`hfds`).
"""

DATA_PY = """\
import pathlib
import dask
import xarray as xr
from dask.diagnostics import ProgressBar
from samudra.constants import build_om4_layout

TRAIN = ("1977-01-03", "1979-12-29")  # three years to learn from
VAL = ("1980-01-03", "1980-06-29")    # half a year it never sees in training
PROGNOSTIC, FORCING = "thermo_dynamic_5", "tau_hfds"
DATA_DIR = pathlib.Path("/content/om4_twodeg")

def download(data_dir):
    \"\"\"Copy the training and validation years of the public 2° store to local disk.\"\"\"
    url = "s3://m2lines-pubs/Samudra/v2026-09/om4_twodeg"
    options = {"anon": True, "client_kwargs": {"endpoint_url": "https://nyu1.osn.mghpcc.org"}}
    layout = build_om4_layout(PROGNOSTIC, FORCING, grid_type="gaussian")
    store = xr.open_zarr(f"{url}/OM4.zarr", storage_options=options)
    static = [name for name in store.data_vars if "time" not in store[name].dims]
    names = layout.prognostic_var_names + layout.boundary_var_names + static
    subset = store[names].sel(time=slice(TRAIN[0], VAL[1]))
    with dask.config.set(scheduler="threads", num_workers=32), ProgressBar():
        for stats in ("OM4_means.zarr", "OM4_stds.zarr"):
            xr.open_zarr(f"{url}/{stats}", storage_options=options).to_zarr(data_dir / stats, mode="w")
        subset.to_zarr(data_dir / "OM4.zarr.partial", mode="w")
    (data_dir / "OM4.zarr.partial").rename(data_dir / "OM4.zarr")

if not (DATA_DIR / "OM4.zarr").exists():
    download(DATA_DIR)
print(f"Data ready in {DATA_DIR}.")
"""

LOOK_MD = """\
## 2. Look at the ocean

`sam.data.om4` turns the copy into training data: the variables, the training
and validation dates, and the normalization statistics. For plots and scores
we also open it as an xarray Dataset, with the depth levels stacked.
"""

LOOK_PY = """\
import matplotlib.pyplot as plt
import numpy as np
import samudra as sam
from samudra.utils.data import stack_levels

data = sam.data.om4(
    "om4_twodeg", prognostic=PROGNOSTIC, forcing=FORCING, train=TRAIN, val=VAL,
    location=DATA_DIR / "OM4.zarr",
)
names = data.layout.prognostic_var_names + data.layout.boundary_var_names
truth = stack_levels(xr.open_zarr(DATA_DIR / "OM4.zarr")[names], data.layout)

first = truth.sel(time=slice(*TRAIN)).isel(time=0)  # times are cftime dates, so select by slice
fig, axes = plt.subplots(1, 2, figsize=(13, 3.6), constrained_layout=True)
first.thetao.isel(lev=0).plot(ax=axes[0], cmap="RdYlBu_r", vmin=-2, vmax=32, cbar_kwargs={"label": "°C"})
axes[0].set_title("Sea-surface temperature")
first.zos.plot(ax=axes[1], cmap="RdBu_r", cbar_kwargs={"label": "m"})
axes[1].set_title("Sea-surface height")
fig.suptitle(f"The ocean on {first.time.dt.strftime('%Y-%m-%d').item()}")
plt.show()
print(f"The network sees {data.in_channels} channels and predicts {data.out_channels}.")
"""

TRAIN_MD = """\
## 3. Train an emulator

An **emulator** wraps a **network**, any PyTorch module that maps the current
state and forcing to the next state. It also zeroes land and feeds each
prediction back in as the next input. We start with Samudra 2's U-Net. The
**trainer** runs the loop: each epoch is one pass over the three training years,
followed by a validation score on the first half of 1980.

`EPOCHS` is the main dial: more epochs means better forecasts and a longer wait.
"""

TRAIN_PY = """\
EPOCHS = 3  # @param {type: "integer"}

def train(emulator, epochs=EPOCHS):
    trainer = sam.Trainer(
        emulator,
        sam.objective.Rollout(sam.losses.mse),
        data,
        curriculum=sam.Curriculum.constant(length=1, batch_size=8),
        callbacks=[sam.callbacks.Validation(data, sam.losses.mse), sam.callbacks.ProgressBar()],
        device=DEVICE,
    )
    trainer.fit(epochs=epochs)
    return trainer

samudra2 = sam.Emulator.for_data(sam.models.samudra2(data), data)
print(f"Samudra 2: {sum(p.numel() for p in samudra2.parameters()) / 1e6:.0f} M parameters")
samudra2_trainer = train(samudra2)
"""

FORECAST_MD = """\
## 4. Forecast 30 days

`forecast` starts from the first state of the validation period and steps forward six times,
reading the atmosphere's forcing at each step. It returns an xarray Dataset in
physical units, laid out like the truth, with land as NaN. We forecast with the
trainer's averaged (EMA) weights, the ones its validation scores.
"""

FORECAST_PY = """\
STEPS = 6  # five days each

with samudra2_trainer.eval_weights():
    forecast = samudra2.forecast(data, steps=STEPS)

day = forecast.time[-1]
fig, axes = plt.subplots(1, 3, figsize=(16, 3.6), constrained_layout=True)
sst_truth = truth.thetao.sel(time=day).isel(lev=0)
sst_forecast = forecast.thetao.sel(time=day).isel(lev=0)
sst_truth.plot(ax=axes[0], cmap="RdYlBu_r", vmin=-2, vmax=32)
sst_forecast.plot(ax=axes[1], cmap="RdYlBu_r", vmin=-2, vmax=32)
(sst_forecast - sst_truth).plot(ax=axes[2], cmap="RdBu_r", vmin=-2, vmax=2)
for ax, title in zip(axes, ["Truth", "Samudra 2", "Forecast − truth"]):
    ax.set_title(f"{title}, day {STEPS * 5}")
plt.show()
"""

SCORE_MD = """\
## 5. Score it against persistence

Persistence forecasts that every later state equals the starting one. It's hard
to beat in the first days, because the ocean changes slowly. We compare the
area-weighted root-mean-square error (RMSE) over the ocean at each lead time:
lower is better. A real scorecard looks at more variables, depths and regions,
but this is the idea.
"""

SCORE_PY = """\
def rmse(prediction, variable, lev=None):
    \"\"\"Area-weighted RMSE over the ocean at each lead time.\"\"\"
    p, t = prediction[variable], truth[variable].sel(time=prediction.time)
    if lev is not None:
        p, t = p.sel(lev=lev), t.sel(lev=lev)
    return np.sqrt(((p - t) ** 2).weighted(truth.areacello.fillna(0)).mean(("y", "x")))

start = truth.get_index("time").get_loc(forecast.time.values[0]) - 1  # the newest input state
persistence = truth.isel(time=[start] * STEPS).assign_coords(time=forecast.time)
forecasts = {"persistence": persistence, "Samudra 2": forecast}

def plot_scores(forecasts):
    lead_days = 5 * np.arange(1, STEPS + 1)
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.6), constrained_layout=True)
    for name, prediction in forecasts.items():
        axes[0].plot(lead_days, rmse(prediction, "thetao", lev=2.5), "o-", label=name)
        axes[1].plot(lead_days, rmse(prediction, "zos"), "o-", label=name)
    axes[0].set(title="Sea-surface temperature", xlabel="lead (days)", ylabel="RMSE (°C)")
    axes[1].set(title="Sea-surface height", xlabel="lead (days)", ylabel="RMSE (m)")
    axes[0].legend()
    plt.show()

plot_scores(forecasts)
"""

CHANGE_MD = """\
## 6. Change something

Here is a much smaller network: two convolutions, so each prediction only sees
neighbouring cells. Train it the same way, and its scores join the plot.

Some things to try, here or in your own network:

- **Predict the change, not the state.** Pass
  `target=sam.targets.Increments.for_data(data)` to `sam.Emulator.for_data`.
  The network then learns the five-day increment, which is small and smooth.
- **Train on longer rollouts.** `sam.Curriculum.constant(length=2, ...)` trains on
  two-step forecasts, so errors that grow when predictions are fed back in are
  penalized.
- **Weight the variables.** `sam.losses.DynamicLoss` balances channels so that
  salinity and currents count as much as temperature.
- **More data, more epochs.** Widen `TRAIN` (delete the copy in `DATA_DIR` so it
  downloads again) and raise `EPOCHS`.
"""

CHANGE_PY = """\
import torch
from torch import nn

class TinyConv(nn.Module):
    \"\"\"Two 3×3 convolutions: the smallest network that sees its neighbours.\"\"\"

    def __init__(self, data, width=64):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(data.in_channels, width, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(width, data.out_channels, 3, padding=1),
        )

    def forward(self, prognostic, forcing, grid):
        return self.layers(torch.cat([prognostic, forcing], dim=1))

mine = sam.Emulator.for_data(TinyConv(data), data)
mine_trainer = train(mine)
with mine_trainer.eval_weights():
    forecasts["TinyConv"] = mine.forecast(data, steps=STEPS)
plot_scores(forecasts)
"""

NEXT_MD = """\
## What next

- The [Python quickstart](https://m2lines.github.io/Samudra/docs/getting-started/python-quickstart/)
  explains each object, and the
  [Samudra documentation](https://m2lines.github.io/Samudra/docs/) the rest.
- Stuck? The sharp edges page (coming soon) lists the surprises we know about.

**This is a preview:** please tell us what felt good, what felt slow or confusing,
and what you wished you could do.
"""


def _cell(kind: str, source: str, cell_id: str, *, form: bool = False) -> nbf.NotebookNode:
    cell = nbf.v4.new_markdown_cell(source) if kind == "md" else nbf.v4.new_code_cell(source)
    cell["id"] = cell_id
    if form:
        cell["metadata"]["cellView"] = "form"
    return cell


def build() -> nbf.NotebookNode:
    notebook = nbf.v4.new_notebook()
    notebook.cells = [
        _cell("md", INTRO_MD, "intro"),
        _cell("md", SETUP_MD, "setup"),
        _cell("code", INSTALL_PY, "install-code", form=True),
        _cell("md", DATA_MD, "data"),
        _cell("code", DATA_PY, "data-code"),
        _cell("md", LOOK_MD, "look"),
        _cell("code", LOOK_PY, "look-code"),
        _cell("md", TRAIN_MD, "train"),
        _cell("code", TRAIN_PY, "train-code"),
        _cell("md", FORECAST_MD, "forecast"),
        _cell("code", FORECAST_PY, "forecast-code"),
        _cell("md", SCORE_MD, "score"),
        _cell("code", SCORE_PY, "score-code"),
        _cell("md", CHANGE_MD, "change"),
        _cell("code", CHANGE_PY, "change-code"),
        _cell("md", NEXT_MD, "next"),
    ]
    notebook.metadata = {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.13"},
        "colab": {"provenance": [], "gpuType": "T4"},
        "accelerator": "GPU",
    }
    nbf.validate(notebook)
    return notebook


if __name__ == "__main__":
    nbf.write(build(), OUT)
    print(f"Wrote {OUT.relative_to(REPO)}")
