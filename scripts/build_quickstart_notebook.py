# SPDX-FileCopyrightText: 2026 Samudra Authors
#
# SPDX-License-Identifier: Apache-2.0

"""Generate ``notebooks/samudra-quickstart.ipynb`` from reviewable cell sources.

Run this script whenever a quickstart cell changes:

    uv run python scripts/build_quickstart_notebook.py
"""

import argparse
from pathlib import Path

import nbformat as nbf

REPO = Path(__file__).resolve().parent.parent
OUT = REPO / "notebooks" / "samudra-quickstart.ipynb"


INTRO_MD = """\
# Samudra 2 — Colab Quickstart

## Goal

Configure, train, and validate a Samudra 2 ocean emulator on public 2° OM4 data
using a free-tier Google Colab GPU, then forecast with it and train a model of
your own. The notebook demonstrates the YAML-driven workflow and leaves you
with an editable configuration and checkpoints for follow-up experiments.

Samudra installs from PyPI and streams the selected samples directly from
public S3 storage. The workflow runs entirely in Colab, with experiment
controls visible in YAML and local checkpoint output ready for follow-up work.

**Expected runtime:** depends on the Colab GPU and public S3 throughput.
Training and validation use short, explicit date windows and stream only the
requested chunks.

By the end of this notebook, you will be able to:

1. Read and edit the YAML controls for a Samudra training run.
2. Select and inspect public 2° OM4 data without downloading a local copy.
3. Train and validate Samudra 2, then locate the saved checkpoint.
4. Forecast 30 days ahead, compare it with ground truth, and interpret its
   bias and its skill against persistence.
5. Register a model of your own and train it with the same configuration.
6. Identify the controls to extend the run with more data, epochs, or variables.
"""

SETUP_MD = """\
## Setup

### 1. Install Samudra 2

First choose **Runtime → Change runtime type** and set the hardware accelerator
to **T4 GPU**.

Then run the cell below. It installs the `samudra` release this notebook is
written for from PyPI; the `cuda` extra adds torchvision, and PyTorch supplies
the GPU attention kernels.

Colab starts with NumPy already loaded. If installing Samudra changes the NumPy
version, the cell restarts the Python kernel once so the new version takes
effect. After Colab reconnects, choose **Runtime → Run all** again; the install
is then a no-op and the notebook runs through. When Samudra's NumPy requirement
matches Colab's, no restart happens.
"""

SAMUDRA_RELEASE = "0.6.0rc1"
"""The release the notebook installs: update it when a release changes the API."""

INSTALL_PY = f"""\
!pip install --quiet "samudra[cuda]=={SAMUDRA_RELEASE}"

import importlib.metadata, os, numpy
if numpy.__version__ != importlib.metadata.version("numpy"):
    print("Restarting to load the newly installed NumPy. Then choose Runtime → Run all again.")
    os.kill(os.getpid(), 9)
"""

CONFIG_MD = """\
## Steps

### 2. Write the YAML configuration

Samudra is configured primarily through YAML and secondarily through CLI
overrides. The first cell below uses Colab's `%%writefile` magic to create a
complete, commented YAML file that you can edit directly. The next cell loads
that file with `TrainConfig.from_yaml_and_cli()` and summarizes what will run.
Useful controls are kept visible:

- Change `epochs` or the date ranges to run a longer or shorter tutorial.
- Change `prognostic_vars_key` to include more or fewer ocean levels.
- Change `batch_size` if the selected Colab GPU has more or less memory.
- Change model fields to prototype another Samudra 2 architecture.
"""


QUICKSTART_YAML = """\
# A compact Samudra 2 training run for a free-tier Colab GPU.
# Every training, data, and model control is visible and editable.
debug: false
disk_mode: true
save_freq: 1
# One epoch keeps this instructional run short. Samudra presets commonly use
# 70 epochs; also extend the date windows for a substantive experiment.
epochs: 1
# Batch 8 keeps this quickstart comfortable on a free-tier Colab GPU.
batch_size: 8
learning_rate: 0.0006
gradient_accumulation_steps: 1
scheduler: {type: cosine}
# Evaluate the directly trained weights after this one-epoch quickstart.
test_using_ema: false
validation_score: one_step_rmse
loss:
  type: dynamic
  metric: mse
finetune: false
resume_ckpt_path: null
# Autoregressive forecast steps per training rollout. A curriculum lists stages,
# for example: steps: [{length: 1}, {length: 4, from_epoch: 20}].
steps: 1
preemptible: false
backend: cuda

experiment:
  name: samudra_quickstart
  rand_seed: 15
  base_output_dir: /content/samudra_outputs
  wandb:
    mode: disabled
    project: samudra_quickstart

data:
  # Number of raw ocean states supplied to each model call.
  input_steps: 1
  # Number of future raw ocean states emitted by each model call.
  output_steps: 1
  loading:
    type: cpu
    pin_mem: true
    concurrent_compute: true
    num_workers: 0
    persistent_workers: false
  sources:
    - type: om4
      # This is the bundled data/om4_demo.yaml source narrowed for the quickstart.
      # Five upper-ocean levels keep the free-tier run compact.
      prognostic_vars_key: thermo_dynamic_5
      boundary_vars_key: tau_hfds
      train_time:
        start: "1975-01-03"
        # 17 frames produce 16 one-step samples: two full batches per epoch.
        end: "1975-03-24"
      val_time:
        start: "1975-03-29"
        end: "1975-04-28"
      inference_time: null
      # Public, anonymous 2° OM4 stores on OSN.
      data_location:
        type: s3
        endpoint_url: "https://nyu1.osn.mghpcc.org"
        anon: true
        bucket: m2lines-pubs
        path: Samudra/v2026-09/om4_twodeg/OM4.zarr
      data_means_location:
        type: s3
        endpoint_url: "https://nyu1.osn.mghpcc.org"
        anon: true
        bucket: m2lines-pubs
        path: Samudra/v2026-09/om4_twodeg/OM4_means.zarr
      data_stds_location:
        type: s3
        endpoint_url: "https://nyu1.osn.mghpcc.org"
        anon: true
        bucket: m2lines-pubs
        path: Samudra/v2026-09/om4_twodeg/OM4_stds.zarr

model:
  # The network predicts the change since the last state, which is added to
  # that state, so a forecast starts near persistence and learns from there.
  # increment_rms scales each variable's change by its typical 5-day change,
  # read from OM4_increment_rms.zarr beside the data. `type: states` predicts
  # each next state outright.
  target: {type: increments, scale: increment_rms}
  # Recompute U-Net layers during backpropagation to reduce GPU memory use.
  checkpointing: all
  last_kernel_size: 3
  # Longitude is periodic, so circular padding avoids a seam at 0°/360°.
  pad: circular
  unet:
    # Each list entry describes one U-Net resolution stage.
    # Channels per stage control model capacity.
    ch_width: [280, 380, 480, 520]
    # Wider sampling gaps give deeper stages broader spatial context.
    dilation: [1, 2, 4, 8]
    # ConvNeXt blocks per stage control depth.
    n_layers: [1, 1, 1, 1]
    core_block:
      block_type: conv_next_block
      kernel_size: 3
      activation: capped_gelu
      upscale_factor: 2
      norm: batch
    # Average pooling reduces the spatial grid between encoder stages.
    down_sampling_block: avg_pool
    # Periodic upsampling reconstructs the grid without a longitude seam.
    up_sampling_block: zonally_periodic_upsample
"""


def render_quickstart_yaml() -> str:
    """Return the self-contained YAML config used by the generated notebook."""
    return QUICKSTART_YAML


CONFIG_YAML_CELL = "%%writefile /content/samudra_quickstart.yaml\n" + QUICKSTART_YAML


CONFIG_LOAD_PY = """\
from pathlib import Path

import samudra as sam
from IPython.display import Markdown, display

CONFIG_PATH = Path("/content/samudra_quickstart.yaml")
cfg = sam.config.TrainConfig.from_yaml_and_cli([str(CONFIG_PATH)])

display(Markdown(
    "#### Loaded training configuration\\n\\n"
    "| Config path | Epochs | Batch size | Backend |\\n"
    "|---|---:|---:|---|\\n"
    f"| `{CONFIG_PATH}` | {cfg.epochs} | {cfg.batch_size} | `{cfg.backend}` |"
))
"""


DATA_MD = """\
### 3. Inspect the selected public OM4 data

The YAML points to `OM4.zarr`, `OM4_means.zarr`, and `OM4_stds.zarr` in the
public `s3://m2lines-pubs/Samudra/v2026-09/om4_twodeg/` directory. The cell
opens remote metadata, selects the exact train and validation windows, and
loads the first frame's area-weighted global-mean sea-surface height (`zos`) as
a connectivity check. Following the CMIP convention, `zos` is dynamic sea level
with its global area-weighted mean removed, so this value should be close to
zero. Only the selected chunks stream into Colab.

These locations match Samudra's bundled
[`data/om4_demo.yaml`](https://github.com/m2lines/Samudra/blob/main/src/samudra/configs/data/om4_demo.yaml).
They remain explicit here because the quickstart selects shorter date ranges
and five upper-ocean levels.

The displayed table connects each observed value to the YAML control that
changes it, so you can turn this example into a new experiment.
"""

DATA_CHECK_PY = """\
from samudra.constants import build_om4_layout

source = cfg.data.sources[0]
ds = source.data_location.open()
train_window = ds.sel(time=source.train_time.time_slice)
val_window = ds.sel(time=source.val_time.time_slice)
data_layout = build_om4_layout(
    source.prognostic_vars_key,
    source.boundary_vars_key,
    grid_type=source.grid_type,
)
expected_variables = set(
    data_layout.prognostic_var_names + data_layout.boundary_var_names
)
lat_dim = "lat" if "lat" in ds.dims else "y"
lon_dim = "lon" if "lon" in ds.dims else "x"

assert (ds.sizes[lat_dim], ds.sizes[lon_dim]) == (90, 180)
assert expected_variables.issubset(ds.data_vars)
assert train_window.sizes["time"] == 17
assert val_window.sizes["time"] == 7
# Global statistics must be area-weighted: high-latitude cells are smaller.
# Land cells are NaN and drop out of both the sum and the weights.
first_zos = train_window["zos"].isel(time=0)
probe = first_zos.weighted(ds["areacello"].fillna(0)).mean().load()
assert abs(probe.item()) < 0.05, "area-mean sea-surface height should be ~0 m"

display(Markdown(
    "| Observed experiment setting | Selected value | YAML control |\\n"
    "|---|---:|---|\\n"
    f"| Grid | {ds.sizes[lat_dim]} × {ds.sizes[lon_dim]} (2°) | "
    "`data_location` |\\n"
    f"| Training time frames | {train_window.sizes['time']} | "
    "`train_time` |\\n"
    f"| Validation time frames | {val_window.sizes['time']} | "
    "`val_time` |\\n"
    f"| Prognostic fields | {len(data_layout.prognostic_var_names)} | "
    "`prognostic_vars_key` |\\n"
    f"| Batch size | {cfg.batch_size} | `batch_size` |"
))
print(f"Anonymous stream: {source.data_location}")
print(f"Connectivity probe — area-weighted mean zos of the first frame: {probe.item():.4f} m (≈ 0, as expected)")
print("Requested chunks streamed directly from public storage.")
ds.close()
"""

TRAIN_MD = """\
### 4. Train and validate Samudra 2

`sam.Trainer.from_config` builds the trainer the config describes:
normalization, masking, the dynamic variance-weighted loss, validation, and
checkpointing. The cell adds Samudra's `ProgressBar` callback, which shows each
batch's loss and, when the epoch ends, the training and validation losses.
`train` is a function because step 6 trains a second model the same way.
Warnings and errors remain visible.
"""

TRAIN_PY = """\
import logging

from samudra.utils.multiton import MultitonScope
from samudra.utils.train import CheckpointPaths

logging.getLogger("samudra").setLevel(logging.WARNING)


def train(cfg):
    \"\"\"Build the trainer a config describes, with a progress bar, and train it.\"\"\"
    with MultitonScope():
        trainer = sam.Trainer.from_config(cfg)
        # After validation, so the bar shows the validation loss too.
        trainer.callbacks.append(sam.callbacks.ProgressBar())
        trainer.fit(cfg.epochs)
    return trainer


trainer = train(cfg)
print("Latest checkpoint:", CheckpointPaths(cfg.experiment.nets_dir).latest_checkpoint_path)
"""

FORECAST_MD = """\
## Checks

### 5. Forecast 30 days and compare with ground truth

`forecast` runs the emulator freely through the validation window: each
prediction becomes the next input, and the forcing is read from the data. It
returns an `xarray.Dataset` in physical units, laid out like the source data,
so it lines up with the truth.

The maps show sea-surface height (`zos`, in metres) on the last forecast day.
The line plot scores every day with the area-weighted root-mean-square error
(RMSE) against *persistence*, a forecast that the ocean stays as it was on the
first day. Beating persistence is the first bar for any forecast, and it is a
high bar for sea-surface height, which changes little in a month. Samudra 2
predicts *increments*, changes to add to the last state, so its forecast starts
near persistence. After one epoch on 16 samples it has barely begun to learn
which changes to make: train longer (step 2's `epochs` and date windows) to see
it improve.
"""

FORECAST_PY = """\
import matplotlib.pyplot as plt
import numpy as np

source = cfg.data.sources[0]
truth_data = source.data_location.open()
area = truth_data["areacello"].fillna(0)
observed = truth_data["zos"].sel(time=source.val_time.time_slice)
# The forecast starts from the validation window's first state.
persistence = observed.isel(time=0, drop=True)


def zos_forecast(trainer, steps=6):
    \"\"\"A forecast of sea-surface height from a trainer's emulator, in metres.\"\"\"
    return trainer.model.forecast(trainer.data, steps=steps)["zos"]


def rmse_by_day(zos):
    \"\"\"The area-weighted RMSE of a forecast against the truth, at each forecast time.\"\"\"
    truth = observed.sel(time=zos.time)
    horizontal = [dim for dim in truth.dims if dim != "time"]
    return np.sqrt(((zos - truth) ** 2).weighted(area).mean(horizontal))


def plot_scores(scores):
    \"\"\"Each forecast's RMSE, day by day.\"\"\"
    fig, ax = plt.subplots(figsize=(6, 3.5), constrained_layout=True)
    for name, rmse in scores.items():
        days = 5 * np.arange(1, rmse.sizes["time"] + 1)
        ax.plot(days, rmse.values, marker="o", linewidth=2, label=name)
    ax.set(xlabel="Forecast day", ylabel="zos RMSE (m)", ylim=(0, None))
    ax.legend(frameon=False)
    plt.show()


forecast = zos_forecast(trainer)
truth = observed.sel(time=forecast.time).load()
last = {
    "Ground truth": truth.isel(time=-1),
    "Forecast": forecast.isel(time=-1),
    "Bias (forecast − truth)": forecast.isel(time=-1) - truth.isel(time=-1),
}
# Shared color limits from the truth, so one extreme forecast cell can't wash
# out the maps; the bias uses its 99th percentile.
state_limit = float(abs(last["Ground truth"]).max())
bias_limit = float(abs(last["Bias (forecast − truth)"]).quantile(0.99))
fig, axes = plt.subplots(1, 3, figsize=(14, 3.5), constrained_layout=True)
for ax, (title, field) in zip(axes, last.items(), strict=True):
    limit = bias_limit if title.startswith("Bias") else state_limit
    image = ax.imshow(field.values, origin="lower", cmap="RdBu_r", vmin=-limit, vmax=limit)
    ax.set_title(f"{title}, day {5 * forecast.sizes['time']}")
    ax.set_xticks([])
    ax.set_yticks([])
    fig.colorbar(image, ax=ax, fraction=0.025, label="zos (m)")
plt.show()

persistence_forecast = persistence.expand_dims(time=truth.time)
scores = {"Samudra 2": rmse_by_day(forecast), "Persistence": rmse_by_day(persistence_forecast)}
plot_scores(scores)
"""

MODEL_MD = """\
### 6. Make it yours: train a model of your own

A model is a `torch.nn.Module`, the *network*, and a config class that builds
it. Registering the config class with `sam.register_model` gives it a name that
YAML and command-line overrides can select. The network below is two
convolutions: it reads the current state and forcing and returns the next
state's channels. Samudra wraps it in an emulator that masks land, applies the
*target* from the YAML (scaled increments, as for Samudra 2), and feeds
predictions back in for forecasts.

The next cell trains it with the same YAML, overriding only the model and the
run's name. Samudra warns that `tiny_conv` doesn't take the U-Net's settings
and drops them; the settings every model shares, such as the target, carry
over. Then it adds your model's forecast to the scores. Change the network or
its `width` and run both cells again.
"""

MODEL_PY = """\
import torch
from torch import nn


class TinyConv(nn.Module):
    def __init__(self, in_channels, out_channels, width):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, width, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(width, out_channels, 3, padding=1),
        )

    def forward(self, history, forcing, ctx):
        return self.net(torch.cat([history, forcing], dim=1))


@sam.register_model("tiny_conv")
class TinyConvConfig(sam.config.BaseModelConfig):
    width: int = 64

    def build_network(self, spec):
        # spec describes the data: channel counts, grid shapes, and grid type.
        return TinyConv(spec.history_channels + spec.forcing_channels, spec.out_channels, self.width)
"""

MY_MODEL_ARGS = (
    "--model.type=tiny_conv",
    "--model.width=64",
    "--experiment.name=my_model",
)

_MY_MODEL_ARG_LINES = "\n".join(f'    "{arg}",' for arg in MY_MODEL_ARGS)

MY_MODEL_TRAIN_PY = f"""\
my_cfg = sam.config.TrainConfig.from_yaml_and_cli([
    str(CONFIG_PATH),
{_MY_MODEL_ARG_LINES}
])
my_trainer = train(my_cfg)
scores["Your model"] = rmse_by_day(zos_forecast(my_trainer))
plot_scores(scores)
"""

NEXT_MD = """\
## Next steps

- Edit the generated YAML to train for more epochs, use a longer time window,
  or include more ocean levels.
- Use `samudra train samudra_om4/train.yaml --data @data/om4_demo.yaml` for
  the full-depth bundled demo.
- Use `samudra eval ...` for long autoregressive rollouts and physical-space
  metrics.
- Move your model into a `.py` file and list it under `plugins:` in a YAML
  config, so `samudra train` can use it:
  [Extending Samudra](https://m2lines.github.io/Samudra/docs/config/#extending-samudra).
  [Testing code built on Samudra](https://m2lines.github.io/Samudra/docs/testing/)
  shows how to test it on small mock data.
- Compare several variants on a budget with
  [architecture search](https://m2lines.github.io/Samudra/docs/search/).
- Build data, models, and trainers in Python instead of YAML with the
  [Python Quickstart](https://m2lines.github.io/Samudra/docs/getting-started/python-quickstart/).
- Browse [good first issues](https://github.com/m2lines/Samudra/issues?q=is%3Aissue%20state%3Aopen%20label%3A%22good%20first%20issue%22)
  for approachable contributions.
- Read the [Samudra documentation](https://m2lines.github.io/Samudra/docs/).

If a setup or data step fails, please open a GitHub issue and include the
failing cell's output.
"""


def _markdown_cell(source: str, cell_id: str) -> nbf.NotebookNode:
    cell = nbf.v4.new_markdown_cell(source)
    cell["id"] = cell_id
    return cell


def _code_cell(
    source: str, cell_id: str, *, colab_form: bool = False
) -> nbf.NotebookNode:
    cell = nbf.v4.new_code_cell(source)
    cell["id"] = cell_id
    if colab_form:
        cell["metadata"]["cellView"] = "form"
    return cell


def build_notebook() -> nbf.NotebookNode:
    """Build and validate the quickstart notebook in memory."""
    notebook = nbf.v4.new_notebook()
    notebook.cells = [
        _markdown_cell(INTRO_MD, "intro"),
        _markdown_cell(SETUP_MD, "setup"),
        _code_cell(INSTALL_PY, "install-code"),
        _markdown_cell(CONFIG_MD, "config"),
        _code_cell(CONFIG_YAML_CELL, "config-yaml"),
        _code_cell(CONFIG_LOAD_PY, "config-load-code"),
        _markdown_cell(DATA_MD, "data"),
        _code_cell(DATA_CHECK_PY, "data-check-code"),
        _markdown_cell(TRAIN_MD, "train"),
        _code_cell(TRAIN_PY, "train-code"),
        _markdown_cell(FORECAST_MD, "forecast"),
        _code_cell(FORECAST_PY, "forecast-code"),
        _markdown_cell(MODEL_MD, "my-model"),
        _code_cell(MODEL_PY, "my-model-code"),
        _code_cell(MY_MODEL_TRAIN_PY, "my-model-train-code"),
        _markdown_cell(NEXT_MD, "next"),
    ]
    notebook.metadata = {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3",
        },
        "language_info": {"name": "python", "version": "3.13"},
        "colab": {"provenance": [], "gpuType": "T4"},
        "accelerator": "GPU",
    }
    nbf.validate(notebook)
    return notebook


def main(*, check: bool = False) -> None:
    """Write the generated notebook, or check that the committed copy is current."""
    notebook = build_notebook()
    if check:
        if not OUT.exists() or nbf.read(OUT, as_version=4) != notebook:
            raise SystemExit(
                "notebooks/samudra-quickstart.ipynb is stale; run "
                "`uv run python scripts/build_quickstart_notebook.py`"
            )
        print(f"{OUT.relative_to(REPO)} is current")
        return

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", encoding="utf-8") as output:
        nbf.write(notebook, output)
    print(f"Wrote {OUT.relative_to(REPO)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check",
        action="store_true",
        help="fail if the checked-in notebook differs from the generated notebook",
    )
    main(check=parser.parse_args().check)
