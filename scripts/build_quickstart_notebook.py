# SPDX-FileCopyrightText: 2026 Samudra Authors
#
# SPDX-License-Identifier: Apache-2.0

"""Generate the quickstart notebooks from reviewable cell sources.

``notebooks/samudra-quickstart.ipynb`` trains from a YAML config, and
``notebooks/samudra-python-quickstart.ipynb`` from the Python API. Run this
script whenever a quickstart cell changes:

    uv run python scripts/build_quickstart_notebook.py
"""

import argparse
from pathlib import Path

import nbformat as nbf

REPO = Path(__file__).resolve().parent.parent
OUT = REPO / "notebooks" / "samudra-quickstart.ipynb"
API_OUT = REPO / "notebooks" / "samudra-python-quickstart.ipynb"


INTRO_MD = """\
# Samudra 2 — Colab Quickstart

## Goal

Configure, train, validate, and visualize a Samudra 2 ocean emulator on public
2° OM4 data using a free-tier Google Colab GPU. The notebook demonstrates the
complete YAML-driven workflow and leaves you with an editable configuration
and checkpoint for follow-up experiments.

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
4. Compare a held-out prediction with ground truth and interpret its bias.
5. Identify the controls to extend the run with more data, epochs, or variables.
"""

SETUP_MD = """\
## Setup

### 1. Install Samudra 2

First choose **Runtime → Change runtime type** and set:

- **Hardware accelerator:** T4 GPU.
- **Runtime version:** 2026.07, which uses Python 3.12. Samudra doesn't support
  Python 3.13 yet, so on newer runtime versions pip finds no installable release.

Then run the cell below. It installs the latest stable `samudra` release from
PyPI; the `cuda` extra adds torchvision, and PyTorch supplies the GPU attention
kernels.

Colab starts with NumPy already loaded. If installing Samudra changes the NumPy
version, the cell restarts the Python kernel once so the new version takes
effect. After Colab reconnects, choose **Runtime → Run all** again; the install
is then a no-op and the notebook runs through. When Samudra's NumPy requirement
matches Colab's, no restart happens.
"""

INSTALL_PY = """\
!pip install --quiet "samudra[cuda]"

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
# Temporal spacing between input and target frames; 1 uses consecutive frames.
data_stride: [1]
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

from IPython.display import Markdown, display
from samudra.config import TrainConfig

CONFIG_PATH = Path("/content/samudra_quickstart.yaml")
cfg = TrainConfig.from_yaml_and_cli([str(CONFIG_PATH)])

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

`Trainer.from_config` builds the normal `Trainer` from the config: normalization,
masking, dynamic variance-weighted loss, validation, and checkpointing. Two
small callbacks below add one `tqdm` bar for the training batches and another
for the validation batches. Each completed bar shows its final loss and elapsed
time while keeping the output focused on progress, warnings, and errors.

Warnings and errors remain visible. The final table presents the run settings,
losses, and saved checkpoint separately.
"""

TRAIN_PY = """\
import logging

from IPython.display import Markdown, display
from samudra.callbacks import Callback, Validation
from samudra.train import Trainer
from samudra.utils.multiton import MultitonScope
from samudra.utils.train import CheckpointPaths
from tqdm.auto import tqdm

samudra_logger = logging.getLogger("samudra")
for handler in tuple(samudra_logger.handlers):
    if handler.get_name() == "samudra-colab-progress":
        samudra_logger.removeHandler(handler)
        handler.close()
samudra_logger.setLevel(logging.WARNING)


# Draws a progress bar over each epoch's training batches.
class TrainingProgress(Callback):
    def on_epoch_start(self, trainer, epoch):
        self.progress = tqdm(
            total=len(trainer.train_loader),
            desc=f"Training epoch {epoch}/{trainer.epochs}",
            unit="batch",
            dynamic_ncols=True,
            leave=True,
        )

    def on_batch_end(self, trainer, end):
        self.progress.update()

    def on_epoch_end(self, trainer, end):
        self.loss = float(end.train_logs["train/mean/loss"])
        self.progress.set_postfix(loss=f"{self.loss:.4f}")
        self.progress.close()


# Runs the trainer's validation callback with a progress bar over its batches.
class ValidationProgress(Callback):
    def __init__(self, validation):
        self.validation = validation

    def on_epoch_end(self, trainer, end):
        original_loader = trainer.val_loader
        try:
            with tqdm(
                original_loader,
                total=len(original_loader),
                desc=f"Validating epoch {end.epoch}/{trainer.epochs}",
                unit="batch",
                dynamic_ncols=True,
                leave=True,
            ) as progress:
                trainer.val_loader = progress
                self.validation.on_epoch_end(trainer, end)
                self.loss = float(end.logs["val/mean/loss"])
                progress.set_postfix(loss=f"{self.loss:.4f}")
        finally:
            trainer.val_loader = original_loader


with MultitonScope():
    trainer = Trainer.from_config(cfg)
    training_progress = TrainingProgress()
    # The training bar closes before validation starts, so it comes first.
    trainer.callbacks = [training_progress] + [
        ValidationProgress(callback) if isinstance(callback, Validation) else callback
        for callback in trainer.callbacks
    ]
    validation_progress = next(
        callback
        for callback in trainer.callbacks
        if isinstance(callback, ValidationProgress)
    )
    trainer.fit(cfg.epochs)

display(Markdown(
    "### Training complete\\n\\n"
    "| Epochs | Batch size | Train loss | Validation loss |\\n"
    "|---:|---:|---:|---:|\\n"
    f"| {cfg.epochs} | {cfg.batch_size} | "
    f"{training_progress.loss:.4f} | "
    f"{validation_progress.loss:.4f} |\\n\\n"
    "#### Latest checkpoint\\n\\n"
    f"`{CheckpointPaths(cfg.experiment.nets_dir).latest_checkpoint_path}`"
))
"""

PREDICTION_MD = """\
## Checks

### 5. Compare one prediction with ground truth

The final cell runs the trained model on one held-out validation batch and
plots normalized sea-surface height (`zos`). Ground truth, prediction, and
prediction-minus-truth bias share consistent color scales for direct visual
comparison.
"""

PREDICTION_PY = """\
import matplotlib.pyplot as plt
import numpy as np
import torch

batch = next(iter(trainer.val_loader))
first = batch[0]
trainer.model.eval()
with torch.no_grad():
    state = trainer.model.start(first.prognostic, batch.ctx)
    prediction, _ = trainer.model.step(state, first.forcing, batch.ctx)

prognostic_names = trainer.data_layout.prognostic_var_names
zos_index = prognostic_names.index("zos")
zos_mask = trainer.data.primary_source.masks.prognostic[zos_index].cpu().numpy()
predicted_zos = np.where(
    zos_mask, prediction[0, zos_index].detach().cpu().numpy(), np.nan
)
target_zos = np.where(
    zos_mask, first.label[0, zos_index].detach().cpu().numpy(), np.nan
)
bias_zos = predicted_zos - target_zos

state_limit = max(
    float(np.nanmax(np.abs(target_zos))),
    float(np.nanmax(np.abs(predicted_zos))),
)
bias_limit = float(np.nanmax(np.abs(bias_zos)))

fig, axes = plt.subplots(1, 3, figsize=(14, 3.5), constrained_layout=True)
fields = [target_zos, predicted_zos, bias_zos]
titles = ["Ground truth", "Prediction", "Bias (prediction − truth)"]
for column, (field, title) in enumerate(zip(fields, titles, strict=True)):
    limit = bias_limit if column == 2 else state_limit
    image = axes[column].imshow(
        field,
        origin="lower",
        cmap="RdBu_r",
        vmin=-limit,
        vmax=limit,
    )
    axes[column].set_title(f"{title}\\n(normalized zos)")
    axes[column].set_xticks([])
    axes[column].set_yticks([])
    fig.colorbar(image, ax=axes[column], fraction=0.025)

plt.show()
"""

NEXT_MD = """\
## Next steps

- Edit the generated YAML to train for more epochs, use a longer time window,
  or include more ocean levels.
- Use `samudra train samudra_om4/train.yaml --data @data/om4_demo.yaml` for
  the full-depth bundled demo.
- Use `samudra eval ...` for long autoregressive rollouts and physical-space
  metrics.
- Explore the bundled `samudra_multi_om4` preset for multi-resolution
  training.
- Browse [good first issues](https://github.com/m2lines/Samudra/issues?q=is%3Aissue%20state%3Aopen%20label%3A%22good%20first%20issue%22)
  for approachable contributions.
- Read the [Samudra documentation](https://m2lines.github.io/Samudra/docs/).

If a setup or data step fails, please open a GitHub issue and include the
failing cell's output.
"""


API_INTRO_MD = """\
# Samudra 2 in Python — Colab Quickstart

## Goal

Train a Samudra 2 ocean emulator on public 2° OM4 data with Samudra's Python
API, then make a 30-day forecast in physical units, on a free-tier Google
Colab GPU. Each step is a Python object you can swap: the data, the network,
the emulator that rolls it forward, the objective that turns a batch into a
loss, and the trainer with its callbacks.

By the end of this notebook, you will be able to:

1. Select OM4 variables and dates with `sam.data.om4(...)`.
2. Build Samudra 2's network and wrap it in an emulator.
3. Train it with `sam.Trainer` and watch the loss in a progress bar.
4. Make a forecast as an `xarray.Dataset` and plot it.

The [YAML quickstart](https://colab.research.google.com/github/m2lines/Samudra/blob/main/notebooks/samudra-quickstart.ipynb)
runs the same training from a config file.
"""

API_INSTALL_PY = (
    INSTALL_PY
    + """\

import samudra
if not hasattr(samudra, "Emulator"):
    raise RuntimeError(
        f"samudra {samudra.__version__} predates the Python API this notebook "
        "uses; install a newer release"
    )
"""
)

API_DATA_MD = """\
## Steps

### 2. Choose the data

`sam.data.om4` selects a published OM4 dataset, its variables and its training
and validation dates, and streams them anonymously from the m2lines bucket on
the Open Storage Network (OSN). Only the chunks a batch needs are read.

- `prognostic="thermo_dynamic_5"` is the ocean state the model predicts:
  temperature (`thetao`), salinity (`so`) and velocity (`uo`, `vo`) on the top
  five levels, and sea-surface height (`zos`).
- `forcing="tau_hfds"` is what the atmosphere supplies at each step: wind
  stress (`tauuo`, `tauvo`) and net surface heat flux (`hfds`).
- Each time step is a five-day mean, so the 17 training dates make 16
  one-step training samples.
"""

API_DATA_PY = """\
import samudra as sam

data = sam.data.om4(
    "om4_twodeg",
    prognostic="thermo_dynamic_5",
    forcing="tau_hfds",
    train=("1975-01-03", "1975-03-24"),
    val=("1975-03-29", "1975-04-28"),
)
print(f"{len(data.layout.prognostic_var_names)} prognostic channels: "
      f"{', '.join(data.layout.prognostic_var_names)}")
print(f"{len(data.layout.boundary_var_names)} forcing channels: "
      f"{', '.join(data.layout.boundary_var_names)}")
print(f"The network takes {data.in_channels} channels and returns {data.out_channels}.")
"""

API_MODEL_MD = """\
### 3. Build the emulator

A *network* is any `torch.nn.Module` that maps the current state and forcing
to the next state, `data.in_channels` channels in and `data.out_channels` out.
`sam.models.samudra2` builds Samudra 2's ConvNeXt U-Net. An *emulator* wraps
the network with what turns one forward pass into a forecast: it zeroes land,
feeds each prediction back in as the next input, and converts forecasts to
physical units. To try your own architecture, replace `network`.
"""

API_MODEL_PY = """\
network = sam.models.samudra2(data)
emulator = sam.Emulator.for_data(network, data)

parameters = sum(p.numel() for p in network.parameters())
print(f"Samudra 2 network: {parameters / 1e6:.1f} M parameters")
"""

API_TRAIN_MD = """\
### 4. Train and validate

The trainer runs the training loop. The *objective*, `Rollout`, rolls the
emulator out over each batch and scores it with a loss, here the mean squared
error over ocean cells. The *curriculum* sets the rollout length and batch size
by epoch. *Callbacks* run alongside the loop: `Validation` scores the
validation split after each epoch, and `ProgressBar` shows the batches and the
losses.
"""

API_TRAIN_PY = """\
import torch

trainer = sam.Trainer(
    emulator,
    sam.objective.Rollout(sam.losses.mse),
    data,
    curriculum=sam.Curriculum.constant(length=1, batch_size=8),
    callbacks=[
        sam.callbacks.Validation(data, sam.losses.mse),
        sam.callbacks.ProgressBar(),
    ],
    device="cuda" if torch.cuda.is_available() else "cpu",
)
trainer.fit(epochs=1)
"""

API_FORECAST_MD = """\
## Checks

### 5. Forecast

`emulator.forecast` rolls the trained emulator forward from the start of the
validation split, reading the forcing from the data at each step. It returns
an `xarray.Dataset` in physical units, laid out like the source data, with land
as NaN. After one short epoch the forecast is rough, so expect large errors.
"""

API_FORECAST_PY = """\
import matplotlib.pyplot as plt

forecast = emulator.forecast(data, steps=6)
display(forecast)

fig, axes = plt.subplots(1, 2, figsize=(12, 3.5), constrained_layout=True)
forecast.thetao.isel(time=-1, lev=0).plot(ax=axes[0], cmap="RdYlBu_r")
axes[0].set_title("Surface temperature on day 30 (°C)")
forecast.zos.isel(time=-1).plot(ax=axes[1], cmap="RdBu_r")
axes[1].set_title("Sea-surface height on day 30 (m)")
plt.show()
"""

API_NEXT_MD = """\
## Next steps

- Train for more epochs and over more years, and raise the rollout length with
  `sam.Curriculum.from_stages(...)`.
- Swap in your own network: any module whose `forward(prognostic, forcing,
  grid)` takes `data.in_channels` channels and returns `data.out_channels`.
- Use Samudra 2's loss, `sam.losses.DynamicLoss`, which weights each channel so
  it contributes about equally.
- Write a callback: subclass `sam.Callback` and override `on_epoch_end`.
- Read the [Python quickstart](https://m2lines.github.io/Samudra/docs/getting-started/python-quickstart/)
  and the rest of the [Samudra documentation](https://m2lines.github.io/Samudra/docs/).

If a step fails, please open a GitHub issue and include the failing cell's
output.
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


def _colab_notebook(cells: list[nbf.NotebookNode]) -> nbf.NotebookNode:
    notebook = nbf.v4.new_notebook()
    notebook.cells = cells
    notebook.metadata = {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3",
        },
        "language_info": {"name": "python", "version": "3.12"},
        "colab": {"provenance": [], "gpuType": "T4"},
        "accelerator": "GPU",
    }
    nbf.validate(notebook)
    return notebook


def build_api_notebook() -> nbf.NotebookNode:
    """Build and validate the Python-API quickstart notebook in memory."""
    return _colab_notebook(
        [
            _markdown_cell(API_INTRO_MD, "intro"),
            _markdown_cell(SETUP_MD, "setup"),
            _code_cell(API_INSTALL_PY, "install-code"),
            _markdown_cell(API_DATA_MD, "data"),
            _code_cell(API_DATA_PY, "data-code"),
            _markdown_cell(API_MODEL_MD, "model"),
            _code_cell(API_MODEL_PY, "model-code"),
            _markdown_cell(API_TRAIN_MD, "train"),
            _code_cell(API_TRAIN_PY, "train-code"),
            _markdown_cell(API_FORECAST_MD, "forecast"),
            _code_cell(API_FORECAST_PY, "forecast-code"),
            _markdown_cell(API_NEXT_MD, "next"),
        ]
    )


def build_notebook() -> nbf.NotebookNode:
    """Build and validate the quickstart notebook in memory."""
    return _colab_notebook(
        [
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
            _markdown_cell(PREDICTION_MD, "prediction"),
            _code_cell(PREDICTION_PY, "prediction-code"),
            _markdown_cell(NEXT_MD, "next"),
        ]
    )


def main(*, check: bool = False) -> None:
    """Write the generated notebooks, or check that the committed copies are current."""
    for out, notebook in ((OUT, build_notebook()), (API_OUT, build_api_notebook())):
        name = out.relative_to(REPO)
        if check:
            if not out.exists() or nbf.read(out, as_version=4) != notebook:
                raise SystemExit(
                    f"{name} is stale; run "
                    "`uv run python scripts/build_quickstart_notebook.py`"
                )
            print(f"{name} is current")
            continue
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("w", encoding="utf-8") as output:
            nbf.write(notebook, output)
        print(f"Wrote {name}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check",
        action="store_true",
        help="fail if the checked-in notebook differs from the generated notebook",
    )
    main(check=parser.parse_args().check)
