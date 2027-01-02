# SPDX-FileCopyrightText: 2026 Samudra Authors
#
# SPDX-License-Identifier: Apache-2.0

"""Tests for the browser-based Colab quickstart."""

import subprocess
import sys
from pathlib import Path

import nbformat
import torch

import samudra as sam
from samudra.config import (
    IncrementsConfig,
    Om4DataSourceConfig,
    SamudraConfig,
    TrainConfig,
)
from samudra.utils.location import S3Location
from scripts.build_quickstart_notebook import (
    MODEL_PY,
    MY_MODEL_ARGS,
    render_quickstart_yaml,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_quickstart_notebook_is_valid_and_current():
    notebook = nbformat.read(
        REPO_ROOT / "notebooks" / "samudra-quickstart.ipynb", as_version=4
    )
    nbformat.validate(notebook)
    subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "build_quickstart_notebook.py"),
            "--check",
        ],
        check=True,
    )


def test_quickstart_python_cells_compile():
    notebook = nbformat.read(
        REPO_ROOT / "notebooks" / "samudra-quickstart.ipynb", as_version=4
    )

    for cell in notebook.cells:
        if cell.cell_type != "code" or cell.id in {
            "install-code",
            "config-yaml",
        }:
            continue
        compile(cell.source, f"notebooks/samudra-quickstart.ipynb:{cell.id}", "exec")


def test_quickstart_yaml_config_validates(tmp_path):
    config_path = tmp_path / "train.yaml"
    quickstart_yaml = render_quickstart_yaml()
    assert "static_data_vars:" not in quickstart_yaml
    assert "corrector:" not in quickstart_yaml
    config_path.write_text(quickstart_yaml)
    cfg = TrainConfig.from_yaml_and_cli([str(config_path)])

    assert cfg.experiment.name == "samudra_quickstart"
    assert cfg.epochs == 1
    assert cfg.batch_size == 8
    assert cfg.backend == "cuda"
    assert cfg.validation_score == "one_step_rmse"
    assert isinstance(cfg.model, SamudraConfig)
    assert cfg.model.target == IncrementsConfig(scale="increment_rms")
    assert cfg.model.unet.dilation == [1, 2, 4, 8]
    assert cfg.model.unet.ch_width == [280, 380, 480, 520]
    assert cfg.data.input_steps == 1
    assert cfg.data.output_steps == 1
    assert isinstance(cfg.data.sources[0], Om4DataSourceConfig)
    assert cfg.data.sources[0].prognostic_vars_key == "thermo_dynamic_5"
    data_location = cfg.data.sources[0].data_location
    assert isinstance(data_location, S3Location)
    assert data_location.anon is True


def test_the_notebook_s_own_model_builds_from_the_quickstart_yaml(tmp_path):
    config_path = tmp_path / "train.yaml"
    config_path.write_text(render_quickstart_yaml())
    with sam.registry.isolated():
        # An earlier cell imports samudra as sam.
        exec(MODEL_PY, {"__name__": "quickstart_model", "sam": sam})
        samudra_2 = TrainConfig.from_yaml_and_cli([str(config_path)])
        cfg = TrainConfig.from_yaml_and_cli([str(config_path), *MY_MODEL_ARGS])

    assert cfg.model.type == "tiny_conv"
    # Compared on the same forecasts, both models predict the same target.
    assert cfg.model.target == samudra_2.model.target
    assert cfg.experiment.name != samudra_2.experiment.name
    # The network it builds maps the spec's inputs to its outputs.
    spec = sam.NetworkSpec(
        history_channels=3,
        forcing_channels=2,
        out_channels=3,
        input_steps=1,
        output_steps=1,
        grid_shapes=((4, 8),),
        grid_type="gaussian",
    )
    network = cfg.model.build_network(spec)
    output = network(torch.zeros(1, 3, 4, 8), torch.zeros(1, 2, 4, 8), None)
    assert output.shape == (1, 3, 4, 8)
