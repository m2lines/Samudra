# SPDX-FileCopyrightText: 2026 Samudra Authors
#
# SPDX-License-Identifier: Apache-2.0

"""The Python quickstarts' code, run as written on local fixture data."""

import functools
import re
import subprocess
import sys
from pathlib import Path

import matplotlib
import nbformat
import pytest

import samudra as sam
from samudra.utils.multiton import MultitonScope
from tests.conftest import cache_dir

REPO = Path(__file__).parents[1]
DOCS_PAGE = REPO / "docs/getting-started/python-quickstart.md"
NOTEBOOK = REPO / "notebooks/samudra-python-quickstart.ipynb"


def _docs_page_code() -> str:
    match = re.search(r"```python\n(.*?)```", DOCS_PAGE.read_text(), re.DOTALL)
    assert match is not None, "the quickstart page has no Python example"
    return match.group(1)


def _notebook_code() -> str:
    # Everything but the pip install, which needs Colab's shell magic.
    cells = nbformat.read(NOTEBOOK, as_version=4).cells
    return "\n".join(
        cell.source
        for cell in cells
        if cell.cell_type == "code" and cell.get("id") != "install-code"
    )


@pytest.mark.parametrize("data_source", ["mock-om4"], indirect=True)
@pytest.mark.parametrize(
    "code", [_docs_page_code, _notebook_code], ids=["docs-page", "notebook"]
)
def test_quickstart_trains_and_forecasts(data_source, code, pytestconfig, monkeypatch):
    # Only where the data comes from and how wide the network is change: the
    # fixture store stands in for the public 2° data, over its own dates.
    root = cache_dir(pytestconfig) / data_source.name
    om4 = functools.partial(
        sam.data.om4,
        location=root / "data.zarr",
        means=root / "means.nc",
        stds=root / "stds.nc",
    )
    fixture_dates = {
        "train": ("1975-08-15", "1975-10-20"),
        "val": ("1975-10-25", "1975-12-25"),
    }
    monkeypatch.setattr(
        sam.data,
        "om4",
        lambda dataset, **kwargs: om4(dataset, **kwargs | fixture_dates),
    )
    samudra2 = sam.models.samudra2
    monkeypatch.setattr(
        sam.models,
        "samudra2",
        lambda data: samudra2(
            data,
            checkpointing=None,
            unet={"ch_width": [8, 16], "dilation": [1, 2], "n_layers": [1, 1]},
        ),
    )
    matplotlib.use("Agg")
    namespace: dict = {"display": print}

    with MultitonScope():
        exec(compile(code(), "quickstart", "exec"), namespace)

    forecast = namespace["forecast"]
    assert forecast.sizes["time"] == 6
    assert set(forecast.data_vars) == {"thetao", "so", "uo", "vo", "zos"}
    assert namespace["trainer"].epochs == 1


def test_import_samudra_does_not_load_torch():
    # The CLI imports samudra first; its names load on use.
    code = "import sys, samudra; assert 'torch' not in sys.modules, 'torch loaded'"
    subprocess.run([sys.executable, "-c", code], check=True)
