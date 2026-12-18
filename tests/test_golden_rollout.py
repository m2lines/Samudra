# SPDX-FileCopyrightText: 2026 Samudra Authors
#
# SPDX-License-Identifier: Apache-2.0

"""Golden tests: the rollouts a model trains and evaluates with must not change.

The library refactor (docs/design/library-rfc.md) moves the training and inference
rollouts out of `BaseModel`. These tests pin both to a verbatim copy of the code
as it was (`tests/reference/rollout_v0.py`), run in the same process on the same
weights and data, so they hold on any platform:

- training: the loss and every parameter gradient of a multi-step rollout;
- inference: the predictions, targets and final state of a chunked rollout.

When the refactor moves these loops, the production side of each test moves to the
new API (emulator and objective), and the reference side keeps calling the copy.
"""

import copy
import dataclasses
from functools import partial
from typing import Any

import numpy as np
import pytest
import torch
import xarray as xr

from samudra.config import SamudraConfig, SamudraMiniConfig, UNetBackboneConfig
from samudra.datasets import InferenceDataset, ModelBatch
from samudra.models.base import BaseModel
from samudra.stepper import train_batch
from samudra.utils.ctx import BatchGrid
from samudra.utils.data import CanonicalSource
from samudra.utils.loss import loss_fn_from_metric
from tests.conftest import TEST_DATA_LAYOUT, canonicalize_mock_om4
from tests.reference.rollout_v0 import ReferenceRollout

LAT, LON = 8, 16
TIME_STEPS = 24
ROLLOUT_STEPS = 3


@dataclasses.dataclass(frozen=True)
class Case:
    model: str
    residual: bool
    gradient_detach_interval: int
    input_steps: int
    output_steps: int

    def __str__(self) -> str:
        return (
            f"{self.model}-residual{int(self.residual)}"
            f"-detach{self.gradient_detach_interval}"
            f"-in{self.input_steps}out{self.output_steps}"
        )


CASES = [
    Case(
        "samudra",
        residual=False,
        gradient_detach_interval=0,
        input_steps=1,
        output_steps=1,
    ),
    Case(
        "samudra",
        residual=True,
        gradient_detach_interval=2,
        input_steps=2,
        output_steps=2,
    ),
    Case(
        "samudra",
        residual=True,
        gradient_detach_interval=0,
        input_steps=2,
        output_steps=1,
    ),
    Case(
        "samudra_mini",
        residual=False,
        gradient_detach_interval=0,
        input_steps=1,
        output_steps=1,
    ),
]


@pytest.fixture(scope="module")
def source() -> CanonicalSource:
    """A small canonical OM4-like source: smooth random fields with some land."""
    rng = np.random.default_rng(0)
    levels = len(TEST_DATA_LAYOUT.depth_levels)
    t = np.arange(TIME_STEPS)[:, None, None]
    lat = np.linspace(-1, 1, LAT)[None, :, None]
    lon = np.linspace(0, 2 * np.pi, LON, endpoint=False)[None, None, :]

    def field(phase: float) -> np.ndarray:
        noise = 0.1 * rng.standard_normal((TIME_STEPS, LAT, LON))
        return np.sin(lon + phase + 0.3 * t) * np.cos(lat) + noise

    wet = rng.random((levels, LAT, LON)) > 0.2
    data = xr.Dataset(
        {
            **{
                f"thetao_{lev}": (["time", "lat", "lon"], 10 + field(lev))
                for lev in range(levels)
            },
            "hfds": (["time", "lat", "lon"], 50 * field(1.0)),
            "wetmask": (
                ["time", "lev", "lat", "lon"],
                np.broadcast_to(wet, (TIME_STEPS, levels, LAT, LON)).astype(float),
            ),
        },
        coords={
            "time": np.arange(TIME_STEPS),
            "lev": list(TEST_DATA_LAYOUT.depth_levels),
            "lat": np.linspace(-80, 80, LAT),
            "lon": np.linspace(0, 360, LON, endpoint=False),
        },
    )
    means, stds = data.mean(), data.std()
    data, means, stds = canonicalize_mock_om4(data, means, stds)
    return CanonicalSource.from_datasets(
        data,
        means,
        stds,
        data_layout=TEST_DATA_LAYOUT,
        name="golden",
        prognostic_var_names=TEST_DATA_LAYOUT.prognostic_var_names,
        boundary_var_names=TEST_DATA_LAYOUT.boundary_var_names,
    )


def build_model(case: Case, source: CanonicalSource) -> BaseModel:
    n_prog = len(TEST_DATA_LAYOUT.prognostic_var_names)
    n_bound = len(TEST_DATA_LAYOUT.boundary_var_names)
    common: dict[str, Any] = {
        "gradient_detach_interval": case.gradient_detach_interval,
        "residual": True if case.residual else None,
    }
    if case.model == "samudra":
        cfg: SamudraConfig | SamudraMiniConfig = SamudraConfig(
            unet=UNetBackboneConfig(ch_width=[4, 8], dilation=[1, 2], n_layers=[1, 1]),
            **common,
        )
    else:
        cfg = SamudraMiniConfig.model_validate(
            {
                "embedding_dim": 8,
                "queries_dim": 8,
                "coordinate_embedding_dim": 8,
                "perceiver_implementation": "naive",
                "perceiver": {"depth": 1, "latent_dim": 8, "num_latents": 8},
                **common,
            }
        )
    torch.manual_seed(0)
    return cfg.build(
        prog_channels=case.input_steps * n_prog,
        boundary_channels=case.input_steps * n_bound,
        out_channels=case.output_steps * n_prog,
        input_steps=case.input_steps,
        grid_sizes=[source.grid_size],
        statistics=source.statistics(TEST_DATA_LAYOUT.prognostic_var_names),
    )


def training_batch(case: Case, source: CanonicalSource) -> ModelBatch:
    n_prog = len(TEST_DATA_LAYOUT.prognostic_var_names)
    n_bound = len(TEST_DATA_LAYOUT.boundary_var_names)
    mask = source.masks.prognostic_for_steps(case.output_steps)
    batch = ModelBatch(BatchGrid(mask, source.resolution, source.resolution))
    generator = torch.Generator().manual_seed(1)
    for _ in range(ROLLOUT_STEPS):
        batch.append(
            torch.randn(2, case.input_steps * n_prog, LAT, LON, generator=generator),
            torch.randn(2, case.input_steps * n_bound, LAT, LON, generator=generator),
            torch.randn(2, case.output_steps * n_prog, LAT, LON, generator=generator),
        )
    return batch


def gradients(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    return {
        name: p.grad.clone()
        for name, p in model.named_parameters()
        if p.grad is not None
    }


@pytest.mark.parametrize("case", CASES, ids=str)
def test_training_rollout_matches_reference(case: Case, source: CanonicalSource):
    model = build_model(case, source).train()
    batch = training_batch(case, source)
    loss_fn = loss_fn_from_metric("mse")

    production = copy.deepcopy(model)
    output = train_batch(production, batch, loss_fn)
    output.loss.backward()

    reference = copy.deepcopy(model)
    loss_per_channel = ReferenceRollout(reference).forward(
        batch, loss_fn=partial(loss_fn, ctx=batch.ctx)
    )
    assert isinstance(loss_per_channel, torch.Tensor)
    reference_loss = torch.mean(loss_per_channel)
    reference_loss.backward()

    torch.testing.assert_close(output.loss, reference_loss, rtol=1e-6, atol=1e-7)
    torch.testing.assert_close(output.loss_per_channel, loss_per_channel)
    production_grads, reference_grads = gradients(production), gradients(reference)
    assert production_grads.keys() == reference_grads.keys()
    assert production_grads, "the rollout produced no gradients"
    for name, grad in production_grads.items():
        torch.testing.assert_close(
            grad, reference_grads[name], rtol=1e-5, atol=1e-7, msg=name
        )


@pytest.mark.parametrize("case", CASES, ids=str)
def test_inference_rollout_matches_reference(case: Case, source: CanonicalSource):
    model = build_model(case, source).eval()
    dataset = InferenceDataset(
        source,
        TEST_DATA_LAYOUT.prognostic_var_names,
        TEST_DATA_LAYOUT.boundary_var_names,
        input_steps=case.input_steps,
        output_steps=case.output_steps,
        normalize_before_mask=True,
        masked_fill_value=0.0,
        long_rollout=True,
    )
    # Two chunks, as `run_rollout` steps a long rollout: the second continues from
    # the first's final state.
    chunks = [(0, 3), (3, 2)]

    def rollout(run):
        state = dataset.initial_prognostic
        outputs = []
        with torch.no_grad():
            for start, steps in chunks:
                output = run(
                    dataset,
                    initial_prognostic=state,
                    steps_completed=start,
                    num_steps=steps,
                    epoch=0,
                )
                state = output.final_prognostic.clone()
                outputs.append(output)
        return outputs

    production = rollout(model.inference)
    reference = rollout(ReferenceRollout(model).inference)

    for got, want in zip(production, reference, strict=True):
        torch.testing.assert_close(got.prediction, want.prediction)
        torch.testing.assert_close(got.target, want.target)
        torch.testing.assert_close(got.final_prognostic, want.final_prognostic)
        np.testing.assert_array_equal(got.time.values, want.time.values)
