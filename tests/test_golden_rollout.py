# SPDX-FileCopyrightText: 2026 Samudra Authors
#
# SPDX-License-Identifier: Apache-2.0

"""Golden tests: the rollouts a model trains, validates and evaluates with.

The library refactor (docs/design/library-rfc.md) moves the training and inference
rollouts, and the residual head, out of `BaseModel`. These tests pin all of them
to a verbatim copy of the code as it was (`tests/reference/rollout_v0.py`), run in
the same process on the same weights and data, so they hold on any platform:

- training: the loss and every parameter gradient of a multi-step rollout;
- validation: the one-step loss, in eval mode;
- inference: the predictions, targets and final state of a chunked rollout.

The reference shares only the network's one-step function with the code under
test. When the refactor moves these loops, the `production_*` functions below
move to the new API (emulator and objective); the reference side stays as it is.
"""

import copy
import dataclasses
from functools import partial
from typing import Any

import numpy as np
import pytest
import torch
import xarray as xr

from samudra.config import SamudraConfig, SamudraMiniConfig, SamudraMultiConfig
from samudra.datasets import InferenceDataset, ModelBatch
from samudra.emulator import Emulator
from samudra.objective import Rollout
from samudra.stepper import validate_batch
from samudra.utils.ctx import BatchGrid
from samudra.utils.data import CanonicalSource, ChannelStatistics
from samudra.utils.loss import loss_fn_from_metric
from tests.conftest import TEST_DATA_LAYOUT, canonicalize_mock_om4
from tests.reference.rollout_v0 import ReferenceRollout

GRID = (16, 32)
COARSE_GRID = (8, 16)
TIME_STEPS = 24
N_PROG = len(TEST_DATA_LAYOUT.prognostic_var_names)
N_BOUND = len(TEST_DATA_LAYOUT.boundary_var_names)


@dataclasses.dataclass(frozen=True)
class Case:
    model: str
    input_steps: int = 1
    output_steps: int = 1
    residual: str | None = None  # None, "none" (unscaled) or "increment_rms"
    gradient_detach_interval: int = 0
    bfloat16: bool = False

    def __str__(self) -> str:
        parts = [self.model, f"in{self.input_steps}out{self.output_steps}"]
        if self.residual:
            parts.append(f"residual-{self.residual}")
        if self.gradient_detach_interval:
            parts.append(f"detach{self.gradient_detach_interval}")
        if self.bfloat16:
            parts.append("bf16")
        return "-".join(parts)


CASES = [
    Case("samudra"),
    Case(
        "samudra",
        input_steps=2,
        output_steps=2,
        residual="none",
        gradient_detach_interval=2,
    ),
    Case("samudra", input_steps=2, residual="none", bfloat16=True),
    Case("samudra", input_steps=2, output_steps=2, residual="increment_rms"),
    Case("samudra_mini"),
    # Built for two grids and run on one, as samudra-multi trains: each batch comes
    # from one resolution.
    Case("samudra_multi", bfloat16=True),
]
ROLLOUT_STEPS = 3


def resolution(grid: tuple[int, int]) -> tuple[torch.Tensor, torch.Tensor]:
    lat, lon = grid
    return (
        torch.linspace(-80, 80, lat, dtype=torch.float64),
        torch.linspace(0, 360, lon + 1, dtype=torch.float64)[:-1],
    )


@pytest.fixture(scope="module")
def source() -> CanonicalSource:
    """A small canonical OM4-like source: smooth random fields with some land."""
    rng = np.random.default_rng(0)
    n_lat, n_lon = GRID
    levels = len(TEST_DATA_LAYOUT.depth_levels)
    t = np.arange(TIME_STEPS)[:, None, None]
    lat = np.linspace(-1, 1, n_lat)[None, :, None]
    lon = np.linspace(0, 2 * np.pi, n_lon, endpoint=False)[None, None, :]

    def field(phase: float) -> np.ndarray:
        noise = 0.1 * rng.standard_normal((TIME_STEPS, n_lat, n_lon))
        return np.sin(lon + phase + 0.3 * t) * np.cos(lat) + noise

    wet = rng.random((levels, n_lat, n_lon)) > 0.2
    lat_values, lon_values = resolution(GRID)
    data = xr.Dataset(
        {
            **{
                f"thetao_{lev}": (["time", "lat", "lon"], 10 + field(lev))
                for lev in range(levels)
            },
            "hfds": (["time", "lat", "lon"], 50 * field(1.0)),
            "wetmask": (
                ["time", "lev", "lat", "lon"],
                np.broadcast_to(wet, (TIME_STEPS, levels, n_lat, n_lon)).astype(float),
            ),
        },
        coords={
            "time": np.arange(TIME_STEPS),
            "lev": list(TEST_DATA_LAYOUT.depth_levels),
            "lat": lat_values.numpy(),
            "lon": lon_values.numpy(),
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


def build_model(case: Case) -> Emulator:
    common: dict[str, Any] = {
        "gradient_detach_interval": case.gradient_detach_interval,
        "residual": None if case.residual is None else {"scale": case.residual},
        "use_bfloat16": case.bfloat16,
    }
    perceiver = {"depth": 1, "latent_dim": 8, "num_latents": 8}
    cfg: SamudraConfig | SamudraMiniConfig | SamudraMultiConfig
    match case.model:
        case "samudra":
            cfg = SamudraConfig.model_validate(
                {
                    "unet": {
                        "ch_width": [4, 8],
                        "dilation": [1, 2],
                        "n_layers": [1, 1],
                    },
                    **common,
                }
            )
        case "samudra_mini":
            cfg = SamudraMiniConfig.model_validate(
                {
                    "embedding_dim": 8,
                    "queries_dim": 8,
                    "coordinate_embedding_dim": 8,
                    "perceiver_implementation": "naive",
                    "perceiver": perceiver,
                    **common,
                }
            )
        case "samudra_multi":
            cfg = SamudraMultiConfig.model_validate(
                {
                    "embedding_dim": 4,
                    "patch_extent": [40.0, 40.0],
                    "perceiver_implementation": "naive",
                    "encoder": {"perceiver": perceiver},
                    "decoder": {
                        "perceiver": perceiver,
                        "queries_dim": 8,
                        "window_patches": None,
                        "context_patches": None,
                    },
                    "processor": {
                        "ch_width": [4, 4],
                        "dilation": [1, 2],
                        "n_layers": [1, 1],
                    },
                    **common,
                }
            )
    # Unequal increment RMS per variable, so a head that ignores or misplaces
    # its scale changes the numbers.
    statistics = ChannelStatistics(
        mean=np.zeros(N_PROG),
        std=np.full(N_PROG, 2.0),
        increment_rms=np.linspace(0.5, 3.0, N_PROG),
    )
    torch.manual_seed(0)
    return cfg.build(
        prog_channels=case.input_steps * N_PROG,
        boundary_channels=case.input_steps * N_BOUND,
        out_channels=case.output_steps * N_PROG,
        input_steps=case.input_steps,
        grid_sizes=[GRID, COARSE_GRID] if case.model == "samudra_multi" else [GRID],
        statistics=statistics,
    )


def training_batch(case: Case, steps: int | None = None) -> ModelBatch:
    generator = torch.Generator().manual_seed(1)
    mask = torch.rand(case.output_steps * N_PROG, *GRID, generator=generator) > 0.2
    ctx = BatchGrid(mask, resolution(GRID), resolution(GRID))
    batch = ModelBatch(ctx)
    for _ in range(ROLLOUT_STEPS if steps is None else steps):
        batch.append(
            torch.randn(2, case.input_steps * N_PROG, *GRID, generator=generator),
            torch.randn(2, case.input_steps * N_BOUND, *GRID, generator=generator),
            torch.randn(2, case.output_steps * N_PROG, *GRID, generator=generator),
        )
    return batch


def gradients(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    return {
        name: p.grad.clone()
        for name, p in model.named_parameters()
        if p.grad is not None
    }


def assert_close_by_name(got: dict, want: dict) -> None:
    assert got.keys() == want.keys()
    for name, value in got.items():

        def prefixed(message: str, name: str = name) -> str:
            return f"{name}: {message}"

        torch.testing.assert_close(value, want[name], msg=prefixed)


def production_training_loss(model, batch, loss_fn, detach_every) -> torch.Tensor:
    return Rollout(loss_fn, detach_every=detach_every).loss(model, batch).loss


def production_validation_loss(model, batch, loss_fn) -> torch.Tensor:
    return validate_batch(model, batch, loss_fn).loss_per_channel


@pytest.mark.parametrize("case", CASES, ids=str)
def test_training_rollout_matches_reference(case: Case):
    model = build_model(case).train()
    batch = training_batch(case)
    loss_fn = loss_fn_from_metric("mse")

    production = copy.deepcopy(model)
    loss = production_training_loss(
        production, batch, loss_fn, case.gradient_detach_interval
    )
    loss.backward()

    reference = copy.deepcopy(model)
    loss_per_channel = ReferenceRollout.of(
        reference, detach_every=case.gradient_detach_interval
    ).forward(batch, loss_fn=partial(loss_fn, ctx=batch.ctx))
    assert isinstance(loss_per_channel, torch.Tensor)
    reference_loss = torch.mean(loss_per_channel)
    reference_loss.backward()

    torch.testing.assert_close(loss, reference_loss)
    reference_grads = gradients(reference)
    assert reference_grads, "the rollout produced no gradients"
    assert_close_by_name(gradients(production), reference_grads)


@pytest.mark.parametrize("case", CASES, ids=str)
def test_validation_step_matches_reference(case: Case):
    model = build_model(case).eval()
    batch = training_batch(case, steps=1)
    loss_fn = loss_fn_from_metric("mse")
    prognostic, label = batch[0].prognostic, batch[0].label

    with torch.no_grad():
        loss_per_channel = production_validation_loss(model, batch, loss_fn)
        reference = ReferenceRollout.of(model)
        prediction = reference.forward(batch)[0]
        reference_loss = loss_fn(
            *reference.loss_coordinates(prognostic, prediction, label), batch.ctx
        )

    torch.testing.assert_close(loss_per_channel, reference_loss)


@pytest.mark.parametrize("case", CASES, ids=str)
def test_inference_rollout_matches_reference(case: Case, source: CanonicalSource):
    model = build_model(case).eval()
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

    def rollout(run, carry):
        state = dataset.initial_prognostic
        outputs = []
        with torch.no_grad():
            for start, steps in chunks:
                output = run(
                    dataset,
                    state,
                    steps_completed=start,
                    num_steps=steps,
                    epoch=0,
                )
                state = carry(output)
                outputs.append(output)
        return outputs

    # Production continues a chunk from the previous chunk's rollout state; the
    # reference, from its final input history.
    production = rollout(model._inference, lambda output: output.final_state)
    reference = rollout(
        ReferenceRollout.of(model).inference,
        lambda output: output.final_prognostic.clone(),
    )

    for got, want in zip(production, reference, strict=True):
        torch.testing.assert_close(got.prediction, want.prediction)
        torch.testing.assert_close(got.target, want.target)
        torch.testing.assert_close(got.final_prognostic, want.final_prognostic)
        np.testing.assert_array_equal(got.time.values, want.time.values)
