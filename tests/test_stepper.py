# SPDX-FileCopyrightText: 2026 Samudra Authors
#
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pytest
import torch
import xarray as xr

from samudra.datasets import InferenceDataset, ModelBatch
from samudra.models.base import BaseModel
from samudra.models.residual import ResidualHead
from samudra.stepper import _get_rollout_step_chunks, validate_batch
from samudra.utils.ctx import BatchGrid
from samudra.utils.data import BatchPreprocessor, CanonicalSource
from samudra.utils.multiton import MultitonScope
from tests.conftest import TEST_DATA_LAYOUT, canonicalize_mock_om4


@pytest.fixture
def inf_data_init(hist: int):
    with MultitonScope():
        levels = 19
        lats = 1
        lons = 1
        total_time_steps = 100

        data_layout = TEST_DATA_LAYOUT

        # Even thetao, odd hfds for every time step
        # Ex, timestep 0: thetao = 0, hfds = 1
        # Ex, timestep 1: thetao = 2, hfds = 3
        # Ex, timestep 2: thetao = 4, hfds = 5
        # ...
        data = xr.Dataset(
            {
                **{
                    f"thetao_{lev}": (
                        ["time", "lat", "lon"],
                        np.tile(
                            np.arange(total_time_steps)[:, None, None] * 2,
                            (1, lats, lons),
                        ),
                    )
                    for lev in range(levels)
                },
                "hfds": (
                    ["time", "lat", "lon"],
                    np.tile(
                        np.arange(total_time_steps)[:, None, None] * 2 + 1,
                        (1, lats, lons),
                    ),
                ),
                "wetmask": (
                    ["time", "lev", "lat", "lon"],
                    np.ones((total_time_steps, levels, lats, lons)),
                ),
            },
            coords={
                "time": np.arange(total_time_steps),
                "lev": list(TEST_DATA_LAYOUT.depth_levels),
                "lat": np.arange(lats),
                "lon": np.arange(lons),
            },
        )
        data_mean: xr.Dataset = data.mean() * 0.0
        data_std: xr.Dataset = data.std() * 0.0 + 1.0
        data, data_mean, data_std = canonicalize_mock_om4(data, data_mean, data_std)
        val = CanonicalSource.from_datasets(
            data,
            data_mean,
            data_std,
            data_layout=TEST_DATA_LAYOUT,
            name="test-data",
            prognostic_var_names=data_layout.prognostic_var_names,
            boundary_var_names=data_layout.boundary_var_names,
        )

        _ = BatchPreprocessor(
            val,
            prognostic_var_names=data_layout.prognostic_var_names,
            boundary_var_names=data_layout.boundary_var_names,
        )
        input_steps = hist + 1
        inference_dataset = InferenceDataset(
            val,
            data_layout.prognostic_var_names,
            data_layout.boundary_var_names,
            input_steps=input_steps,
            output_steps=input_steps,
            normalize_before_mask=True,
            masked_fill_value=0.0,
            long_rollout=True,
        )

        yield inference_dataset, val.masks.prognostic_for_steps(input_steps)


class MockModel(BaseModel):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

    def forward_once(
        self,
        prognostic: torch.Tensor,
        boundary: torch.Tensor,
        ctx: BatchGrid,
    ):
        # Exercises the two streams independently: scale prog, add the last
        # boundary channel.
        return prognostic * 10.0 + boundary[:, -1]


class ConstantResidualModel(BaseModel):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

    def forward_once(self, prognostic, boundary, ctx: BatchGrid):
        return torch.ones_like(prognostic)


class ConstantOneStepResidualModel(BaseModel):
    def forward_once(self, prognostic, boundary, ctx: BatchGrid):
        return torch.ones(
            prognostic.shape[0],
            self.out_channels,
            *prognostic.shape[-2:],
            device=prognostic.device,
        )


@pytest.fixture
def two_input_one_output_dataset(inf_data_init):
    legacy, _ = inf_data_init
    return InferenceDataset(
        source=legacy._source,
        prognostic_var_names=legacy.prognostic_var_names,
        boundary_var_names=legacy.boundary_var_names,
        input_steps=2,
        output_steps=1,
        normalize_before_mask=True,
        masked_fill_value=0.0,
        long_rollout=True,
    )


def test_validate_batch_uses_absolute_predictions_for_residual_models():
    wet = torch.ones((1, 1, 1, 1), dtype=torch.bool)
    grid = torch.zeros(1)
    ctx = BatchGrid(wet, (grid, grid), (grid, grid))
    batch = ModelBatch(ctx)
    prog_input = torch.tensor([[[[10.0]]]])
    boundary_input = torch.tensor([[[[5.0]]]])
    label = torch.tensor([[[[11.0]]]])
    batch.append(prog_input, boundary_input, label)

    model = ConstantResidualModel(
        in_channels=2,
        out_channels=1,
        input_steps=1,
        residual=ResidualHead(scale=torch.ones(1), output_steps=1),
        last_kernel_size=3,
        pad="circular",
        gradient_detach_interval=0,
    )

    output = validate_batch(
        model,
        batch,
        lambda pred, target, ctx: ((pred - target) ** 2).mean(dim=(0, 2, 3)),
    )

    assert torch.equal(
        output.input_data, torch.cat((prog_input, boundary_input), dim=1)
    )
    assert torch.equal(output.target_data, label)
    assert torch.equal(output.gen_data, label)
    assert torch.equal(output.loss_per_channel, torch.zeros(1))
    assert output.loss.item() == 0.0


@pytest.mark.parametrize("hist", [1])
def test_two_input_one_output_dataset_advances_one_timestep(
    two_input_one_output_dataset, hist
):
    assert hist == 1
    dataset = two_input_one_output_dataset
    prognostic, boundary, target = dataset[0]
    assert prognostic.flatten().tolist() == [0.0, 2.0]
    assert boundary.flatten().tolist() == [1.0, 3.0]
    assert target.flatten().tolist() == [4.0]

    next_prognostic, _, next_target = dataset[1]
    assert next_prognostic.flatten().tolist() == [2.0, 4.0]
    assert next_target.flatten().tolist() == [6.0]


@pytest.mark.parametrize("hist", [1])
def test_two_input_one_output_residual_rollout_anchors_latest_state(
    two_input_one_output_dataset, hist
):
    assert hist == 1
    dataset = two_input_one_output_dataset
    model = ConstantOneStepResidualModel(
        in_channels=3,
        out_channels=1,
        input_steps=2,
        residual=ResidualHead(scale=torch.ones(1), output_steps=1),
        last_kernel_size=3,
        pad="circular",
        gradient_detach_interval=0,
    )

    output = model.inference(
        dataset,
        dataset.initial_prognostic,
        num_steps=3,
        epoch=0,
    )

    # Starting from [0, 2], each one-step residual is anchored to the latest
    # state and the history shifts: [0,2] -> [2,3] -> [3,4] -> [4,5].
    assert output.prediction.flatten().tolist() == [3.0, 4.0, 5.0]
    assert output.final_prognostic.flatten().tolist() == [4.0, 5.0]
    assert output.target.flatten().tolist() == [4.0, 6.0, 8.0]
    assert output.time.values.tolist() == [2, 3, 4]


def test_two_input_one_output_training_shifts_predicted_history():
    grid = torch.zeros(1)
    ctx = BatchGrid(
        torch.ones((1, 1, 1), dtype=torch.bool),
        (grid, grid),
        (grid, grid),
    )
    batch = ModelBatch(ctx)
    for label in (3.0, 4.0):
        batch.append(
            torch.tensor([[[[0.0]], [[2.0]]]]),
            torch.zeros((1, 2, 1, 1)),
            torch.tensor([[[[label]]]]),
        )
    model = ConstantOneStepResidualModel(
        in_channels=4,
        out_channels=1,
        input_steps=2,
        residual=ResidualHead(scale=torch.ones(1), output_steps=1),
        last_kernel_size=3,
        pad="circular",
        gradient_detach_interval=0,
    )

    outputs = model(batch)

    assert isinstance(outputs, list)
    assert [output.item() for output in outputs] == [3.0, 4.0]


def test_get_rollout_step_chunks_splits_by_forward_window():
    assert _get_rollout_step_chunks(total_steps=10, num_model_steps_forward=4) == [
        4,
        4,
        2,
    ]


def test_get_rollout_step_chunks_respects_horizon_boundaries():
    assert _get_rollout_step_chunks(
        total_steps=10,
        num_model_steps_forward=4,
        boundaries=(3, 8),
    ) == [3, 4, 1, 2]


# These tests will fail with OHC PR
@pytest.mark.parametrize("hist", [0, 1, 2, 3, 4])
def test_inference_dataset(inf_data_init, hist):
    inference_dataset, _ = inf_data_init
    num_input_channels = (hist + 1) * 2  # (hist + 1) * (thetao + hfds)
    num_prognostic_channels = hist + 1  # (hist + 1) * thetao

    prog_0, boundary_0, target_0 = inference_dataset[0]
    input_0 = torch.cat((prog_0, boundary_0), dim=1)

    # Index 0 test
    # For hist = 0, input is [0, 1]
    # For hist = 1, input is [0, 2, 1, 3]
    assert input_0.shape == (1, num_input_channels, 1, 1)
    expected_input = torch.tensor(
        [2 * i for i in range(hist + 1)] + [2 * i + 1 for i in range(hist + 1)],
        device=input_0.device,
    )
    assert torch.equal(input_0.flatten(), expected_input)

    # For hist = 0, target is [2]
    # For hist = 1, target is [4, 6]
    assert target_0.shape == (1, num_prognostic_channels, 1, 1)
    expected_target = torch.tensor(
        [2 * i for i in range(hist + 1, (hist + 1) * 2)], device=target_0.device
    )
    assert torch.equal(target_0.flatten(), expected_target)

    # Loop test
    for cur_step in range(1, len(inference_dataset)):
        base_step = cur_step * (hist + 1)
        prog_cur, boundary_cur, target_cur = inference_dataset[cur_step]
        input_cur = torch.cat((prog_cur, boundary_cur), dim=1)
        assert input_cur.shape == (1, num_input_channels, 1, 1)
        expected_input = torch.tensor(
            [2 * i for i in range(base_step, base_step + hist + 1)]
            + [2 * i + 1 for i in range(base_step, base_step + hist + 1)],
            device=input_0.device,
        )
        assert torch.equal(input_cur.flatten(), expected_input)

        assert target_cur.shape == (1, num_prognostic_channels, 1, 1)
        expected_target = torch.tensor(
            [2 * i for i in range(base_step + hist + 1, base_step + 2 * (hist + 1))],
            device=target_0.device,
        )
        assert torch.equal(target_cur.flatten(), expected_target)


@pytest.mark.parametrize("hist", [0, 1, 2, 3, 4])
@pytest.mark.parametrize("num_steps", [1, 2, 3])
def test_inference_rollout(inf_data_init, hist, num_steps):
    inference_dataset, wet = inf_data_init
    model = MockModel(
        in_channels=1,
        out_channels=inference_dataset.num_prognostic_channels,
        input_steps=hist + 1,
        last_kernel_size=3,
        pad="circular",
        gradient_detach_interval=0,
    )

    model.eval()
    initial_prognostic = inference_dataset.initial_prognostic
    inference_output = model.inference(
        inference_dataset, initial_prognostic, num_steps=num_steps, epoch=0
    )
    prediction = inference_output.prediction
    target = inference_output.target

    assert prediction.shape == target.shape

    # Test if we are extracting the correct targets
    # For hist = 0, target is [2, 4, 6]
    # For hist = 1, target is [4, 6, 8, 10, 12, 14]
    expected_target = torch.tensor(
        [2 * i for i in range(hist + 1, hist + 1 + num_steps * (hist + 1))],
        device=target.device,
    )
    assert torch.equal(target.flatten(), expected_target)

    # Test if we are extracting the correct boundary values
    # The model returns the boundary condition at the latest step for each step
    # For hist = 0, prediction is [0*10+1=1, 1*10+3=13, 13*10+5=135]
    # For hist = 1, prediction is [0*10+3=3, 2*10+3=23, 3*10+7=37, 23*10+7=237, ...]
    # For hist = 2, prediction is [0*10+5=5, 2*10+5=25, 4*10+5=45, 5*10+11=61, ...]

    expected_prediction = torch.tensor(
        [20 * i for i in range(hist + 1)], device=prediction.device
    )
    expected_prediction = expected_prediction + 2 * hist + 1
    base = expected_prediction.clone()
    for i in range(1, num_steps):
        cur_acc = 2 * hist + 1 + 2 * i * (hist + 1)
        base = 10 * base + cur_acc
        expected_prediction = torch.cat((expected_prediction, base))

    assert torch.equal(prediction.flatten(), expected_prediction)


# These tests will fail with OHC PR
@pytest.mark.parametrize("hist", [0, 1, 2, 3, 4])
@pytest.mark.parametrize("merge_step", [1, 2, 3])
def test_inference_rollout_methods(inf_data_init, hist, merge_step):
    inference_dataset, wet = inf_data_init
    model = MockModel(
        in_channels=1,
        out_channels=inference_dataset.num_prognostic_channels,
        input_steps=hist + 1,
        last_kernel_size=3,
        pad="circular",
        gradient_detach_interval=0,
    )

    model.eval()
    num_input_channels = (hist + 1) * 2  # (hist + 1) * (thetao + hfds)
    num_prognostic_channels = hist + 1  # (hist + 1) * thetao
    prog_tensor, boundary_tensor = inference_dataset.get_initial_input()
    input_tensor = torch.cat((prog_tensor, boundary_tensor), dim=1)

    assert input_tensor.shape == (1, num_input_channels, 1, 1)
    expected_input = torch.tensor(
        [2 * i for i in range(hist + 1)] + [2 * i + 1 for i in range(hist + 1)],
        device=input_tensor.device,
    )
    assert torch.equal(input_tensor.flatten(), expected_input)

    pred = model.forward_once(
        prog_tensor,
        boundary_tensor,
        BatchGrid(
            wet,
            inference_dataset.input_resolution,
            inference_dataset.input_resolution,
        ),
    )
    assert pred.shape == (1, num_prognostic_channels, 1, 1)
    expected_pred = torch.tensor(
        [2 * hist + 1 + 2 * i * 10 for i in range(hist + 1)], device=pred.device
    )
    assert torch.equal(pred.flatten(), expected_pred)

    merged_prog = pred
    merged_boundary = inference_dataset.get_boundary(merge_step)
    merged_input_tensor = torch.cat((merged_prog, merged_boundary), dim=1)
    assert merged_input_tensor.shape == (1, num_input_channels, 1, 1)

    # For hist = 0, merge_step = 1, need to merge [3]
    # 0, 1 -> 2, 3
    # For hist = 0, merge_step = 2, need to merge [5]
    # 0, 1 -> 2, 3 -> 4, 5
    # For hist = 1, merge_step = 1, need to merge [5, 7]
    # 0, 2, 1, 3 -> 4, 6, 5, 7
    # For hist = 1, merge_step = 2, need to merge [9, 11]
    # 0, 2, 1, 3 -> 4, 6, 5, 7 -> 8, 10, 9, 11
    # For hist = 2, merge_step = 1, need to merge [7, 9, 11]
    # 0, 2, 4, 1, 3, 5 -> 6, 8, 10, 7, 9, 11
    # For hist = 2, merge_step = 2, need to merge [13, 15, 17]
    # 0, 2, 4, 1, 3, 5 -> 6, 8, 10, 7, 9, 11 -> 12, 14, 16, 13, 15, 17

    expected_merged_input = torch.tensor(
        [2 * hist + 1 + 2 * i * 10 for i in range(hist + 1)]
        + [2 * (hist + 1) * merge_step - 1 + 2 * (i + 1) for i in range(hist + 1)],
        device=merged_input_tensor.device,
    )
    assert torch.equal(merged_input_tensor.flatten(), expected_merged_input)


@pytest.mark.parametrize("hist", [0, 1, 2, 3])
@pytest.mark.parametrize("num_steps", [1, 2, 3])
@pytest.mark.parametrize("start_time", [0, 6, 15])
def test_inference_rollout_time(inf_data_init, hist, num_steps, start_time):
    inference_dataset, _ = inf_data_init
    target_time = inference_dataset.get_target_time(start_time, num_steps)

    # Base time
    # Hist = 0, start_time = 0, base_time = 1
    # Hist = 0, start_time = 1, base_time = 2
    # Hist = 1, start_time = 0, base_time = 2
    # Hist = 1, start_time = 2, base_time = 6
    # Hist = 2, start_time = 0, base_time = 3
    base_time = (start_time + 1) * (hist + 1)
    times = [i for i in range(base_time, base_time + num_steps * (hist + 1))]
    expected_target_time = xr.DataArray(
        data=times,
        dims=["time"],
        coords={"time": times},
    )
    assert target_time.size == expected_target_time.size
    assert target_time.equals(expected_target_time)


class LearnedIncrementModel(BaseModel):
    """Adds one learned increment `w` per output step, whatever its input."""

    def __init__(self, w: float, **kwargs):
        super().__init__(**kwargs)
        self.w = torch.nn.Parameter(torch.tensor(w))

    def forward_once(self, prognostic, boundary, ctx: BatchGrid):
        return self.w * torch.ones(
            prognostic.shape[0], self.out_channels, *prognostic.shape[-2:]
        )


def _increment_rollout(w, series, input_steps, output_steps, n_steps):
    """A one-variable, one-cell rollout batch over `series`, and the model."""
    wet = torch.ones((1, 1, 1, 1), dtype=torch.bool)
    grid = torch.zeros(1)
    batch = ModelBatch(BatchGrid(wet, (grid, grid), (grid, grid)))

    def as_channels(values):
        return torch.tensor(values, dtype=torch.float32)[None, :, None, None]

    for step in range(n_steps):
        start = step * output_steps
        batch.append(
            as_channels(series[start : start + input_steps]),
            torch.zeros(1, input_steps, 1, 1),
            as_channels(
                series[start + input_steps : start + input_steps + output_steps]
            ),
        )
    model = LearnedIncrementModel(
        w,
        in_channels=2 * input_steps,
        out_channels=output_steps,
        input_steps=input_steps,
        residual=ResidualHead(scale=torch.ones(1), output_steps=output_steps),
        last_kernel_size=3,
        pad="circular",
        gradient_detach_interval=0,
    )
    return model, batch


def _squared_error(pred, target):
    return ((pred - target) ** 2).mean(dim=(0, 2, 3))


class PerVariableIncrementModel(BaseModel):
    """Adds a fixed increment per variable, in units of the head's scale, each output step."""

    def __init__(self, increments: torch.Tensor, output_steps: int, **kwargs):
        super().__init__(**kwargs)
        self.register_buffer("d", increments.repeat(output_steps)[None, :, None, None])

    def forward_once(self, prognostic, boundary, ctx: BatchGrid):
        return self.d.expand(prognostic.shape[0], -1, *prognostic.shape[-2:])


@pytest.mark.parametrize(("input_steps", "output_steps"), [(2, 1), (3, 2)])
def test_error_persistence_grades_later_steps_on_their_own_increments(
    input_steps, output_steps
):
    # Two variables rise at different rates, with a jump of different size into
    # the first call's last label, so every variable and history slot differs:
    # the model's newest slot is then off by -jump and the one before by 0. The
    # model takes each variable's rate as its increment: wrong at the first call
    # only.
    q = torch.tensor([0.5, 2.0])
    rate = torch.tensor([1.0, -3.0])
    jump = torch.tensor([2.0, 5.0])
    n_steps = 3
    t = torch.arange(input_steps + n_steps * output_steps, dtype=torch.float32)
    after_jump = t[:, None] >= input_steps + output_steps - 1
    series = rate * t[:, None] + jump * after_jump  # (time, var)
    wet = torch.ones((1, 1, 1, 1), dtype=torch.bool)
    grid = torch.zeros(1)
    batch = ModelBatch(BatchGrid(wet, (grid, grid), (grid, grid)))

    def time_major(rows):
        return rows.reshape(-1)[None, :, None, None]

    for step in range(n_steps):
        start = step * output_steps
        batch.append(
            time_major(series[start : start + input_steps]),
            torch.zeros(1, input_steps, 1, 1),
            time_major(
                series[start + input_steps : start + input_steps + output_steps]
            ),
        )
    model = PerVariableIncrementModel(
        rate / q,
        output_steps,
        in_channels=3 * input_steps,
        out_channels=2 * output_steps,
        input_steps=input_steps,
        residual=ResidualHead(
            scale=q, output_steps=output_steps, scale_kind="increment_rms"
        ),
        last_kernel_size=3,
        pad="circular",
        gradient_detach_interval=0,
    )
    first_step = ModelBatch(batch.ctx)
    first_step.append(*batch[0])

    persistent = model(batch, _squared_error, rollout_label="error_persistence")
    data = model(batch, _squared_error, rollout_label="data")

    torch.testing.assert_close(persistent, model(first_step, _squared_error))
    assert (data > persistent).all()


def test_error_persistence_label_moves_with_the_models_own_state():
    # Data increments 2, 1, 1 and a learned increment of 0.5: the steps' errors
    # are -1.5, -0.5, -0.5. Not detaching the label leaves each step's gradient
    # to its own increment, 2 * (-1.5 - 0.5 - 0.5) = -5 (detached, it would be -8).
    model, batch = _increment_rollout(0.5, [0.0, 2.0, 3.0, 4.0], 1, 1, 3)
    loss = model(batch, _squared_error, rollout_label="error_persistence").sum()
    loss.backward()
    assert loss.item() == pytest.approx(2.75)
    assert model.w.grad.item() == pytest.approx(-5.0)


@pytest.mark.parametrize(
    ("ramp", "expected"),
    [
        ((1.0, 1.0), 12.5),  # snap back at both later steps
        ((0.0, 0.0), 2.75),  # error persistence at both
        ((1.0, 0.0), 6.5),  # snap back at step 1, error persistence at step 2
        ((0.0, 1.0), 8.75),  # the reverse order
        ((0.5, 0.5), 6.0625),  # halfway: labels 2.25 and 3
    ],
)
def test_blend_label_ramps_lambda_across_later_steps(ramp, expected):
    # Data 0, 2, 3, 4 and a learned increment of 0.5. Step 0 is 0.5 vs 2 (2.25).
    # Step 1 starts at 0.5 (error -1.5) and predicts 1: label 3 at λ = 1 (4) or
    # 1.5 at λ = 0 (0.25). Step 2 starts at 1 (error -2) and predicts 1.5: label
    # 4 at λ = 1 (6.25) or 2 at λ = 0 (0.25).
    model, batch = _increment_rollout(0.5, [0.0, 2.0, 3.0, 4.0], 1, 1, 3)
    loss = model(batch, _squared_error, rollout_label="blend", rollout_lambda=ramp)
    assert loss.sum().item() == pytest.approx(expected)
