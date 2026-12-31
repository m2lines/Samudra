# SPDX-FileCopyrightText: 2026 Samudra Authors
#
# SPDX-License-Identifier: Apache-2.0

import dataclasses
import datetime
from types import SimpleNamespace
from typing import Any, cast

import numpy as np
import pytest
import torch
import xarray as xr

import samudra.utils.device as device_module
from samudra.config import TrainConfig
from samudra.data import OceanData
from samudra.datasets import encode_times
from samudra.emulator import (
    CHECKPOINT_FORMAT,
    Emulator,
    ForecastStep,
    RolloutState,
    _start_window,
    migrate_checkpoint,
)
from samudra.targets import Increments
from samudra.utils.ctx import BatchGrid
from samudra.utils.writer import predictions_dataset
from tests.conftest import DEFAULT_CONFIG


class OnesNetwork(torch.nn.Module):
    def forward(self, prognostic, boundary, ctx):
        return torch.ones_like(prognostic)


def test_step_zeroes_land_in_the_network_output():
    wet = torch.tensor([[[True, False], [False, True]], [[True, True], [False, False]]])
    resolution = (torch.arange(2.0), torch.arange(2.0))
    emulator = Emulator(OnesNetwork(), out_channels=2, input_steps=1, output_steps=1)

    ctx = BatchGrid(wet, resolution, resolution)
    out, _ = emulator.step(
        emulator.start(torch.zeros(1, 2, 2, 2), ctx), torch.zeros(1, 1, 2, 2), ctx
    )

    torch.testing.assert_close(out, wet.float().unsqueeze(0))


class Persistence(torch.nn.Module):
    """Predicts the newest input state for every output step."""

    def __init__(self, channels: int, output_steps: int) -> None:
        super().__init__()
        self.channels = channels
        self.output_steps = output_steps

    def forward(self, prognostic, boundary, ctx):
        return prognostic[:, -self.channels :].repeat(1, self.output_steps, 1, 1)


def _validation_data(cfg: TrainConfig) -> OceanData:
    return cfg.data.build(cfg.experiment.resolved_data_root, include_inference=False)


def _persistence(data: OceanData) -> Emulator:
    channels = len(data.layout.prognostic_var_names)
    return Emulator(
        Persistence(channels, data.output_steps),
        out_channels=channels * data.output_steps,
        input_steps=data.input_steps,
        output_steps=data.output_steps,
    )


@pytest.mark.parametrize("config_name", [DEFAULT_CONFIG], indirect=True)
def test_forecast_is_in_physical_units_from_the_start_time(train_config):
    data = _validation_data(train_config)
    emulator = _persistence(data).train()
    emulator.network.eval()  # a child kept in eval mode, as for a frozen part
    time = data.validation_source.time
    start_index = data.input_steps  # leaves room for the input history

    forecast = emulator.forecast(data, steps=2, start=time.values[start_index])

    # Persistence repeats the start state, in physical units, with dry cells
    # missing and the times that follow the start.
    names = data.layout.prognostic_var_names
    state = data.validation_source.read(np.array([start_index]), names)
    wet = data.validation_source.masks.prognostic.numpy()
    state = np.where(wet, np.asarray(state).reshape(1, *wet.shape), np.nan)
    expected_time = time.isel(time=[start_index + 1, start_index + 2])
    expected = predictions_dataset(
        np.concatenate([state, state]),
        expected_time,
        coords=data.validation_source.coordinates(),
        data_layout=data.layout,
    )
    # The mock data's means are ~2e4, so normalizing and back in float32 is
    # exact only to a few units in the last place there.
    xr.testing.assert_allclose(forecast, expected, rtol=1e-5, atol=1e-2)
    assert emulator.training and not emulator.network.training


@pytest.mark.parametrize("config_name", [DEFAULT_CONFIG], indirect=True)
def test_forecast_runs_where_the_emulator_is_not_on_the_default_device(
    train_config, monkeypatch
):
    # A GPU machine's default device is cuda, whatever device the model is on.
    monkeypatch.setattr(device_module, "_CHOSEN_DEVICE", torch.device("meta"))
    data = _validation_data(train_config)

    forecast = _persistence(data).forecast(data, steps=1)

    assert forecast.sizes["time"] == 1


@pytest.mark.parametrize("config_name", [DEFAULT_CONFIG], indirect=True)
def test_forecast_gives_each_step_the_times_it_predicts(train_config):
    data = _validation_data(train_config)
    seen = []

    class RecordsTime(Emulator):
        inputs = ("time",)

        def predict(self, state, forcing, ctx, **inputs):
            seen.append(inputs["time"])
            return super().predict(state, forcing, ctx)

    emulator = RecordsTime.for_data(
        Persistence(len(data.layout.prognostic_var_names), data.output_steps), data
    )

    forecast = emulator.forecast(data, steps=2 * data.output_steps)

    torch.testing.assert_close(
        torch.cat(seen).flatten(), encode_times(forecast.time.values)
    )


class RecordsMatmulDtype(Persistence):
    """Persistence that records the dtype autocast gives a matrix product."""

    def __init__(self, channels: int, output_steps: int) -> None:
        super().__init__(channels, output_steps)
        self.dtypes: list[torch.dtype] = []

    def forward(self, prognostic, boundary, ctx):
        self.dtypes.append((prognostic @ prognostic.transpose(-1, -2)).dtype)
        return super().forward(prognostic, boundary, ctx)


@pytest.mark.parametrize("config_name", [DEFAULT_CONFIG], indirect=True)
@pytest.mark.parametrize(
    "precision,dtype", [("fp32", torch.float32), ("bf16", torch.bfloat16)]
)
def test_forecast_runs_the_network_in_the_emulators_precision(
    train_config, precision, dtype
):
    data = _validation_data(train_config)
    network = RecordsMatmulDtype(len(data.layout.prognostic_var_names), 1)
    emulator = Emulator.for_data(network, data, precision=precision)

    emulator.forecast(data, steps=data.output_steps)

    assert network.dtypes == [dtype]


def test_autocast_is_bfloat16_for_a_bf16_emulator_and_does_nothing_for_fp32():
    def emulator(precision):
        return Emulator(
            OnesNetwork(),
            out_channels=1,
            input_steps=1,
            output_steps=1,
            precision=precision,
        )

    x = torch.ones(2, 2)
    with emulator("bf16").autocast():
        assert (x @ x).dtype == torch.bfloat16
    with emulator("fp32").autocast():
        assert (x @ x).dtype == torch.float32
    # fp32 leaves an autocast the caller entered in place.
    with torch.autocast("cpu", dtype=torch.bfloat16), emulator("fp32").autocast():
        assert (x @ x).dtype == torch.bfloat16


@pytest.mark.parametrize("config_name", [DEFAULT_CONFIG], indirect=True)
def test_a_forecast_shows_each_step_its_prediction_and_state(train_config):
    data = _validation_data(train_config)

    class Counts(Emulator):
        """Counts its steps in its memory, and adds the count so far to its
        newest state: step k predicts the previous prediction plus k.
        """

        def start(self, history, ctx, **settings):
            state = super().start(history, ctx, **settings)
            return dataclasses.replace(state, memory=torch.zeros(()))

        def predict(self, state, forcing, ctx, **inputs):
            output, _ = super().predict(state, forcing, ctx)
            return output + state.memory, state.memory + 1

    emulator = Counts.for_data(
        Persistence(len(data.layout.prognostic_var_names), data.output_steps), data
    )
    steps: list[ForecastStep] = []

    # From the second window, so the steps' times aren't the split's first.
    start = data.validation_source.time.values[data.input_steps]

    forecast = emulator.forecast(
        data, steps=3 * data.output_steps, start=start, on_step=steps.append
    )

    assert [step.index for step in steps] == [0, 1, 2]
    assert [step.state.memory.item() for step in steps] == [1, 2, 3]
    np.testing.assert_array_equal(
        np.concatenate([step.time for step in steps]), forecast.time.values
    )
    # Over the ocean (land is masked), each prediction is the last plus k.
    for k in (1, 2):
        change = steps[k].prediction - steps[k - 1].prediction
        assert change.amax().item() == pytest.approx(k)


@pytest.mark.parametrize("config_name", [DEFAULT_CONFIG], indirect=True)
def test_forecast_rejects_a_start_or_length_outside_the_split(train_config):
    data = _validation_data(train_config)
    emulator = _persistence(data)
    time = data.validation_source.time

    with pytest.raises(ValueError, match="not a time in the validation split"):
        emulator.forecast(data, steps=1, start="1900-01-01")
    with pytest.raises(ValueError, match="fewer than"):
        emulator.forecast(data, steps=time.size, start=None)


class ZerosNetwork(torch.nn.Module):
    def forward(self, prognostic, boundary, ctx):
        return torch.zeros_like(prognostic[:, -2:])


def test_for_data_with_increments_predicts_increments_on_the_newest_state():
    data: Any = SimpleNamespace(
        layout=SimpleNamespace(prognostic_var_names=("a", "b")),
        input_steps=2,
        output_steps=1,
        out_channels=2,
    )
    emulator = Emulator.for_data(ZerosNetwork(), data, target=Increments.for_data(data))
    wet = torch.ones(2, 2, 2, dtype=torch.bool)
    resolution = (torch.arange(2.0), torch.arange(2.0))
    history = torch.arange(16.0).reshape(1, 4, 2, 2)

    ctx = BatchGrid(wet, resolution, resolution)
    out, _ = emulator.step(emulator.start(history, ctx), torch.zeros(1, 2, 2, 2), ctx)

    # A zero increment leaves the newest of the two input states.
    torch.testing.assert_close(out, history[:, 2:])


def test_for_data_rejects_states_on_data_whose_land_is_not_zero():
    # Filled before normalizing, land is (0 - mean) / std, not 0.
    data: Any = SimpleNamespace(
        input_steps=1,
        out_channels=1,
        masked_fill_value=0.0,
        normalize_before_mask=False,
    )
    with pytest.raises(ValueError, match="writes 0 on land"):
        Emulator.for_data(ZerosNetwork(), data)


def test_migrate_checkpoint_moves_format_0_weights_under_network():
    weight, scale = torch.ones(1), torch.ones(2)
    saved = {
        "model": {
            "module.unet.layers.0.weight": weight,
            "decoder.weight": weight,
            "_extra_state": {"residual_head": True},
            "residual._extra_state": {"scale_kind": "none", "scale": scale},
        },
        "ema": {
            "num_updates": 3,
            "ema_params": {"unetlayers0weight": weight, "moduledecoderweight": weight},
        },
        "epoch": 4,
    }

    migrated = migrate_checkpoint(saved)

    assert list(migrated["model"]) == [
        "network.unet.layers.0.weight",
        "network.decoder.weight",
        "target._extra_state",
    ]
    assert migrated["model"]["target._extra_state"] == {
        "target": "increments",
        "scale_kind": "none",
        "scale": scale,
    }
    assert list(migrated["ema"]["ema_params"]) == [
        "networkunetlayers0weight",
        "networkdecoderweight",
    ]
    assert migrated["ema"]["num_updates"] == 3
    assert migrated["epoch"] == 4
    assert migrated["format_version"] == CHECKPOINT_FORMAT
    assert migrate_checkpoint(migrated) is migrated


def test_migrate_checkpoint_rejects_a_newer_format():
    with pytest.raises(ValueError, match="newer samudra"):
        migrate_checkpoint({"format_version": CHECKPOINT_FORMAT + 1, "model": {}})


@pytest.mark.parametrize(
    "marker, record",
    [({"residual_head": False}, {"target": "states"}), (None, None)],
    ids=["recorded_no_head", "unrecorded"],
)
def test_migrate_checkpoint_records_a_format_0_model_without_a_head(marker, record):
    model = {"decoder.weight": torch.ones(1)}
    if marker is not None:
        model["_extra_state"] = marker

    migrated = migrate_checkpoint({"model": model})["model"]

    assert migrated.get("target._extra_state") == record
    assert "_extra_state" not in migrated


def test_increments_encode_inverts_decode():
    target = Increments(
        scale=torch.tensor([0.5, 2.0]), output_steps=2, scale_kind="increment_rms"
    )
    prognostic, output = torch.randn(3, 4, 5, 6), torch.randn(3, 4, 5, 6)

    states = target.decode(prognostic, output)

    torch.testing.assert_close(target.encode(prognostic, states), output)


class TakesNoise(torch.nn.Module):
    def forward(self, prognostic, boundary, ctx, *, noise):
        return torch.zeros_like(prognostic) + noise


def test_step_passes_keyword_inputs_to_the_network():
    emulator = Emulator(TakesNoise(), out_channels=1, input_steps=1, output_steps=1)
    ctx = BatchGrid(
        label_mask=torch.ones(1, 2, 2, dtype=torch.bool),
        input_resolution_cpu=(torch.zeros(2), torch.zeros(2)),
        output_resolution_cpu=(torch.zeros(2), torch.zeros(2)),
    )
    state = emulator.start(torch.zeros(1, 1, 2, 2), ctx)
    boundary = torch.zeros(1, 0, 2, 2)

    out, _ = emulator.step(state, boundary, ctx, noise=torch.tensor(3.0))

    assert bool((out == 3).all())
    with pytest.raises(TypeError, match="unexpected keyword argument 'seed'"):
        emulator.step(state, boundary, ctx, noise=torch.tensor(3.0), seed=1)


def _ctx(channels: int = 1) -> BatchGrid:
    return BatchGrid(
        label_mask=torch.ones(channels, 2, 2, dtype=torch.bool),
        input_resolution_cpu=(torch.zeros(2), torch.zeros(2)),
        output_resolution_cpu=(torch.zeros(2), torch.zeros(2)),
    )


def test_detaching_a_rollout_state_detaches_its_memory():
    grad = torch.ones(1, requires_grad=True)
    state = RolloutState(grad * 2, memory=(grad * 3, {"c": grad * 4}))

    detached = state.detach()

    leaves = [detached.history, detached.memory[0], detached.memory[1]["c"]]
    assert not any(leaf.requires_grad for leaf in leaves)


@dataclasses.dataclass(frozen=True)
class TaggedState(RolloutState):
    """A state with a field of its own, as a subclass may add."""

    tag: int = 0


def test_detach_keeps_a_subclass_s_fields():
    state = TaggedState(torch.zeros(1, 2, 1, 1), memory={"c": torch.ones(1)}, tag=7)

    detached = state.detach()

    assert isinstance(detached, TaggedState) and detached.tag == 7


class AddsForcingAndShift(torch.nn.Module):
    def forward(self, prognostic, boundary, ctx, *, shift):
        return prognostic + boundary + shift.view(-1, 1, 1, 1)


def test_a_deterministic_ensemble_repeats_each_window_s_rollout():
    emulator = Emulator(
        AddsForcingAndShift(), out_channels=1, input_steps=1, output_steps=1
    )
    ctx = _ctx()
    # Two windows, each with its own history, forcing, input and label.
    history = torch.tensor([1.0, 2.0]).view(2, 1, 1, 1).expand(2, 1, 2, 2)
    forcing = torch.tensor([10.0, 20.0]).view(2, 1, 1, 1).expand(2, 1, 2, 2)
    shift = torch.tensor([100.0, 200.0])
    label = torch.tensor([5.0, 6.0]).view(2, 1, 1, 1).expand(2, 1, 2, 2)
    generator = torch.Generator()

    def two_steps(members):
        state = emulator.start(history, ctx, members=members, generator=generator)
        prediction, next_state = emulator.step(state, forcing, ctx, shift=shift)
        coordinates = emulator.loss_coordinates(state, prediction, label, ctx)
        prediction, state = emulator.step(next_state, forcing, ctx, shift=shift)
        return prediction, coordinates[1], state

    one, _, _ = two_steps(members=1)
    three, label_per_member, state = two_steps(members=3)

    # Rows are window-major: each window's three members together.
    torch.testing.assert_close(three, one.repeat_interleave(3, dim=0))
    torch.testing.assert_close(label_per_member, label.repeat_interleave(3, dim=0))
    assert state.members == 3 and state.generator is generator


@pytest.mark.parametrize(
    "misuse",
    [
        lambda: RolloutState(torch.zeros(6, 1, 1, 1), _members=0),
        lambda: RolloutState(torch.zeros(6, 1, 1, 1), _members=4),
        lambda: RolloutState(torch.zeros(6, 1, 1, 1), _members=3).repeat(
            torch.zeros(4, 1, 1, 1)
        ),
        lambda: RolloutState(torch.zeros(6, 1, 1, 1), _members=3).repeat(
            torch.tensor(1.0)
        ),
        # Teacher forcing with a per-window label in place of a per-member one
        # would otherwise turn 2 windows of 3 members into 2 windows of 1.
        lambda: dataclasses.replace(
            RolloutState(torch.zeros(6, 1, 1, 1), _members=3),
            history=torch.zeros(2, 1, 1, 1),
        ),
    ],
    ids=[
        "no members",
        "rows not a multiple",
        "a tensor of neither size",
        "a 0-d tensor",
        "a history with a row per window",
    ],
)
def test_an_ensemble_state_rejects_rows_that_do_not_fit_its_members(misuse):
    with pytest.raises(ValueError):
        misuse()


def test_the_default_start_takes_no_inputs():
    emulator = Emulator(OnesNetwork(), out_channels=1, input_steps=1, output_steps=1)

    with pytest.raises(TypeError, match="takes no inputs"):
        emulator.start(torch.zeros(1, 1, 2, 2), _ctx(), observations=torch.zeros(1))


def _three_in_two_out() -> Emulator:
    """Three input steps of two variables; each call predicts two steps."""
    return Emulator(torch.nn.Identity(), out_channels=4, input_steps=3, output_steps=2)


def test_advance_history_appends_one_call_and_newest_reads_any_states():
    emulator = _three_in_two_out()
    history = torch.arange(6.0).view(1, 6, 1, 1)
    states = torch.arange(10.0, 14.0).view(1, 4, 1, 1)

    advanced = emulator.advance_history(history, states)

    assert advanced.shape == history.shape
    # The call's states are the newest; before them, the history's newest state.
    torch.testing.assert_close(advanced[:, 2:], states)
    torch.testing.assert_close(advanced[:, :2], emulator.newest(history))
    # A call's states hold two states, not three: newest takes one state.
    torch.testing.assert_close(emulator.newest(states), states[:, 2:])


@pytest.mark.parametrize(
    "misuse",
    [
        # One output step's channels where a call predicts two.
        lambda: _three_in_two_out().advance_history(
            torch.zeros(1, 6, 1, 1), torch.zeros(1, 2, 1, 1)
        ),
        # Three channels aren't a whole number of two-channel states.
        lambda: _three_in_two_out().newest(torch.zeros(1, 3, 1, 1)),
        # A history of two states where the emulator takes three, as a
        # dataclasses.replace with the wrong tensor would make.
        lambda: _three_in_two_out().step(
            RolloutState(torch.zeros(1, 4, 2, 2)), torch.zeros(1, 0, 2, 2), _ctx(4)
        ),
        # Two output steps from one input step would grow the history.
        lambda: Emulator(
            torch.nn.Identity(), out_channels=4, input_steps=1, output_steps=2
        ),
        # Five channels aren't two states of the same size.
        lambda: Emulator(
            torch.nn.Identity(), out_channels=5, input_steps=3, output_steps=2
        ),
    ],
    ids=[
        "advance_history-not-one-call",
        "newest-not-whole-states",
        "step-history-not-input-steps-states",
        "more-outputs-than-inputs",
        "outputs-not-whole-states",
    ],
)
def test_rollout_helpers_reject_a_tensor_of_another_layout(misuse):
    with pytest.raises(ValueError):
        misuse()


def test_an_emulator_cannot_override_step():
    with pytest.raises(TypeError, match="override predict instead"):

        class Sneaky(Emulator):
            def step(self, state, forcing, ctx, **inputs):  # type: ignore[misc]
                raise AssertionError


def test_predict_must_return_the_output_and_the_memory():
    class Bare(Emulator):
        def predict(self, state, forcing, ctx, **inputs):  # type: ignore[override]
            return state.history

    emulator = Bare(torch.nn.Identity(), out_channels=1, input_steps=1, output_steps=1)
    ctx = _ctx()

    with pytest.raises(TypeError, match="returns `output, state.memory`"):
        emulator.step(
            emulator.start(torch.zeros(1, 1, 2, 2), ctx), torch.zeros(1, 0, 2, 2), ctx
        )


def test_a_subclass_of_a_target_records_its_own_kind():
    class Scaled(Increments):
        pass

    one = torch.ones(1)
    assert Increments(scale=one, output_steps=1).get_extra_state()["target"] == (
        "increments"
    )
    assert Scaled(scale=one, output_steps=1).get_extra_state()["target"] == "Scaled"


def test_a_forecast_starts_from_a_day_or_a_datetime_in_a_julian_calendar():
    # OM4's times are Julian, at noon.
    times = xr.date_range(
        "1975-01-03 12:00", periods=4, freq="5D", calendar="julian", use_cftime=True
    )
    time = xr.DataArray(times, dims="time", coords={"time": times})
    dataset = cast(Any, SimpleNamespace(input_steps=1, output_steps=1))

    assert _start_window(dataset, time, "1975-01-08") == 1
    assert _start_window(dataset, time, datetime.datetime(1975, 1, 8, 12)) == 1
    assert _start_window(dataset, time, np.datetime64("1975-01-13T12:00")) == 2
    with pytest.raises(ValueError, match="matches 4 times"):
        _start_window(dataset, time, "1975-01")
    with pytest.raises(ValueError, match="not a time in the validation split"):
        _start_window(dataset, time, datetime.datetime(1975, 1, 8))
