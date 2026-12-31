# SPDX-FileCopyrightText: 2026 Samudra Authors
#
# SPDX-License-Identifier: Apache-2.0
"""The scaled residual head and the loss in its units (the Δ-norm recipe).

The network emits a normalized delta ``d`` and the state is ``x[t] + q * d``,
with ``q = tau / sigma`` per channel. ``tau`` is a normalization statistic of
the data source, like the means and stds. The loss compares ``d`` with the
label in the same units, ``(label - x[t]) / q``; the reference objective,
written out in ``reference_loss`` below, is the default wet-cell MSE of the
two.
"""

import pathlib
import re

import numpy as np
import pytest
import torch
import torch.nn.functional as F
import xarray as xr
import yaml
from pydantic import ValidationError

from samudra.callbacks import Callback
from samudra.config import IncrementsConfig, LlcDataSourceConfig, TrainConfig
from samudra.data import OceanData
from samudra.datasets import ModelBatch
from samudra.emulator import Emulator, RolloutState, migrate_checkpoint
from samudra.objective import Rollout
from samudra.stepper import validate_batch
from samudra.targets import Increments, ResidualScale
from samudra.train import build_trainer
from samudra.utils.ctx import StepContext
from samudra.utils.data import ChannelStatistics
from samudra.utils.location import LocalLocation, sibling_location
from samudra.utils.loss import loss_fn_from_metric
from samudra.utils.multiton import MultitonScope
from tests.conftest import make_step_context

TEST_CONFIGS_DIR = pathlib.Path(__file__).parent / "configs"
B, H, W = 3, 6, 8
N = 3  # channels
Q = torch.tensor([0.4, 0.026, 0.0016])  # velocity-, SST- and deep-like
TRAINER_CASE = pytest.mark.parametrize(
    "data_source,config_name",
    [("mock-om4", "train_default_2step.yaml")],
    indirect=True,
)
CPU_BACKEND = pytest.mark.parametrize("backend", ["cpu"], indirect=True)
mse = loss_fn_from_metric("mse")


class ConstantNetwork(torch.nn.Module):
    """Emits a fixed network output, so its loss can be computed by hand."""

    def __init__(self, output: torch.Tensor | None) -> None:
        super().__init__()
        self.output = output

    def forward(self, prognostic, boundary, ctx):
        return self.output


def residual_model(
    q: torch.Tensor | None,
    output_steps: int = 1,
    n_channels: int = N,
    output: torch.Tensor | None = None,
) -> Emulator:
    """A model with a scaled head (q), an unscaled head (ones), or none."""
    if q is None:
        residual = None
    else:
        scale_kind: ResidualScale = "none" if bool((q == 1).all()) else "increment_rms"
        residual = Increments(scale=q, output_steps=output_steps, scale_kind=scale_kind)
    return Emulator(
        ConstantNetwork(output),
        out_channels=output_steps * n_channels,
        input_steps=2,
        output_steps=output_steps,
        target=residual,
    )


def head(model: Emulator) -> Increments:
    assert isinstance(model.target, Increments)
    return model.target


def wet_mse(d, target, wet):
    """Per-channel MSE over wet cells, like the default ``mse``."""
    squared = F.mse_loss(d * wet, target * wet, reduction="none")
    return squared.sum(dim=(0, 2, 3)) / (wet.sum(dim=(1, 2)) * d.shape[0])


def reference_loss(anchor, d, label, wet, q):
    """Masked MSE between d and the true normalized delta, one head."""
    q = q.view(1, -1, 1, 1)
    target = torch.where(wet, (label - anchor) / q, 0.0)
    return wet_mse(d, target, wet)


def grid(wet: torch.Tensor) -> StepContext:
    lat, lon = torch.linspace(-80, 80, H), torch.linspace(0, 359, W)
    return make_step_context(wet, (lat, lon), (lat, lon))


def test_matches_the_reference_normalized_delta_objective():
    model = residual_model(Q)

    g = torch.Generator().manual_seed(0)
    wet = torch.rand(N, H, W, generator=g) > 0.3  # some land
    prev, anchor, label = (torch.randn(B, N, H, W, generator=g) * wet for _ in range(3))
    raw = torch.randn(B, N, H, W, generator=g)

    d_ours = raw.clone().requires_grad_()
    prognostic = torch.cat((prev, anchor), dim=1)
    # The emulator zeroes land before assembly.
    pred = head(model).decode(prognostic, torch.where(wet, d_ours, 0.0))
    ours = mse(
        *model.loss_coordinates(RolloutState(prognostic), pred, label, grid(wet))
    )
    ours.sum().backward()

    d_ref = raw.clone().requires_grad_()
    ref = reference_loss(anchor, d_ref, label, wet, Q)
    ref.sum().backward()

    # Recovering d from x[t] + q d loses float32 precision, by about the
    # rounding of x[t] divided by the smallest q.
    torch.testing.assert_close(ours, ref, rtol=1e-4, atol=1e-6)
    torch.testing.assert_close(d_ours.grad, d_ref.grad, rtol=1e-4, atol=1e-6)


def test_chained_two_heads_match_the_two_head_objective():
    """2-in/2-out: z1 = x[t] + q d1, z2 = z1 + q d2, gradients through z1."""
    model = residual_model(Q, output_steps=2)

    g = torch.Generator().manual_seed(1)
    wet = torch.rand(N, H, W, generator=g) > 0.3
    wet2 = torch.cat((wet, wet))
    prev, anchor = (torch.randn(B, N, H, W, generator=g) * wet for _ in range(2))
    label = torch.randn(B, 2 * N, H, W, generator=g) * wet2
    raw = torch.randn(B, 2 * N, H, W, generator=g)

    d_ours = raw.clone().requires_grad_()
    prognostic = torch.cat((prev, anchor), dim=1)
    pred = head(model).decode(prognostic, torch.where(wet2, d_ours, 0.0))
    ours = mse(
        *model.loss_coordinates(RolloutState(prognostic), pred, label, grid(wet2))
    )
    ours.sum().backward()

    # The second head's target is measured from the first head's prediction.
    d_ref = raw.clone().requires_grad_()
    qv = Q.view(1, -1, 1, 1)
    z1 = torch.where(wet, anchor + qv * d_ref[:, :N], 0.0)
    target = torch.where(
        wet2,
        torch.cat(((label[:, :N] - anchor) / qv, (label[:, N:] - z1) / qv), dim=1),
        0.0,
    )
    ref = wet_mse(d_ref, target, wet2)
    ref.sum().backward()

    torch.testing.assert_close(ours, ref, rtol=1e-4, atol=1e-6)
    torch.testing.assert_close(d_ours.grad, d_ref.grad, rtol=1e-4, atol=1e-6)


def one_step_batch(prognostic, label, wet) -> ModelBatch:
    batch = ModelBatch(grid(wet))
    batch.append(prognostic, torch.zeros(B, 1, H, W), label)
    return batch


def test_training_and_validation_losses_compare_increments_in_units_of_q():
    g = torch.Generator().manual_seed(2)
    wet = torch.rand(N, H, W, generator=g) > 0.3
    prognostic = torch.randn(B, 2 * N, H, W, generator=g) * torch.cat((wet, wet))
    label = torch.randn(B, N, H, W, generator=g) * wet
    d = torch.randn(B, N, H, W, generator=g) * wet
    model = residual_model(Q, output=d)
    batch = one_step_batch(prognostic, label, wet)

    expected = reference_loss(prognostic[:, N:], d, label, wet, Q).mean()
    trained = Rollout(mse).loss(model, batch).loss
    validated = validate_batch(model, batch, mse).loss
    torch.testing.assert_close(trained, expected, rtol=1e-4, atol=0)
    torch.testing.assert_close(validated, expected, rtol=1e-4, atol=0)


def test_an_unscaled_head_trains_any_loss_as_on_states():
    g = torch.Generator().manual_seed(3)
    wet = torch.rand(N, H, W, generator=g) > 0.3
    prognostic = torch.randn(B, 2 * N, H, W, generator=g)
    label = torch.randn(B, 2 * N, H, W, generator=g)
    d = torch.randn(B, 2 * N, H, W, generator=g)
    model = residual_model(torch.ones(N), output_steps=2)
    pred = head(model).decode(prognostic, d)

    mae = loss_fn_from_metric("mae")
    wet2 = grid(torch.cat((wet, wet)))
    torch.testing.assert_close(
        mae(*model.loss_coordinates(RolloutState(prognostic), pred, label, wet2)),
        mae(pred, label, wet2),
    )


@pytest.mark.parametrize("bad", [0.0, float("nan")])
def test_zero_or_nan_increment_rms_fails_loudly(bad):
    q = torch.tensor([0.4, bad, 0.0016])
    statistics = ChannelStatistics(
        mean=np.zeros(N), std=np.ones(N), increment_rms=q.numpy()
    )
    with pytest.raises(ValueError, match="positive and finite"):
        statistics.normalized_increment_rms()


def test_a_checkpoint_loads_only_into_the_head_it_was_trained_with(tmp_path):
    q = Q
    path = tmp_path / "model.pt"
    torch.save(residual_model(q).state_dict(), path)
    saved = torch.load(path)

    residual_model(q).load_state_dict(saved)
    with pytest.raises(ValueError, match="increment RMS differs"):
        residual_model(2 * q).load_state_dict(saved)
    # Each mismatch names the setting the checkpoint needs.
    needed = re.escape("set `model.target: {type: increments, scale: increment_rms}`")
    with pytest.raises(ValueError, match=needed):
        residual_model(torch.ones(N)).load_state_dict(saved)
    with pytest.raises(ValueError, match=needed):
        residual_model(None).load_state_dict(saved)

    direct = residual_model(None).state_dict()
    residual_model(None).load_state_dict(direct)
    with pytest.raises(ValueError, match=re.escape("set `model.target: states`")):
        residual_model(torch.ones(N)).load_state_dict(direct)


def test_checkpoints_from_before_the_head_was_recorded_still_load():
    # Main's pred_residuals: true and false checkpoints have the same keys: no
    # residual state at all.
    legacy = residual_model(None).state_dict()
    del legacy["target._extra_state"]

    residual_model(None).load_state_dict(legacy)
    residual_model(torch.ones(N)).load_state_dict(legacy)
    with pytest.raises(
        ValueError, match=re.escape("Load it with `model.target: states`")
    ):
        residual_model(Q).load_state_dict(legacy)
    # No other target existed before targets were recorded, so none loads them.

    class Scaled(Increments):
        pass

    custom = residual_model(None)
    custom.target = Scaled(scale=torch.ones(N), output_steps=1)
    with pytest.raises(ValueError, match="records no target"):
        custom.load_state_dict(legacy)
    # pred_residuals: true added each of several outputs to the input in the
    # same slot, not to the step before, so those checkpoints can't load.
    legacy = residual_model(None, output_steps=2).state_dict()
    del legacy["target._extra_state"]
    residual_model(None, output_steps=2).load_state_dict(legacy)
    with pytest.raises(
        ValueError, match=re.escape("Load it with `model.target: states`")
    ):
        residual_model(torch.ones(N), output_steps=2).load_state_dict(legacy)
    # The Δ-norm experiment branches saved q as a residual_scale buffer, in the
    # layout from before the emulator (no format_version, no network. prefix).
    experiment = {
        key.removeprefix("network."): value
        for key, value in residual_model(None).state_dict().items()
        if key != "target._extra_state"
    }
    experiment["residual_scale"] = Q
    with pytest.raises(ValueError, match="Δ-norm experiment branches"):
        migrate_checkpoint({"model": experiment})


def train_yaml(**changes) -> dict:
    with open(TEST_CONFIGS_DIR / "train_default_2step.yaml") as f:
        raw = yaml.safe_load(f)
    raw["data"].update(input_steps=2, output_steps=1)
    raw["model"]["residual"] = {"scale": "increment_rms"}
    raw["data"]["sources"][0]["data_increment_rms_location"] = "rms.zarr"
    for key, value in changes.items():
        section, field = key.split("__")
        if section == "source":
            raw["data"]["sources"][0][field] = value
        elif section == "residual":
            raw["model"]["residual"][field] = value
        elif section == "top":
            raw[field] = value
        else:
            raw[section][field] = value
    return raw


def test_a_scaled_head_needs_every_model_step_to_be_one_stored_step():
    TrainConfig.model_validate(train_yaml())
    with pytest.raises(ValidationError, match=re.escape("data.strides == [1]")):
        TrainConfig.model_validate(train_yaml(top__data_stride=[1, 2]))


def test_increment_rms_is_read_by_convention_only_when_needed():
    needed = TrainConfig.model_validate(
        train_yaml(source__data_increment_rms_location=None)
    ).data.sources[0]
    assert needed.data_increment_rms_location == sibling_location(
        needed.data_location, "increment_rms"
    )
    # A config that does not use it never opens a store that may not exist.
    raw = train_yaml(source__data_increment_rms_location=None)
    del raw["model"]["residual"]
    unneeded = TrainConfig.model_validate(raw).data.sources[0]
    assert "increment_rms" not in unneeded.statistic_locations()


def test_llc_sources_reject_the_increment_rms():
    source = LlcDataSourceConfig.model_validate(
        {
            "train_time": {"start": "2011-09-13T00:00Z", "end": "2011-09-13T01:00Z"},
            "val_time": {"start": "2011-09-13T02:00Z", "end": "2011-09-13T03:00Z"},
            "data_location": "data.zarr",
        }
    )
    with pytest.raises(ValueError, match="LLC sources do not support"):
        source.require_increment_rms()


def write_increment_rms(path, channels, tau, over="wet", interval=None) -> None:
    stats = xr.Dataset({c: xr.DataArray(t) for c, t in zip(channels, tau)})
    if over is not None:
        stats.attrs["over"] = over
    if interval is not None:
        stats.attrs.update(
            normalization_start=interval[0], normalization_end=interval[1]
        )
    stats.to_zarr(path)


def scaled_head_config(
    train_config, tmp_path, *, over="wet", drop=0, output_steps=1, interval=None
):
    """Switch a 2-input test config to the scaled head with known tau."""
    train_config.data.input_steps = 2
    train_config.data.output_steps = output_steps
    train_config.data.loading.num_workers = 0
    with MultitonScope():
        probe = build_trainer(train_config)
        assert isinstance(probe.data, OceanData)
        channels = probe.data.layout.prognostic_var_names
        stds = probe.data.primary_source.statistics(channels).std
    tau = np.linspace(0.01, 0.1, len(channels))
    # Written outside the shared test-data cache that serves as data_root.
    kept = len(channels) - drop
    write_increment_rms(
        tmp_path / "rms.zarr", channels[:kept], tau[:kept], over, interval
    )
    source = train_config.data.sources[0]
    source.data_increment_rms_location = LocalLocation(path=tmp_path / "rms.zarr")
    train_config.model.target = IncrementsConfig(scale="increment_rms")
    return channels, torch.tensor(tau / stds, dtype=torch.float32)


class Recorder(Callback):
    def __init__(self, batch_logs: list[dict]) -> None:
        self.batch_logs = batch_logs

    def on_batch_end(self, trainer, end):
        self.batch_logs.append(dict(end.logs))


@CPU_BACKEND
@TRAINER_CASE
@pytest.mark.parametrize("output_steps", [1, 2], ids=["2in1out", "2in2out_chained"])
def test_trainer_takes_the_scale_from_the_source_and_trains(
    train_config, tmp_path, output_steps
):
    channels, q = scaled_head_config(train_config, tmp_path, output_steps=output_steps)
    with MultitonScope():
        trainer = build_trainer(train_config)
        residual = trainer.model.target
        assert isinstance(residual, Increments)
        torch.testing.assert_close(residual.scale, q)
        assert residual.output_steps == output_steps
        batch_logs: list[dict] = []
        trainer.callbacks.append(Recorder(batch_logs))
        trainer.init_data_loaders(train_config.stage_at(1))
        trainer.train_one_epoch(epoch=1)

    logs = batch_logs[-1]
    channel_losses = [v for k, v in logs.items() if k.startswith("train/loss/channel/")]
    assert len(channel_losses) == len(channels)
    assert np.isfinite(np.array(channel_losses, dtype=float)).all()


@CPU_BACKEND
@TRAINER_CASE
@pytest.mark.parametrize("over", ["full", None])
def test_increment_rms_not_over_wet_cells_fails_loudly(train_config, tmp_path, over):
    # A full-grid RMS (land counted as zero) is smaller by sqrt(wet fraction)
    # per level; a run given one would train normally with wrong weights.
    scaled_head_config(train_config, tmp_path, over=over)
    with MultitonScope(), pytest.raises(ValueError, match="over='wet'"):
        build_trainer(train_config)


@CPU_BACKEND
@TRAINER_CASE
def test_increment_rms_missing_a_channel_fails_loudly(train_config, tmp_path):
    scaled_head_config(train_config, tmp_path, drop=1)
    with MultitonScope(), pytest.raises(ValueError, match="No increment RMS"):
        build_trainer(train_config)


@CPU_BACKEND
@TRAINER_CASE
def test_increment_rms_over_another_interval_than_the_stds_fails_loudly(
    train_config, tmp_path
):
    scaled_head_config(train_config, tmp_path, interval=("1990-01-03", "2000-01-03"))
    source = train_config.data.sources[0]
    stds = train_config.experiment.resolved_data_root.resolve(
        source.statistic_locations()["stds"]
    )
    with xr.open_dataset(str(stds)) as ds:
        ds = ds.load()
    ds.attrs.update(normalization_start="1958-01-03", normalization_end="2000-01-03")
    ds.to_netcdf(tmp_path / "stds.nc")
    source.data_stds_location = LocalLocation(path=tmp_path / "stds.nc")
    with MultitonScope(), pytest.raises(ValueError, match="compute both over one"):
        build_trainer(train_config)
