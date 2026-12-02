# SPDX-FileCopyrightText: 2026 Samudra Authors
#
# SPDX-License-Identifier: Apache-2.0
"""The normalized_delta loss and scaled residual head.

The network emits a normalized delta ``d`` and the state is ``x[t] + q * d``,
with ``q = tau / sigma`` per channel. ``tau`` is a normalization statistic of
the data source, like the means and stds. The reference objective, written out
in ``reference_loss`` below, is an unweighted MSE over wet cells between ``d``
and ``(label - x[t]) / q``.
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

from samudra.config import LlcDataSourceConfig, ResidualConfig, TrainConfig
from samudra.models.base import BaseModel
from samudra.models.residual import ResidualHead, ResidualScale, default_anchor
from samudra.train import Trainer
from samudra.utils.ctx import BatchGrid
from samudra.utils.data import ChannelStatistics
from samudra.utils.location import LocalLocation, sibling_location
from samudra.utils.loss import NormalizedDeltaLoss
from samudra.utils.multiton import MultitonScope

TEST_CONFIGS_DIR = pathlib.Path(__file__).parent / "configs"
B, H, W = 3, 6, 8
N = 3  # channels
TRAINER_CASE = pytest.mark.parametrize(
    "data_source,config_name",
    [("mock-om4", "train_default_2step.yaml")],
    indirect=True,
)
CPU_BACKEND = pytest.mark.parametrize("backend", ["cpu"], indirect=True)


def residual_model(
    q: torch.Tensor | None, output_steps: int = 1, n_channels: int = N
) -> BaseModel:
    """A model with a scaled head (q), an unscaled head (ones), or none."""
    if q is None:
        residual = None
    else:
        scale_kind: ResidualScale = "none" if bool((q == 1).all()) else "increment_rms"
        residual = ResidualHead(
            input_steps=2,
            scale=q.repeat(output_steps),
            anchor=default_anchor(scale_kind),
            scale_kind=scale_kind,
        )
    return BaseModel(
        in_channels=2 * n_channels,
        out_channels=output_steps * n_channels,
        input_steps=2,
        last_kernel_size=3,
        pad="circular",
        gradient_detach_interval=0,
        residual=residual,
    )


def wet_mse(d, target, wet):
    """Per-channel MSE over wet cells, like the default ``mse``."""
    squared = F.mse_loss(d * wet, target * wet, reduction="none")
    return squared.sum(dim=(0, 2, 3)) / (wet.sum(dim=(1, 2)) * d.shape[0])


def reference_loss(anchor, d, label, wet, q):
    """Masked MSE between d and the true normalized delta, one head."""
    q = q.view(1, -1, 1, 1)
    target = torch.where(wet, (label - anchor) / q, 0.0)
    return wet_mse(d, target, wet)


def test_matches_the_reference_normalized_delta_objective():
    q = torch.tensor([0.4, 0.026, 0.0016])  # velocity-, SST- and deep-like
    loss_fn = NormalizedDeltaLoss(increment_rms=q, device=torch.device("cpu"))
    model = residual_model(q)

    g = torch.Generator().manual_seed(0)
    wet = torch.rand(N, H, W, generator=g) > 0.3  # some land
    prev, anchor, label = (torch.randn(B, N, H, W, generator=g) * wet for _ in range(3))
    raw = torch.randn(B, N, H, W, generator=g)

    lat, lon = torch.linspace(-80, 80, H), torch.linspace(0, 359, W)
    d_ours = raw.clone().requires_grad_()
    # forward_once zeroes land before assembly.
    pred = model._assemble_prediction(
        torch.cat((prev, anchor), dim=1), torch.where(wet, d_ours, 0.0)
    )
    ours = loss_fn(pred, label, BatchGrid(wet, (lat, lon), (lat, lon)))
    ours.sum().backward()

    d_ref = raw.clone().requires_grad_()
    ref = reference_loss(anchor, d_ref, label, wet, q)
    ref.sum().backward()

    torch.testing.assert_close(ours, ref, rtol=1e-5, atol=1e-7)
    torch.testing.assert_close(d_ours.grad, d_ref.grad, rtol=1e-5, atol=1e-9)


def test_chained_two_heads_match_the_two_head_objective():
    """2-in/2-out: z1 = x[t] + q d1, z2 = z1 + q d2, gradients through z1."""
    q = torch.tensor([0.4, 0.026, 0.0016])
    loss_fn = NormalizedDeltaLoss(increment_rms=q, device=torch.device("cpu"))
    model = residual_model(q, output_steps=2)

    g = torch.Generator().manual_seed(1)
    wet = torch.rand(N, H, W, generator=g) > 0.3
    wet2 = torch.cat((wet, wet))
    prev, anchor = (torch.randn(B, N, H, W, generator=g) * wet for _ in range(2))
    label = torch.randn(B, 2 * N, H, W, generator=g) * wet2
    raw = torch.randn(B, 2 * N, H, W, generator=g)

    lat, lon = torch.linspace(-80, 80, H), torch.linspace(0, 359, W)
    d_ours = raw.clone().requires_grad_()
    pred = model._assemble_prediction(
        torch.cat((prev, anchor), dim=1), torch.where(wet2, d_ours, 0.0)
    )
    ours = loss_fn(pred, label, BatchGrid(wet2, (lat, lon), (lat, lon)))
    ours.sum().backward()

    # The second head's target is measured from the first head's prediction.
    d_ref = raw.clone().requires_grad_()
    qv = q.view(1, -1, 1, 1)
    z1 = torch.where(wet, anchor + qv * d_ref[:, :N], 0.0)
    target = torch.where(
        wet2,
        torch.cat(((label[:, :N] - anchor) / qv, (label[:, N:] - z1) / qv), dim=1),
        0.0,
    )
    ref = wet_mse(d_ref, target, wet2)
    ref.sum().backward()

    torch.testing.assert_close(ours, ref, rtol=1e-5, atol=1e-7)
    # The two forms divide by q in different places; float32 rounding,
    # amplified by 1/q for the smallest q, differs by up to ~1e-4 relative.
    torch.testing.assert_close(d_ours.grad, d_ref.grad, rtol=1e-4, atol=1e-6)


@pytest.mark.parametrize("bad", [0.0, float("nan")])
def test_zero_or_nan_increment_rms_fails_loudly(bad):
    q = torch.tensor([0.4, bad, 0.0016])
    with pytest.raises(ValueError, match="positive, finite"):
        NormalizedDeltaLoss(increment_rms=q, device=torch.device("cpu"))
    statistics = ChannelStatistics(
        mean=np.zeros(N), std=np.ones(N), increment_rms=q.numpy()
    )
    with pytest.raises(ValueError, match="positive and finite"):
        statistics.normalized_increment_rms()


def test_a_checkpoint_loads_only_into_the_head_it_was_trained_with(tmp_path):
    q = torch.tensor([0.4, 0.026, 0.0016])
    path = tmp_path / "model.pt"
    torch.save(residual_model(q).state_dict(), path)
    saved = torch.load(path)

    residual_model(q).load_state_dict(saved)
    with pytest.raises(ValueError, match="increment RMS differs"):
        residual_model(2 * q).load_state_dict(saved)
    # Each mismatch names the setting the checkpoint needs.
    needed = re.escape("set `model.residual: {scale: increment_rms}`")
    with pytest.raises(ValueError, match=needed):
        residual_model(torch.ones(N)).load_state_dict(saved)
    with pytest.raises(ValueError, match=needed):
        residual_model(None).load_state_dict(saved)

    direct = residual_model(None).state_dict()
    residual_model(None).load_state_dict(direct)
    with pytest.raises(ValueError, match="remove model.residual"):
        residual_model(torch.ones(N)).load_state_dict(direct)


def test_checkpoints_from_before_the_head_was_recorded_still_load():
    # Main's pred_residuals: true and false checkpoints have the same keys: no
    # residual state at all.
    legacy = residual_model(None).state_dict()
    del legacy["_extra_state"]

    residual_model(None).load_state_dict(legacy)
    residual_model(torch.ones(N)).load_state_dict(legacy)
    with pytest.raises(ValueError, match="has no residual head"):
        residual_model(torch.tensor([0.4, 0.026, 0.0016])).load_state_dict(legacy)


def train_yaml(**changes) -> dict:
    with open(TEST_CONFIGS_DIR / "train_default_2step.yaml") as f:
        raw = yaml.safe_load(f)
    raw["data"].update(input_steps=2, output_steps=1)
    raw["model"]["residual"] = {"scale": "increment_rms"}
    raw["loss"] = {"type": "normalized_delta"}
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


@pytest.mark.parametrize(
    "changes, match",
    [
        ({"residual__anchor": "same_slot"}, "always chains"),
        ({"top__data_stride": [1, 2]}, "data_stride == [1]"),
        ({"residual__scale": "none"}, "set `model.residual: {scale: increment_rms}`"),
        ({"top__loss": "mse"}, "set `loss: {type: normalized_delta}`"),
    ],
)
def test_config_rejects_normalized_delta_it_cannot_train(changes, match):
    TrainConfig.model_validate(train_yaml())
    with pytest.raises(ValidationError, match=re.escape(match)):
        TrainConfig.model_validate(train_yaml(**changes))


def test_a_scaled_head_chains_any_number_of_outputs():
    config = TrainConfig.model_validate(train_yaml(data__output_steps=2))
    assert config.model.residual == ResidualConfig(
        scale="increment_rms", anchor="chained"
    )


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
    raw["loss"] = "mse"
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


def write_increment_rms(path, channels, tau, over="wet") -> None:
    stats = xr.Dataset({c: xr.DataArray(t) for c, t in zip(channels, tau)})
    if over is not None:
        stats.attrs["over"] = over
    stats.to_zarr(path)


def normalized_delta_config(
    train_config, tmp_path, *, over="wet", drop=0, output_steps=1
):
    """Switch a 2-input test config to normalized_delta with known tau."""
    train_config.data.input_steps = 2
    train_config.data.output_steps = output_steps
    train_config.data.loading.num_workers = 0
    with MultitonScope():
        probe = Trainer(train_config)
        channels = probe.prognostic_var_names
        stds = probe.primary_source.statistics(channels).std
    tau = np.linspace(0.01, 0.1, len(channels))
    # Written outside the shared test-data cache that serves as data_root.
    kept = len(channels) - drop
    write_increment_rms(tmp_path / "rms.zarr", channels[:kept], tau[:kept], over)
    source = train_config.data.sources[0]
    source.data_increment_rms_location = LocalLocation(path=tmp_path / "rms.zarr")
    train_config.model.residual = ResidualConfig(scale="increment_rms")
    train_config.loss = TrainConfig.model_validate(train_yaml()).loss
    return channels, torch.tensor(tau / stds, dtype=torch.float32)


@CPU_BACKEND
@TRAINER_CASE
@pytest.mark.parametrize("output_steps", [1, 2], ids=["2in1out", "2in2out_chained"])
def test_trainer_takes_one_scale_from_the_source_and_trains(
    train_config, tmp_path, output_steps
):
    channels, q = normalized_delta_config(
        train_config, tmp_path, output_steps=output_steps
    )
    with MultitonScope():
        trainer = Trainer(train_config)
        residual = trainer.model.residual
        assert isinstance(residual, ResidualHead)
        torch.testing.assert_close(residual.scale, q.repeat(output_steps))
        assert isinstance(trainer.loss_fn, NormalizedDeltaLoss)
        torch.testing.assert_close(
            trainer.loss_fn.loss_scale_per_channel(),
            q.double().square().reciprocal().float(),
        )
        trainer.init_data_loaders(cur_step=train_config.steps[0])
        logs = trainer.train_one_epoch(epoch=1)

    channel_losses = [v for k, v in logs.items() if k.startswith("train/loss/channel/")]
    assert len(channel_losses) == len(channels)
    assert np.isfinite(np.array(channel_losses, dtype=float)).all()


@CPU_BACKEND
@TRAINER_CASE
@pytest.mark.parametrize("over", ["full", None])
def test_increment_rms_not_over_wet_cells_fails_loudly(train_config, tmp_path, over):
    # A full-grid RMS (land counted as zero) is smaller by sqrt(wet fraction)
    # per level; a run given one would train normally with wrong weights.
    normalized_delta_config(train_config, tmp_path, over=over)
    with MultitonScope(), pytest.raises(ValueError, match="over='wet'"):
        Trainer(train_config)


@CPU_BACKEND
@TRAINER_CASE
def test_increment_rms_missing_a_channel_fails_loudly(train_config, tmp_path):
    normalized_delta_config(train_config, tmp_path, drop=1)
    with MultitonScope(), pytest.raises(ValueError, match="No increment RMS"):
        Trainer(train_config)
