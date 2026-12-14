# SPDX-FileCopyrightText: 2026 Samudra Authors
# SPDX-License-Identifier: Apache-2.0
"""The scaled residual head in six-hour snapshot training (model.residual)."""

import json
import sys

import numpy as np
import pytest
import torch
import xarray as xr

from samudra.observations import snapshot_increments
from samudra.observations.config import ObservationTrainConfig
from samudra.observations.constants import (
    CONTEXT_CHANNELS,
    OBSERVATION_FORCING_CHANNELS,
)
from samudra.observations.pipeline import train
from samudra.observations.snapshot import LLC_STATE_NAMES, snapshot_objective
from samudra.observations.snapshot_data import SnapshotSources, snapshot_manifest
from samudra.observations.state import TrainingState
from samudra.utils.train import CheckpointPaths
from tests.test_snapshot_runtime import archive, checksum

SLOPES = {"U": 1.0, "V": 2.0, "Theta": 3.0, "Salt": 4.0, "Eta": 5.0}
PREFIXES = {"uo": "U", "vo": "V", "thetao": "Theta", "so": "Salt", "zos": "Eta"}


@pytest.fixture(autouse=True)
def single_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def with_increment_rms(
    cfg: ObservationTrainConfig, root, ssh: str = "llc"
) -> ObservationTrainConfig:
    """The tiny archive's config with its increment RMS written and the head on."""
    path = root / "increment_rms.npz"
    previous = sys.argv
    config = root / "train.yaml"
    config.write_text(json.dumps(cfg.model_dump(mode="json")))  # JSON is YAML.
    sys.argv = ["snapshot_increments", str(config), str(path), "--ssh", ssh]
    try:
        snapshot_increments.main()
    finally:
        sys.argv = previous
    values = cfg.model_dump()
    values["model"]["residual"] = "increment_rms"
    values["data"]["increment_rms"] = {"path": str(path)}
    return ObservationTrainConfig.model_validate(values)


def test_increment_rms_of_linear_trajectories_is_their_slope(tmp_path):
    cfg = archive(tmp_path)
    # Replace the LLC fields with trajectories that change by a known amount per step.
    ds = xr.open_zarr(tmp_path / "llc.zarr").load()
    step = xr.DataArray(np.arange(ds.sizes["time"], dtype="f4"), dims="time")
    for name, slope in SLOPES.items():
        ds[name] = (slope * step * xr.ones_like(ds[name])).astype("f4")
    ds.to_zarr(tmp_path / "linear.zarr", consolidated=True)
    proof_path = tmp_path / "prepared/COMPLETE.json"
    proof = json.loads(proof_path.read_text())
    proof["llc_metadata_sha256"] = checksum(tmp_path / "linear.zarr/.zmetadata")
    proof_path.write_text(json.dumps(proof))
    cfg = ObservationTrainConfig.model_validate(
        {**cfg.model_dump(), "data": {**cfg.data.model_dump(), "llc": "linear.zarr"}}
    )
    sources = SnapshotSources(cfg, torch.device("cpu"))
    start, end = map(np.datetime64, proof["splits"]["llc"]["train"])
    tau, pairs = snapshot_increments.increment_rms(sources, start, end)
    assert pairs == 30 * 4 - 1
    expected = [SLOPES[PREFIXES[name.split("_")[0]]] for name in LLC_STATE_NAMES]
    np.testing.assert_allclose(tau, expected, rtol=1e-6)


def test_observed_ssh_scale_is_the_daily_change_over_steps_per_day(tmp_path):
    """Observed SSH that rises 0.08 m a day changes 0.02 m per six-hour step."""
    cfg = archive(tmp_path)
    proof_path = tmp_path / "prepared/COMPLETE.json"
    proof = json.loads(proof_path.read_text())
    start, end = map(np.datetime64, proof["splits"]["obs"]["train"])
    for i, day in enumerate(np.arange(start, end)):
        relative = f"adt/2011/{day}.npz"
        values = np.full((1, 4, 8), 0.08 * i, dtype="f4")
        values[..., 0, 0] = np.nan
        np.savez(tmp_path / "daily" / relative, values=values)
        proof["surface_shards"][relative] = checksum(tmp_path / "daily" / relative)
    proof_path.write_text(json.dumps(proof))
    cfg = with_increment_rms(cfg, tmp_path, ssh="observations")
    with np.load(cfg.data.local_path("increment_rms", cfg.experiment)) as saved:
        zos = saved["increment_rms"][LLC_STATE_NAMES.index("zos")]
        assert str(saved["zos_source"]) == "observations"
    np.testing.assert_allclose(zos, 0.02, rtol=1e-6)


def test_a_network_that_predicts_no_change_persists_the_state(tmp_path):
    cfg = with_increment_rms(archive(tmp_path), tmp_path)
    sources = SnapshotSources(cfg, torch.device("cpu"))
    residual = cfg.model.build(LLC_STATE_NAMES, sources.obs.increment_scale)
    whole = cfg.model.model_copy(update={"residual": None}).build(LLC_STATE_NAMES)
    states = torch.randn(1, 2, len(LLC_STATE_NAMES), 4, 8)
    forcing = torch.randn(1, 3, OBSERVATION_FORCING_CHANNELS, 4, 8)
    contexts = torch.randn(1, 3, CONTEXT_CHANNELS, 4, 8)
    mask = sources.obs.mask
    for model in (residual, whole):
        with torch.no_grad():
            for parameter in model.evolution.parameters():
                parameter.zero_()
        model.eval()
    predictions, _ = residual.continue_forecast(
        states, forcing, contexts, mask, task="llc"
    )
    persisted = (states[:, -1] * mask).unsqueeze(1).expand_as(predictions)
    torch.testing.assert_close(predictions, persisted, rtol=0, atol=0)
    predictions, _ = whole.continue_forecast(
        states, forcing, contexts, mask, task="llc"
    )
    assert not predictions.any()


def test_whole_state_and_residual_checkpoints_do_not_cross_load(tmp_path):
    cfg = with_increment_rms(archive(tmp_path), tmp_path)
    scale = SnapshotSources(cfg, torch.device("cpu")).obs.increment_scale
    residual = cfg.model.build(LLC_STATE_NAMES, scale)
    whole = cfg.model.model_copy(update={"residual": None}).build(LLC_STATE_NAMES)
    with pytest.raises(RuntimeError, match="residual"):
        whole.load_state_dict(residual.state_dict())
    with pytest.raises(RuntimeError, match="residual"):
        residual.load_state_dict(whole.state_dict())


def test_residual_training_resumes_exactly(tmp_path):
    cfg = with_increment_rms(archive(tmp_path), tmp_path)
    manifest = snapshot_manifest(cfg)
    assert "increment_rms_sha256" in manifest

    def run(output, *, stop_after=None, restore=None):
        torch.manual_seed(73)
        sources = SnapshotSources(cfg, torch.device("cpu"))
        model = cfg.model.build(LLC_STATE_NAMES, sources.obs.increment_scale)
        optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.learning_rate)
        state = TrainingState(model, optimizer, sources.names, config=cfg)
        if restore is not None:
            state.restore(restore, manifest)
        output.mkdir(exist_ok=True)
        train(
            cfg,
            state,
            sources,
            output,
            manifest,
            lambda _: {cfg.selection_metric: 1.0},
            lambda _: None,
            stop_after=stop_after,
        )
        return state

    full = run(tmp_path / "full")
    run(tmp_path / "resumed", stop_after=2)
    resumed = run(
        tmp_path / "resumed",
        restore=CheckpointPaths(tmp_path / "resumed").latest_checkpoint_path,
    )
    assert full.updates == resumed.updates == 4
    for key, value in full.model.state_dict().items():
        if key.endswith("_extra_state"):
            continue
        torch.testing.assert_close(
            value, resumed.model.state_dict()[key], rtol=0, atol=0
        )


@pytest.mark.parametrize("source", ["llc", "obs"])
def test_forecast_losses_are_compared_in_the_heads_units(tmp_path, monkeypatch, source):
    """Errors are divided by the loss scale; initializer terms are not."""
    cfg = with_increment_rms(archive(tmp_path), tmp_path)
    sources = SnapshotSources(cfg, torch.device("cpu"))
    model = cfg.model.build(LLC_STATE_NAMES, sources.obs.increment_scale).eval()
    origin = sources.fresh_origin(source, np.random.default_rng(3))
    sample = sources.load(source, origin)

    def parts(scale: float, units: str = "head") -> dict[str, torch.Tensor]:
        ones = torch.full((len(LLC_STATE_NAMES),), scale)
        monkeypatch.setattr(model, "loss_scale", lambda: ones)
        assert cfg.snapshot is not None
        task = cfg.snapshot.model_copy(update={"forecast_loss_units": units})
        with torch.no_grad():
            return snapshot_objective(model, sample, sources.obs.area, source, 9, task)[
                1
            ]

    unit, doubled = parts(1.0), parts(2.0)
    torch.testing.assert_close(doubled["forecast"], unit["forecast"] / 4)
    torch.testing.assert_close(doubled["completion"], unit["completion"])
    # Scored in state units, the head's scale no longer weighs the channels.
    torch.testing.assert_close(parts(2.0, "state")["forecast"], unit["forecast"])
