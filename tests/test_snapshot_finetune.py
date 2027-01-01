# SPDX-FileCopyrightText: 2026 Samudra Authors
# SPDX-License-Identifier: Apache-2.0
"""Multi-step fine-tuning: longer training windows, started from a parent's weights."""

import pydantic
import pytest
import torch

from samudra.observations.config import ObservationTrainConfig
from samudra.observations.pipeline import train
from samudra.observations.snapshot import LLC_STATE_NAMES, SnapshotTaskConfig
from samudra.observations.snapshot_data import SnapshotSources, snapshot_manifest
from samudra.observations.state import TrainingState
from samudra.utils.ema import EMATracker
from samudra.utils.train import CheckpointPaths
from tests.test_snapshot_runtime import archive


@pytest.fixture(autouse=True)
def single_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def variant(cfg: ObservationTrainConfig, **changes) -> ObservationTrainConfig:
    values = cfg.model_dump()
    snapshot = changes.pop("snapshot", {})
    values["snapshot"] = {**values["snapshot"], **snapshot}
    return ObservationTrainConfig.model_validate({**values, **changes})


def run(cfg, output, *, finetune_from=None) -> TrainingState:
    """Train cfg's updates in output, optionally starting from a parent checkpoint."""
    torch.manual_seed(73)
    sources = SnapshotSources(cfg, torch.device("cpu"))
    model = cfg.model.build(LLC_STATE_NAMES)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.learning_rate)
    state = TrainingState(model, optimizer, sources.names, config=cfg)
    manifest = snapshot_manifest(cfg)
    if finetune_from is not None:
        state.start_finetune(finetune_from, manifest)
    output.mkdir()
    train(
        cfg,
        state,
        sources,
        output,
        manifest,
        lambda _: {cfg.selection_metric: 1.0},
        lambda _: None,
    )
    return state


def test_training_windows_must_be_whole_days():
    with pytest.raises(pydantic.ValidationError, match="whole days"):
        SnapshotTaskConfig(forecast_steps=14)


def test_validation_scores_72_hours_whatever_the_training_window(tmp_path):
    base = archive(tmp_path)
    longer = variant(base, snapshot={"forecast_steps": 40})
    short = SnapshotSources(base, torch.device("cpu"))
    long = SnapshotSources(longer, torch.device("cpu"))
    for source in ("llc", "obs"):
        assert (
            long.origins[source, "validation"] == short.origins[source, "validation"]
        ).all()
        origin = int(long.origins[source, "train"][0])
        assert long.load(source, origin)["surface"].shape[1] == 29 + 40
    model = longer.model.build(LLC_STATE_NAMES).eval()
    assert long.validate(model, 1) == short.validate(model, 1)


def test_finetune_starts_from_the_parents_averaged_weights_and_nothing_else(tmp_path):
    parent_cfg = archive(tmp_path)
    parent = run(parent_cfg, tmp_path / "parent")
    checkpoint = CheckpointPaths(tmp_path / "parent").latest_checkpoint_path
    child_cfg = variant(
        parent_cfg,
        snapshot={"forecast_steps": 16},
        learning_rate=1e-5,
        main_updates=2,
        finetune={"from_ckpt": str(checkpoint)},
    )
    sources = SnapshotSources(child_cfg, torch.device("cpu"))
    model = child_cfg.model.build(LLC_STATE_NAMES)
    optimizer = torch.optim.AdamW(model.parameters(), lr=child_cfg.learning_rate)
    child = TrainingState(model, optimizer, sources.names, config=child_cfg)
    child.start_finetune(checkpoint, snapshot_manifest(child_cfg))

    averaged = child_cfg.model.build(LLC_STATE_NAMES)
    averaged.load_state_dict(parent.model.state_dict())
    EMATracker.from_state(parent.ema.get_state(True), averaged).copy_to(averaged)
    for key, value in averaged.state_dict().items():
        torch.testing.assert_close(value, model.state_dict()[key], rtol=0, atol=0)
    assert child.updates == 0 and not child.optimizer.state
    assert int(child.ema.num_updates) == 0

    # The longer windows train: two updates on 16-step forecasts move the weights.
    trained = run(child_cfg, tmp_path / "child", finetune_from=checkpoint)
    assert trained.updates == 2
    assert any(
        not torch.equal(value, averaged.state_dict()[key])
        for key, value in trained.model.state_dict().items()
        if value.is_floating_point()
    )


def test_finetune_refuses_a_parent_with_another_architecture(tmp_path):
    parent_cfg = archive(tmp_path)
    run(parent_cfg, tmp_path / "parent")
    checkpoint = CheckpointPaths(tmp_path / "parent").latest_checkpoint_path
    values = parent_cfg.model_dump()
    values["model"]["evolution_backbone"]["ch_width"] = [8]
    values["finetune"] = {"from_ckpt": str(checkpoint)}
    child_cfg = ObservationTrainConfig.model_validate(values)
    sources = SnapshotSources(child_cfg, torch.device("cpu"))
    model = child_cfg.model.build(LLC_STATE_NAMES)
    optimizer = torch.optim.AdamW(model.parameters())
    state = TrainingState(model, optimizer, sources.names, config=child_cfg)
    with pytest.raises(ValueError, match="architecture differs"):
        state.start_finetune(checkpoint, snapshot_manifest(child_cfg))
