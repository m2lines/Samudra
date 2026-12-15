# SPDX-FileCopyrightText: 2026 Samudra Authors
# SPDX-License-Identifier: Apache-2.0
"""Thirty-day rollout scoring of saved checkpoints (experiments/llc-obs-spike-diagnosis)."""

import json
import runpy
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
import yaml

from samudra.observations.snapshot import LLC_STATE_NAMES
from samudra.observations.snapshot_data import SnapshotSources, snapshot_manifest
from samudra.observations.state import TrainingState
from tests.test_snapshot_runtime import archive

MERGE = runpy.run_path(
    str(
        Path(__file__).resolve().parents[1]
        / "experiments/llc-obs-spike-diagnosis/merge_rollouts.py"
    )
)
SCRIPT = runpy.run_path(
    str(
        Path(__file__).resolve().parents[1]
        / "experiments/llc-obs-spike-diagnosis/rollout_eval.py"
    )
)


@pytest.fixture(autouse=True)
def single_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


@pytest.fixture
def run(tmp_path):
    """A checkpoint whose EMA differs from its raw weights, and its logged validation."""
    cfg = archive(tmp_path)
    config = tmp_path / "train.yaml"
    config.write_text(yaml.safe_dump(cfg.model_dump(mode="json")))
    torch.manual_seed(5)
    sources = SnapshotSources(cfg, torch.device("cpu"))
    model = cfg.model.build(LLC_STATE_NAMES)
    state = TrainingState(
        model, torch.optim.AdamW(model.parameters()), sources.names, config=cfg
    )
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.add_(0.05 * torch.randn_like(parameter))
    state.save(tmp_path / "ckpt.pt", snapshot_manifest(cfg))
    with state.averaged_model():
        logged = sources.validate(model, cfg.validation_examples)
    metrics = tmp_path / "metrics.jsonl"
    metrics.write_text(json.dumps({"updates": state.updates, **logged}) + "\n")
    return tmp_path, config


def evaluate(argv):
    previous = sys.argv
    sys.argv = ["rollout_eval.py", *argv]
    try:
        SCRIPT["main"]()
    finally:
        sys.argv = previous


def test_check_reproduces_logged_validation_from_ema_weights(run):
    root, config = run
    evaluate(
        ["--config", str(config), "--output", str(root / "check"),
         "--checkpoint", f"a={root / 'ckpt.pt'}",
         "--check", f"a={root / 'metrics.jsonl'}"]
    )  # fmt: skip
    manifest = json.loads((root / "check/manifest-part-00-of-01.json").read_text())
    assert manifest["check"]["a"]["max_relative_difference"] < 1e-5


def test_rollout_scores_every_day_channel_and_estimate(run, monkeypatch):
    root, config = run
    # The tiny archive has no previous year; a 20-day lag keeps the same-season
    # baseline inside its training split.
    monkeypatch.setattr(SCRIPT["LLCMeans"], "LAG", np.timedelta64(20, "D"))
    # Its states are six-hourly, not hourly, so sample on six-hour multiples.
    monkeypatch.setattr(SCRIPT["LLCMeans"], "ANNUAL_HOURS", 54)
    monkeypatch.setattr(SCRIPT["LLCMeans"], "SEASON_HOURS", 30)
    # One January of training observations: widen the climatology to reach February.
    monkeypatch.setattr(SCRIPT["ObservedClimatology"], "HALF_WIDTH", 30)
    for shard in ("0/2", "1/2"):
        evaluate(
            ["--config", str(config), "--output", str(root / "out"),
             "--checkpoint", f"a={root / 'ckpt.pt'}", "--days", "2",
             "--obs-origins", "3", "--llc-origins", "2", "--shard", shard]
        )  # fmt: skip
    scores = pd.concat(
        pd.read_csv(p) for p in sorted((root / "out").glob("scores-*.csv.gz"))
    )
    assert np.isfinite(scores["mse_normalized"]).all()
    assert scores.groupby("source")["origin"].nunique().to_dict() == {
        "llc": 2,
        "obs": 3,
    }
    expected = {
        "obs": {"a", "persistence", "climatology", "anomaly_persistence"},
        "llc": {"a", "persistence", "annual_mean", "same_season_last_year"},
    }
    for source, estimates in expected.items():
        rows = scores[scores["source"] == source]
        assert set(rows["estimate"]) == estimates
        channels = 2 if source == "obs" else len(LLC_STATE_NAMES)
        per = rows.groupby(["estimate", "origin"]).size()
        assert (per == 2 * channels).all()  # Two daily leads, every channel.
    assert set(scores["lead_hours"]) == {24, 48}
    previous = sys.argv
    sys.argv = ["merge_rollouts.py", str(root / "out")]
    try:
        MERGE["main"]()
    finally:
        sys.argv = previous
    merged = pd.read_parquet(root / "out/rollout_scores.parquet")
    assert len(merged) == len(scores)


def test_checkpoints_from_before_a_defaulted_field_load_and_others_do_not(run):
    root, config = run
    saved = torch.load(root / "ckpt.pt", weights_only=False)
    cfg = SCRIPT["ObservationTrainConfig"].model_validate(
        yaml.safe_load(config.read_text())
    )
    preparation = saved["manifest"]["preparation_sha256"]
    older = root / "older.pt"
    del saved["manifest"]["config"]["model"]["residual"]  # Added after the run.
    torch.save(saved, older)
    SCRIPT["averaged_model"](cfg, older, preparation, None)
    other = root / "other.pt"
    saved["manifest"]["config"]["snapshot"]["forecast_loss_units"] = "state"
    torch.save(saved, other)
    with pytest.raises(ValueError, match="config snapshot differs"):
        SCRIPT["averaged_model"](cfg, other, preparation, None)
