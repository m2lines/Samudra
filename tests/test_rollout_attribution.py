# SPDX-FileCopyrightText: 2026 Samudra Authors
# SPDX-License-Identifier: Apache-2.0
"""Rollout attribution diagnostics (experiments/llc-obs-attribution)."""

import runpy
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from samudra.observations.snapshot import LLC_STATE_NAMES
from tests.test_rollout_eval import run, single_thread  # noqa: F401 (fixtures)

SCRIPT = runpy.run_path(
    str(
        Path(__file__).resolve().parents[1]
        / "experiments/llc-obs-attribution/rollout_attribution.py"
    )
)


def attribute(root, config, checkpoint, *extra):
    scale = root / "increment_rms.npz"
    np.savez(
        scale,
        names=np.array(LLC_STATE_NAMES),
        increment_rms=np.full(len(LLC_STATE_NAMES), 0.1),
        over="wet",
        step_hours=6,
    )
    previous = sys.argv
    sys.argv = [
        "rollout_attribution.py", "--config", str(config), "--output", str(root / "out"),
        "--checkpoint", f"a={checkpoint}", "--noise-scale", str(scale), "--days", "2",
        "--obs-origins", "2", "--llc-origins", "1", "--save-origins", "1", *extra,
    ]  # fmt: skip
    try:
        SCRIPT["main"]()
    finally:
        sys.argv = previous
    return pd.read_parquet(root / "out/daily-part-00-of-01.parquet")


def test_every_day_channel_and_origin_is_recorded_with_maps_and_fields(run):
    root, config = run
    daily = attribute(root, config, root / "ckpt.pt")
    per = daily.groupby(["source", "origin"]).size()
    assert (per == 2 * len(LLC_STATE_NAMES)).all()
    assert daily.groupby("source")["origin"].nunique().to_dict() == {"llc": 1, "obs": 2}
    assert np.isfinite(daily.drop(columns=["source", "estimate", "origin", "channel"])).all().all()
    maps = np.load(root / "out/maps-part-00-of-01.npz")
    assert {"a|obs|1|count", "a|llc|1|sq_error_sum"} <= set(maps.files)
    assert maps["a|obs|1|count"].max() == 2  # Both observation origins.
    assert len(list((root / "out/fields").glob("*.npz"))) == 4  # Model + truth, per source.


def test_a_model_that_ignores_its_state_has_no_perturbation_growth(run):
    root, config = run
    saved = torch.load(root / "ckpt.pt", weights_only=False)
    # Zero the step network and its EMA: every prediction is zero, whatever the state.
    for store in (saved["model"], saved["ema"]["ema_params"]):
        for key in store:
            if "evolution" in key and store[key].is_floating_point():
                store[key].zero_()
    torch.save(saved, root / "flat.pt")
    daily = attribute(root, config, root / "flat.pt")
    assert (daily["noise_growth"] == 0).all()
    assert (daily["rms"] == 0).all()
