# SPDX-FileCopyrightText: 2026 Samudra Authors
#
# SPDX-License-Identifier: Apache-2.0

"""Checks of the pure JEPA experiment (``samudra.jepa``) on a tiny synthetic OM4 store."""

import csv
import importlib.resources
import json
import sys
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest
import torch
import xarray as xr

from samudra.cli import main as samudra_main
from samudra.config_base import resolve_config_path
from samudra.jepa import train as jepa_train
from samudra.jepa.config import (
    HeatResponseConfig,
    JEPADataConfig,
    JEPALossConfig,
    JEPAModelConfig,
    PureJEPAEvalConfig,
    PureJEPATrainConfig,
    ReplayConfig,
    ResponseEvalConfig,
)
from samudra.jepa.data import (
    FORCING,
    LAYOUT,
    LEVELS,
    N_FIELDS,
    PENTADS,
    Cache,
    Windows,
    contiguous_starts,
    prepare_cache,
)
from samudra.jepa.evaluate import evaluate
from samudra.jepa.model import Geometry, PureJEPA, channel_norm, load_checkpoint
from samudra.jepa.objective import ContentScales, objective
from samudra.jepa.replay import Replay
from samudra.jepa.train import free_selection, train

H, W, T = 8, 16, 200
# Frames: training 0..109 without 20..24, selection 110..119, the rest held out.
TRAIN_END, EXCLUDED, SELECTION_END = 109, (20, 24), 119
CPU = torch.device("cpu")


def write_om4(
    path: Path,
    *,
    compact: bool = False,
    late_scale: float = 1.0,
    grid_type: str = "gaussian",
) -> None:
    """Write a tiny OM4-like store.

    ``compact`` stacks the levels (``thetao(time, lev, y, x)``, ``wetmask``)
    instead of one variable per level. ``late_scale`` multiplies every frame
    after the training period.
    """
    rng = np.random.default_rng(0)
    time = xr.date_range(
        "2000-01-03", periods=T, freq="5D", calendar="julian", use_cftime=True
    )
    wet = np.ones((LEVELS, H, W), bool)
    wet[:, 0, :3] = False  # land at every level
    wet[10:, 1] = False  # shallow row: masks nest with depth
    season = np.sin(2 * np.pi * np.arange(T) / PENTADS)
    late = np.where(np.arange(T) > TRAIN_END, late_scale, 1.0)

    def field(shape: tuple[int, ...], mask: np.ndarray) -> np.ndarray:
        scale = (season * late).reshape(T, *[1] * len(shape))
        values = (
            3.0
            + scale
            + 0.3 * late.reshape(scale.shape) * rng.standard_normal((T, *shape))
        )
        return np.where(mask, values, np.nan).astype(np.float32)

    data: dict[str, tuple[tuple[str, ...], np.ndarray]] = {}
    for name in ("uo", "vo", "thetao", "so"):
        values = field((LEVELS, H, W), wet)
        if compact:
            data[name] = (("time", "lev", "y", "x"), values)
        else:
            for k in range(LEVELS):
                data[f"{name}_{k}"] = (("time", "y", "x"), values[:, k])
    for name in ("zos", *FORCING):
        data[name] = (("time", "y", "x"), field((H, W), wet[0]))
    if compact:
        data["wetmask"] = (("lev", "y", "x"), wet)
    else:
        for k in range(LEVELS):
            data[f"mask_{k}"] = (("y", "x"), wet[k])
    coords = {
        "time": time,
        "y": np.linspace(-80, 80, H),
        "x": np.linspace(0, 360, W, endpoint=False) + 360 / W / 2,
    }
    if compact:
        coords["lev"] = np.array(LAYOUT.depth_levels)
    xr.Dataset(data, coords=coords, attrs={"grid_type": grid_type}).to_zarr(path)


def data_config(root: Path, **store) -> JEPADataConfig:
    """Write a store under ``root`` and describe the split used by every test."""
    root.mkdir()
    write_om4(root / "OM4.zarr", **store)
    times = [
        t.strftime("%Y-%m-%d")
        for t in xr.date_range(
            "2000-01-03", periods=T, freq="5D", calendar="julian", use_cftime=True
        )
    ]
    return JEPADataConfig.model_validate(
        dict(
            data_location=str(root / "OM4.zarr"),
            cache_dir=root / "cache",
            train_start=times[0],
            train_end=times[TRAIN_END],
            excluded=(times[EXCLUDED[0]], times[EXCLUDED[1]]),
            selection_end=times[SELECTION_END],
        )
    )


@pytest.fixture(scope="module")
def data_cfg(tmp_path_factory) -> JEPADataConfig:
    """A prepared cache of the tiny store, shared by the tests of this module."""
    cfg = data_config(tmp_path_factory.mktemp("jepa") / "flat")
    prepare_cache(cfg)
    return cfg


def tiny_model() -> JEPAModelConfig:
    return JEPAModelConfig(
        latent_channels=8,
        encoder_width=16,
        predictor_widths=(16, 16, 16),
        predictor_blocks_per_level=1,
        predictor_core_dilations=[1, 2],
        decoder_width=16,
        decoder_blocks=2,
    )


def train_cfg(data_cfg, tmp_path, **kw) -> PureJEPATrainConfig:
    base = dict(
        name="tiny",
        output_dir=tmp_path / "runs",
        data=data_cfg,
        model=tiny_model(),
        rollout_steps=3,
        batch_size=2,
        batches_per_epoch=2,
        epochs=1,
        selection_lead_steps=[2, 4],
        num_workers=0,
        checkpoint_steps=False,
        backend="cpu",
    )
    return PureJEPATrainConfig(**(base | kw))


def batch(cache, starts, steps) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    a, f, ph = (np.stack(x) for x in zip(*[cache.window(s, steps) for s in starts]))
    return torch.as_tensor(a), torch.as_tensor(f), torch.as_tensor(ph)


def test_prepared_cache_layout(data_cfg):
    cache = Cache(data_cfg)
    assert cache.anchors.shape == (T, N_FIELDS, H, W)
    assert cache.forcing.shape == (T, len(FORCING), H, W)
    assert np.isfinite(cache.anchors).all() and np.isfinite(cache.forcing).all()
    land = cache.geometry["mask"] == 0
    assert land.any() and not cache.anchors[:, land].any()
    assert not cache.forcing[:, :, land[0]].any()
    # anomalies are in units of the training std of each channel
    wet = cache.geometry["mask"] * cache.geometry["area"]
    train = np.asarray(cache.anchors[cache.train_indices], dtype=np.float64)
    variance = ((train**2).mean(0) * wet).sum((-2, -1)) / wet.sum((-2, -1))
    assert 0.02 < variance.min() and variance.max() < 1.0
    assert cache.meta["source"] == str(data_cfg.resolved_data_location())
    assert cache.geometry["dz"].tolist() == list(LAYOUT.depth_thickness)


def test_statistics_use_training_frames_only(data_cfg, tmp_path):
    """Changing frames after the training period changes no statistic."""
    other_cfg = data_config(tmp_path / "late", late_scale=3.0)
    prepare_cache(other_cfg)
    cache, other = Cache(data_cfg), Cache(other_cfg)
    assert cache.meta["stats"] == other.meta["stats"]
    for name in ("climatology.npy", "hfds_climatology.npy"):
        np.testing.assert_array_equal(
            np.load(cache.root / name), np.load(other.root / name)
        )
    np.testing.assert_array_equal(
        cache.anchors[: TRAIN_END + 1], other.anchors[: TRAIN_END + 1]
    )
    assert not np.array_equal(
        cache.anchors[TRAIN_END + 1 :], other.anchors[TRAIN_END + 1 :]
    )


def test_compact_store_gives_the_same_cache(data_cfg, tmp_path):
    """A store with stacked levels and a stacked wet mask is read like a flat one."""
    compact_cfg = data_config(tmp_path / "compact", compact=True)
    prepare_cache(compact_cfg)
    cache, compact = Cache(data_cfg), Cache(compact_cfg)
    np.testing.assert_array_equal(cache.anchors, compact.anchors)
    np.testing.assert_array_equal(cache.forcing, compact.forcing)
    np.testing.assert_array_equal(cache.geometry["mask"], compact.geometry["mask"])
    assert cache.meta["stats"] == compact.meta["stats"]


def test_prepare_requires_every_pentad_in_training(tmp_path):
    cfg = data_config(tmp_path / "short")
    cfg = cfg.model_copy(update=dict(train_end=cfg.excluded[0]))
    with pytest.raises(ValueError, match="pentad"):
        prepare_cache(cfg)


def test_prepare_rejects_a_curvilinear_grid(tmp_path):
    cfg = data_config(tmp_path / "tripolar", grid_type="tripolar")
    with pytest.raises(ValueError, match="rectilinear"):
        prepare_cache(cfg)


def test_split_and_contiguous_starts(data_cfg):
    cache = Cache(data_cfg)
    assert len(cache.train_indices) == TRAIN_END + 1 - 5
    assert list(cache.selection_indices) == list(
        range(TRAIN_END + 1, SELECTION_END + 1)
    )
    starts = contiguous_starts(cache.train_indices, 1, 3)
    assert 16 in starts and 17 not in starts and 25 not in starts and 26 in starts
    assert len(Windows(cache, cache.train_indices, 3)) == len(starts)
    with pytest.raises(ValueError, match="date split"):
        Cache(
            data_cfg.model_copy(update=dict(train_end=str(cache.times[TRAIN_END - 1])))
        )
    past = Cache(data_cfg.model_copy(update=dict(train_past_selection=True)))
    assert list(past.train_indices[-2:]) == [T - 2, T - 1]
    assert SELECTION_END not in past.train_indices


def test_channel_norm_fixes_scale():
    z = channel_norm(torch.randn(2, 8, 4, 4) * 50)
    assert torch.allclose(z.square().mean(1), torch.ones(2, 4, 4), atol=1e-3)


def test_step_shapes(data_cfg):
    cache = Cache(data_cfg)
    model = PureJEPA(tiny_model(), Geometry.from_cache(cache))
    a, f, ph = batch(cache, [10, 30], 2)
    state = model.initialize(a[:, 0], a[:, 1])
    fields, state = model.step(state, (f[:, 0], f[:, 1], f[:, 2]), ph[:, 2])
    assert fields.shape == (2, N_FIELDS, H, W)
    assert state[0].shape == state[1].shape == (2, 8, H, W)


def test_physics_terms_do_not_train_the_decoder(data_cfg, tmp_path):
    """Heat-response and layer losses shape the latent dynamics only (frozen decoder)."""
    loss = JEPALossConfig(
        latent=0,
        readout=0,
        vicreg_variance=0,
        vicreg_covariance=0,
        layer_heat=1.0,
        heat_response=HeatResponseConfig(weight=1.0, rows=1),
    )
    cfg = train_cfg(data_cfg, tmp_path, loss=loss)
    cache = Cache(data_cfg)
    model = PureJEPA(cfg.model, Geometry.from_cache(cache))
    model.embedding_head.weight.data.normal_()  # zero-initialized head would block the predictor
    a, f, ph = batch(cache, [10, 30], cfg.rollout_steps)
    total, parts, _ = objective(
        model, a, f, ph, cfg, ContentScales.from_cache(cache, model)
    )
    total.backward()
    assert np.isfinite(parts["heat_gain"])
    assert all(q.grad is None or not q.grad.any() for q in model.decoder.parameters())
    assert any(
        q.grad is not None and q.grad.any() for q in model.predictor.parameters()
    )


def test_readout_does_not_train_the_encoder(data_cfg, tmp_path):
    loss = JEPALossConfig(latent=0, readout=1.0, vicreg_variance=0, vicreg_covariance=0)
    cfg = train_cfg(data_cfg, tmp_path, loss=loss)
    cache = Cache(data_cfg)
    model = PureJEPA(cfg.model, Geometry.from_cache(cache))
    total, _, _ = objective(model, *batch(cache, [10, 30], cfg.rollout_steps), cfg)
    total.backward()
    assert all(q.grad is None or not q.grad.any() for q in model.encoder.parameters())
    assert any(q.grad is not None and q.grad.any() for q in model.decoder.parameters())


def test_replay_lifecycle(data_cfg, tmp_path):
    rc = ReplayConfig(
        buffer_size=3, windows_per_rank=1, advance_steps=2, lead_cap_steps=5
    )
    cfg = train_cfg(data_cfg, tmp_path, replay=rc)
    cache = Cache(data_cfg)
    model = PureJEPA(cfg.model, Geometry.from_cache(cache))
    replay = Replay(cache, cache.train_indices, rc, cfg.rollout_steps, seed=0)
    replay.fill(model, CPU)
    leads = []
    for _ in range(12):
        slots, state, ra, rf, rph = replay.sample(CPU)
        a, f, ph = batch(cache, [10], cfg.rollout_steps)
        _, _, kept = objective(
            model,
            torch.cat((a, ra)),
            torch.cat((f, rf)),
            torch.cat((ph, rph)),
            cfg,
            None,
            state,
            rc.advance_steps,
        )
        assert kept is not None and kept[0].shape == (1, 8, H, W)
        replay.update(slots, kept, model, CPU)
        leads.append(max(e["lead"] for e in replay.entries))
    assert max(leads) == 2  # 0 -> 2, then reseeded: 2 + 2 * 2 > cap 5


def test_train_resume_and_evaluate(data_cfg, tmp_path, monkeypatch):
    cfg = train_cfg(
        data_cfg,
        tmp_path,
        epochs=2,
        replay=ReplayConfig(buffer_size=2, lead_cap_steps=5, advance_steps=2),
    )
    out = cfg.run_dir
    # the run is interrupted in its second epoch, after the first checkpoint
    calls = []

    def interrupted_selection(*args, **kwargs) -> float:
        calls.append(1)
        if len(calls) == 2:
            raise KeyboardInterrupt
        return 2.0

    monkeypatch.setattr(jepa_train, "free_selection", interrupted_selection)
    with pytest.raises(KeyboardInterrupt):
        train(cfg)
    monkeypatch.undo()
    assert not (out / "training_complete.json").exists()
    with pytest.raises(FileExistsError):
        train(cfg)
    resumed = cfg.model_copy(update=dict(resume=True))
    for change in (dict(epochs=3), dict(rollout_steps=4)):
        with pytest.raises(ValueError, match="Resume configuration changed"):
            train(resumed.model_copy(update=change))
    train(resumed)
    assert PureJEPATrainConfig.from_yaml(out / "config.yaml") == resumed
    with (out / "history.csv").open() as rows:
        history = list(csv.DictReader(rows))
    assert [row["epoch"] for row in history] == ["1", "2"]
    # the cosine schedule goes on where it stopped and ends at the minimum
    rates = [float(row["lr"]) for row in history]
    assert cfg.learning_rate > rates[0] > rates[1]
    assert rates[1] == pytest.approx(cfg.min_learning_rate)
    assert json.loads((out / "training_complete.json").read_text())[
        "selected_epoch"
    ] in (1, 2)

    cache = Cache(data_cfg)
    model, ck = load_checkpoint(out / "best.pt", cache, CPU)
    assert ck["config"]["name"] == "tiny"
    times = cache.times
    ecfg = PureJEPAEvalConfig(
        data=data_cfg,
        checkpoints={"tiny": out / "best.pt"},
        output=tmp_path / "scorecard.json",
        holdout_start=times[122],
        holdout_end=times[199],
        short_lead_days=[5, 20],
        short_lead_starts=[times[125], times[150]],
        response=ResponseEvalConfig(start=times[150], end=times[199]),
        backend="cpu",
    )
    res = evaluate(ecfg)["tiny"]
    assert json.loads(ecfg.output.read_text())["tiny"] == res
    assert len(res["yearly_sst_map_mae"]) == 1 and np.isfinite(res["sst_mean_map_mae"])
    assert set(res["short"]) == {"5d", "20d"}
    assert np.isfinite(res["response"]["gain"]) and res["response"]["expected_ZJ"] > 0


def test_training_refuses_what_it_would_otherwise_shrink(data_cfg, tmp_path):
    cache = Cache(data_cfg)
    with pytest.raises(ValueError, match="too few"):
        train(train_cfg(data_cfg, tmp_path, batches_per_epoch=1000))
    assert not (tmp_path / "runs" / "tiny" / "last.pt").exists()
    cfg = train_cfg(data_cfg, tmp_path)
    model = PureJEPA(cfg.model, Geometry.from_cache(cache))
    with pytest.raises(ValueError, match="selection frames"):
        free_selection(model, cache, cache.selection_indices, [1000], CPU)
    rows = JEPALossConfig(heat_response=HeatResponseConfig(rows=3))
    with pytest.raises(ValueError, match="heat_response.rows"):
        objective(
            model,
            *batch(cache, [10, 30], cfg.rollout_steps),
            train_cfg(data_cfg, tmp_path, loss=rows),
        )
    with pytest.raises(ValueError, match="advance_steps"):
        train_cfg(data_cfg, tmp_path, replay=ReplayConfig(advance_steps=4))
    with pytest.raises(ValueError, match="No checkpoints"):
        evaluate(
            PureJEPAEvalConfig(
                data=data_cfg, output=tmp_path / "s.json", short_lead_starts=[]
            )
        )


def test_short_leads_must_be_whole_steps(data_cfg, tmp_path):
    with pytest.raises(ValueError, match="multiples of 5"):
        PureJEPAEvalConfig(
            data=data_cfg,
            checkpoints={},
            output=tmp_path / "scorecard.json",
            short_lead_days=[7],
            short_lead_starts=[],
        )


PRESETS = sorted(
    p.name
    for p in (
        Path(str(importlib.resources.files("samudra"))) / "configs" / "pure_jepa_om4"
    ).glob("*.yaml")
    if p.name != "data.yaml"
)


@pytest.mark.parametrize("name", PRESETS)
def test_presets_validate(name):
    path = resolve_config_path(f"pure_jepa_om4/{name}")
    cls = PureJEPAEvalConfig if name == "scorecard.yaml" else PureJEPATrainConfig
    cfg = cls.from_yaml(path)
    if isinstance(cfg, PureJEPATrainConfig):
        assert cfg.name == name.removesuffix(".yaml").upper()


def test_jepa_command_preserves_subcommand_config_and_overrides(monkeypatch):
    seen = []
    module = ModuleType("samudra.jepa.__main__")
    module.main = lambda: seen.append(sys.argv.copy())  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, module.__name__, module)
    monkeypatch.setattr(
        sys,
        "argv",
        ["samudra", "jepa", "train", "pure_jepa_om4/pj1.yaml", "--epochs", "2"],
    )
    samudra_main()
    assert seen == [
        ["samudra jepa", "train", "pure_jepa_om4/pj1.yaml", "--epochs", "2"]
    ]


def test_jepa_prepare_command_builds_the_cache(tmp_path, monkeypatch):
    from samudra.jepa.__main__ import main as jepa_main

    cfg = data_config(tmp_path / "cli")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "samudra jepa",
            "prepare",
            "pure_jepa_om4/pj1.yaml",
            "--data",
            json.dumps(cfg.model_dump(mode="json")),
        ],
    )
    jepa_main()
    assert Cache(cfg).anchors.shape == (T, N_FIELDS, H, W)
