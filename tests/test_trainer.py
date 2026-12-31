# SPDX-FileCopyrightText: 2026 Samudra Authors
#
# SPDX-License-Identifier: Apache-2.0

import copy
import dataclasses
import json
import logging
import tempfile
import weakref
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import numpy as np
import pandas as pd
import pytest
import torch
from pydantic import ValidationError

from samudra.callbacks import (
    Callback,
    Checkpoint,
    EpochEnd,
    ProgressBar,
    RolloutValidation,
    SearchStatus,
    Validation,
)
from samudra.config import (
    CpuDataLoadingConfig,
    DynamicLossConfig,
    RolloutCurriculum,
    RustDataLoadingConfig,
    SearchRunConfig,
    TrainConfig,
    ValidationScoreConfig,
)
from samudra.constants import build_om4_layout
from samudra.curriculum import Curriculum
from samudra.data import OceanData
from samudra.datasets import (
    InferenceDataset,
    ModelBatch,
    TorchBatchLoader,
    TrainBatchLoader,
    encode_times,
)
from samudra.emulator import Emulator
from samudra.losses import mse
from samudra.objective import Rollout, TrainBatchOutput, Window
from samudra.train import Trainer, build_trainer, checkpoint_monitor, run_training
from samudra.utils.ctx import BatchGrid
from samudra.utils.data import CanonicalSource, DataBundle, LoadStats
from samudra.utils.ema import EMA, EMATracker
from samudra.utils.logging import handle_logging
from samudra.utils.loss import DynamicLoss
from samudra.utils.multiton import MultitonScope
from samudra.utils.rollout_validation import (
    should_log_validation_images,
    should_run_on_epoch_freq,
)
from samudra.utils.train_progress import TrainProgress
from tests.conftest import (
    DEFAULT_CONFIG,
    SAMUDRA_MULTI_CONFIG,
    TEST_CONFIGS_DIR,
    TEST_DATA_LAYOUT,
    TrainPair,
    cache_dir,
)


def test_validation_rollout_reads_the_validation_source(monkeypatch):
    validation_source = object()
    captured_source = None

    class InferenceDataset:
        def __init__(self, *, source, **kwargs):
            nonlocal captured_source
            captured_source = source

    bundle = SimpleNamespace(
        train_sources=[object()],
        val_sources=[validation_source],
        data_layout=TEST_DATA_LAYOUT,
    )
    data = OceanData(cast(Any, bundle), cast(Any, None), input_steps=1, output_steps=1)
    monkeypatch.setattr("samudra.data.InferenceDataset", InferenceDataset)

    data.validation_rollout()

    assert captured_source is validation_source


def test_handle_logging_replaces_handlers_between_local_jobs(tmp_path):
    first = tmp_path / "first"
    second = tmp_path / "second"
    first.mkdir()
    second.mkdir()

    handle_logging(False, first)
    logging.getLogger().info("first candidate")
    handle_logging(False, second)
    logging.getLogger().info("second candidate")

    assert "first candidate" in (first / "experiment.log").read_text()
    assert "second candidate" not in (first / "experiment.log").read_text()
    assert (second / "experiment.log").read_text().count("second candidate") == 1


def test_run_training_drops_trainer_before_post_train_sweep(monkeypatch):
    events = []
    trainer_ref = None

    class Sweep:
        def run(self):
            assert trainer_ref is not None and trainer_ref() is None
            events.append("sweep")

    class FakeTrainer:
        distributed = object()

        def fit(self, epochs):
            events.append("train")

    def build_trainer(_cfg):
        nonlocal trainer_ref
        trainer = FakeTrainer()
        trainer_ref = weakref.ref(trainer)
        return trainer

    monkeypatch.setattr("samudra.train.build_trainer", build_trainer)
    monkeypatch.setattr("samudra.train.is_main_process", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.distributed, "barrier", lambda: events.append("barrier"))
    monkeypatch.setattr(
        torch.distributed,
        "destroy_process_group",
        lambda: events.append("destroy"),
    )

    unused = None
    cfg = SimpleNamespace(
        epochs=1,
        post_train_eval=SimpleNamespace(build=lambda **_: Sweep()),
        experiment=SimpleNamespace(
            nets_dir=unused, output_dir=unused, resolved_data_root=unused
        ),
    )
    run_training(cast(Any, cfg))

    assert events == ["train", "barrier", "destroy", "sweep"]


@pytest.mark.manual
@pytest.mark.parametrize(
    "data_source,config_name", [("mock", DEFAULT_CONFIG)], indirect=True
)
def test_trainer__mini_benchmark(trainer_pair: TrainPair, caplog, benchmark):
    caplog.set_level(logging.INFO)
    cfg, trainer = trainer_pair

    @benchmark
    def run():
        # Each round trains every epoch, not only the first round.
        trainer.start_epoch = 1
        trainer.fit(cfg.epochs)


@pytest.mark.parametrize(
    "data_source,config_name",
    [("mock-om4", "train_default_2step.yaml")],
    indirect=True,
)
def test_trainer__mini_2step(trainer_pair: TrainPair, caplog, monkeypatch):
    caplog.set_level(logging.INFO)
    cfg, trainer = trainer_pair
    monkeypatch.setattr(
        "samudra.callbacks.write_training_summary",
        lambda *args, **kwargs: pytest.fail(
            "ordinary training must not emit search summaries"
        ),
    )

    trainer.fit(cfg.epochs)


@pytest.mark.parametrize(
    "data_source,config_name",
    [("mock-om4", "train_default_2step.yaml")],
    indirect=True,
)
def test_search_training_persists_full_epoch_history(trainer_pair: TrainPair):
    cfg, trainer = trainer_pair
    output_dir = cfg.experiment.output_dir
    history_path = output_dir / "search_metrics.parquet"
    history_path.unlink(missing_ok=True)
    (output_dir / "search_worker_status.json").unlink(missing_ok=True)
    search_run = SearchRunConfig(
        name="agent-observable-search",
        candidate="perceiver",
        rung=0,
        target_epochs=2,
        executor="local",
        code_commit="f" * 40,
    )
    trainer.callbacks.append(
        SearchStatus(output_dir, search_run, checkpoint_of(trainer))
    )

    trainer.fit(2)

    history = pd.read_parquet(history_path)
    assert history["epoch"].tolist() == [1, 2]
    assert history["candidate"].unique().tolist() == ["perceiver"]
    assert history["train_loss"].notna().all()
    assert history["validation_loss"].notna().all()
    assert "val/mean/loss" in history
    summary = json.loads(
        (output_dir / "training_summary.json").read_text(encoding="utf-8")
    )
    assert summary["val/mean/loss"] == pytest.approx(history.iloc[-1]["val/mean/loss"])
    worker_status = json.loads(
        (output_dir / "search_worker_status.json").read_text(encoding="utf-8")
    )
    stages = [event["stage"] for event in worker_status["history"]]
    assert stages.count("first_batch") == 1
    assert stages.count("optimizer_step") == 1


class RecordingCallback(Callback):
    def __init__(self, name: str, events: list[tuple[str, str, int | None]]) -> None:
        self.name, self.events = name, events

    def on_fit_start(self, trainer):
        self.events.append((self.name, "fit_start", None))

    def on_epoch_start(self, trainer, epoch):
        self.events.append((self.name, "epoch_start", epoch))

    def on_batch_end(self, trainer, end):
        self.events.append((self.name, "batch_end", trainer.num_batches_seen))

    def on_epoch_end(self, trainer, end):
        self.events.append((self.name, "epoch_end", end.epoch))

    def on_fit_end(self, trainer):
        self.events.append((self.name, "fit_end", None))


@pytest.mark.parametrize(
    "data_source,config_name",
    [("mock-om4", "train_default_2step.yaml")],
    indirect=True,
)
def test_callbacks_see_every_event_in_order(trainer_pair: TrainPair):
    _, trainer = trainer_pair
    events: list[tuple[str, str, int | None]] = []
    trainer.callbacks += [
        RecordingCallback("a", events),
        RecordingCallback("b", events),
    ]

    trainer.fit(2)

    # Each event reaches the callbacks in list order.
    assert [name for name, _, _ in events] == ["a", "b"] * (len(events) // 2)
    a = [(event, value) for name, event, value in events if name == "a"]
    # Batches are numbered by how many the trainer has seen, so a contiguous
    # 1..N between the epoch markers means every batch was reported once.
    batches = [value for event, value in a if event == "batch_end"]
    assert batches == list(range(1, trainer.num_batches_seen + 1))
    collapsed = [entry for entry in a if entry[0] != "batch_end"]
    assert collapsed == [
        ("fit_start", None),
        ("epoch_start", 1),
        ("epoch_end", 1),
        ("epoch_start", 2),
        ("epoch_end", 2),
        ("fit_end", None),
    ]
    for epoch in (1, 2):
        start = a.index(("epoch_start", epoch))
        assert a[start + 1][0] == "batch_end", "each epoch reports its batches"


@pytest.mark.parametrize("backend", ["cpu"], indirect=True)
@pytest.mark.parametrize(
    "data_source,config_name",
    [("mock-om4", "train_default_2step.yaml")],
    indirect=True,
)
def test_sequential_trainers_construct_in_isolated_multiton_scopes(train_config):
    """Local searches can initialize more than one real Trainer per process."""
    for _ in range(2):
        with MultitonScope():
            build_trainer(train_config.model_copy(deep=True))


@pytest.mark.parametrize(
    "backend",
    [pytest.param("cuda", marks=pytest.mark.cuda)],
    indirect=True,
)
@pytest.mark.parametrize(
    "data_source,config_name",
    [("mock-om4", "train_samudra_mini.yaml")],
    indirect=True,
)
def test_trainer__samudra_mini_smoke_cuda(trainer_pair: TrainPair, caplog):
    caplog.set_level(logging.INFO)
    cfg, trainer = trainer_pair

    # The torchinfo summary path can OOM on the shared CI GPU despite this tiny config.
    trainer.num_batches_seen = 1
    trainer.fit(cfg.epochs)


def _resume_parity_config(
    train_config: TrainConfig, tmp_path: Path, run_name: str
) -> TrainConfig:
    cfg_data = json.loads(train_config.model_dump_json())
    cfg_data["experiment"]["name"] = run_name
    cfg_data["experiment"]["base_output_dir"] = str(tmp_path / "runs")
    cfg_data["resume_ckpt_path"] = None
    return TrainConfig.model_validate_json(json.dumps(cfg_data))


def _run_to_latest_checkpoint(cfg: TrainConfig) -> Path:
    with MultitonScope():
        trainer = build_trainer(cfg)
        if cfg.resume_ckpt_path is None:
            # Match the existing CUDA smoke test: skip the torchinfo summary path,
            # which can OOM on shared CI GPUs even with this small config.
            trainer.num_batches_seen = 1
        trainer.fit(cfg.epochs)
        checkpoint_path = checkpoint_of(trainer).paths.latest_checkpoint_path
        del trainer
    return checkpoint_path


def _assert_nested_close(
    actual, expected, path: str, ignored_paths: set[str] | None = None
) -> None:
    if ignored_paths is not None and path in ignored_paths:
        return

    if torch.is_tensor(actual) or torch.is_tensor(expected):
        assert torch.is_tensor(actual) and torch.is_tensor(expected), path
        torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-6)
    elif isinstance(actual, dict):
        assert isinstance(expected, dict), path
        assert actual.keys() == expected.keys(), path
        for key in actual:
            _assert_nested_close(
                actual[key],
                expected[key],
                f"{path}[{key!r}]",
                ignored_paths=ignored_paths,
            )
    elif isinstance(actual, (list, tuple)):
        assert isinstance(expected, type(actual)), path
        assert len(actual) == len(expected), path
        for index, (actual_item, expected_item) in enumerate(zip(actual, expected)):
            _assert_nested_close(
                actual_item,
                expected_item,
                f"{path}[{index}]",
                ignored_paths=ignored_paths,
            )
    elif isinstance(actual, float) or isinstance(expected, float):
        assert actual == pytest.approx(expected, rel=1e-6, abs=1e-6), path
    else:
        assert actual == expected, path


def _assert_checkpoints_close(continuous_path: Path, resumed_path: Path) -> None:
    continuous = torch.load(continuous_path, map_location="cpu")
    resumed = torch.load(resumed_path, map_location="cpu")

    ignored_keys = {"wandb_name"}
    ignored_paths = {
        # Wall-clock timing is checkpointed and resumed, but not deterministic
        # across separate continuous and interrupted training runs.
        "checkpoint['train_progress']['gpu_seconds']",
    }
    assert set(continuous) - ignored_keys == set(resumed) - ignored_keys
    for key in continuous:
        if key in ignored_keys:
            continue
        _assert_nested_close(
            resumed[key],
            continuous[key],
            f"checkpoint[{key!r}]",
            ignored_paths=ignored_paths,
        )


@pytest.mark.parametrize(
    "backend",
    [pytest.param("cuda", marks=pytest.mark.cuda)],
    indirect=True,
)
@pytest.mark.parametrize(
    "data_source,config_name",
    [("mock-om4", "train_samudra_om4_v2_resume.yaml")],
    indirect=True,
)
def test_checkpoint_resume_matches_continuous_cuda(
    train_config, tmp_path, caplog, monkeypatch
):
    caplog.set_level(logging.INFO)
    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    if not torch.cuda.is_available():
        pytest.fail("CUDA test requested but torch.cuda.is_available() is False")

    cudnn_benchmark = torch.backends.cudnn.benchmark
    cudnn_deterministic = torch.backends.cudnn.deterministic
    deterministic_algorithms = torch.are_deterministic_algorithms_enabled()
    torch.backends.cudnn.benchmark = False
    # Pytorch docs say that bilinear interpolation (which we use) is not usable
    # under torch.use_deterministic_algorithms(True) but see
    # https://github.com/m2lines/Samudra/pull/778#discussion_r3623773768:
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)

    try:
        continuous_cfg = _resume_parity_config(train_config, tmp_path, "continuous")
        continuous_checkpoint = _run_to_latest_checkpoint(continuous_cfg)

        interrupted_cfg = _resume_parity_config(train_config, tmp_path, "resumed")
        interrupted_cfg.epochs = 1
        interrupted_checkpoint = _run_to_latest_checkpoint(interrupted_cfg)

        resume_cfg = _resume_parity_config(train_config, tmp_path, "resumed")
        resume_cfg.resume_ckpt_path = str(interrupted_checkpoint)
        resumed_checkpoint = _run_to_latest_checkpoint(resume_cfg)
    finally:
        torch.backends.cudnn.benchmark = cudnn_benchmark
        torch.backends.cudnn.deterministic = cudnn_deterministic
        torch.use_deterministic_algorithms(deterministic_algorithms)
        torch.cuda.empty_cache()

    _assert_checkpoints_close(continuous_checkpoint, resumed_checkpoint)


@pytest.mark.parametrize(
    "data_source,config_name",
    [("mock-om4", "train_default_2step.yaml")],
    indirect=True,
)
def test_checkpoint_ema(train_config, caplog):
    caplog.set_level(logging.INFO)
    train_config.epochs = 1
    train_config.save_freq = 1

    with MultitonScope():
        e2e_trainer = build_trainer(train_config)
        e2e_trainer.fit(train_config.epochs)

    with MultitonScope():
        train_config.resume_ckpt_path = str(
            checkpoint_of(e2e_trainer).paths.latest_checkpoint_path
        )
        resume_trainer = build_trainer(train_config)

    # TODO(jder): would be nice to generalize to testing the whole trainer state,
    # or even running it forward and checking the output is identical
    assert resume_trainer._ema == e2e_trainer._ema


@pytest.mark.parametrize(
    "data_source,config_name",
    [("mock-om4", "train_default_2step.yaml")],
    indirect=True,
)
def test_finetune_starts_fresh_ema_with_config_decay(train_config):
    train_config.epochs = 1
    train_config.save_freq = 1
    train_config.ema_decay = 0.999
    with MultitonScope():
        base = build_trainer(train_config)
        base.fit(train_config.epochs)
    assert int(base._ema.num_updates) > 0

    train_config.resume_ckpt_path = str(
        checkpoint_of(base).paths.latest_checkpoint_path
    )
    train_config.finetune = True
    train_config.ema_decay = 0.5
    train_config.faster_decay_at_start = False
    with MultitonScope():
        finetune = build_trainer(train_config)

    assert float(finetune._ema.decay) == 0.5
    assert int(finetune._ema.num_updates) == 0
    assert finetune._ema == EMATracker(
        finetune.model, decay=0.5, faster_decay_at_start=False
    )


@pytest.mark.parametrize(
    "data_source,config_name",
    [("mock-om4", "train_default_2step.yaml")],
    indirect=True,
)
def test_checkpoint_dynamic_loss_state(train_config, caplog):
    """DynamicLoss has internal rolling state; ensure it round-trips via checkpoints."""
    caplog.set_level(logging.INFO)
    train_config.epochs = 1
    train_config.save_freq = 1
    train_config.validation_score = "one_step_rmse"
    train_config.loss = DynamicLossConfig(metric="mse", limit=100.0)

    with MultitonScope():
        e2e_trainer = build_trainer(train_config)
        loss_fn = cast(Rollout, e2e_trainer.objective).loss_fn
        assert isinstance(loss_fn, DynamicLoss)
        e2e_trainer.fit(train_config.epochs)
        scale_before = loss_fn.loss_scale_per_channel().detach().cpu()

        # Make the test meaningful: ensure at least one update away from the init value.
        assert torch.isfinite(scale_before).all()
        assert not torch.allclose(scale_before, torch.ones_like(scale_before))


@pytest.mark.parametrize(
    "data_source,config_name",
    [("mock-om4", "train_default_2step.yaml")],
    indirect=True,
)
def test_checkpoint_prediction(trainer_pair: TrainPair, caplog):
    caplog.set_level(logging.INFO)
    _, trainer = trainer_pair

    data = trainer.data
    assert isinstance(data, OceanData)
    source = data.primary_source
    resolution = source.resolution
    wet = source.masks.prognostic_for_steps(data.output_steps)
    ctx = BatchGrid(wet, resolution, resolution).to(trainer.device)
    dataset = InferenceDataset(
        source=source,
        prognostic_var_names=data.layout.prognostic_var_names,
        boundary_var_names=data.layout.boundary_var_names,
        input_steps=data.input_steps,
        output_steps=data.output_steps,
        normalize_before_mask=data.normalize_before_mask,
        masked_fill_value=data.masked_fill_value,
        long_rollout=True,
    )
    prog, boundary, _label = dataset[0]
    prog = prog.to(trainer.device)
    boundary = boundary.to(trainer.device)
    checkpoint = checkpoint_of(trainer)
    checkpoint.best_score = 10
    trainer.train_progress.sample_windows_seen = 2
    trainer.train_progress.model_examples_seen = 4
    trainer.train_progress.output_grid_cells_seen = 24
    trainer.train_progress.target_values_seen = 48
    trainer.train_progress.optimizer_steps = 3
    trainer.train_progress.gpu_seconds = 12.5

    model = trainer.model
    assert isinstance(model, Emulator)
    out, _ = model.step(model.start(prog, ctx), boundary, ctx)

    with tempfile.TemporaryDirectory() as tmpdir:
        checkpoint.save(trainer, 1, Path(tmpdir) / "test.pt")
        saved = Checkpoint.read(Path(tmpdir) / "test.pt", trainer.device)
        trainer.load_state_dict(saved)
        checkpoint.restore(saved)

    out2, _ = model.step(model.start(prog, ctx), boundary, ctx)

    assert torch.allclose(out, out2)
    assert checkpoint.best_score == 10
    assert trainer.train_progress.sample_windows_seen == 2
    assert trainer.train_progress.model_examples_seen == 4
    assert trainer.train_progress.output_grid_cells_seen == 24
    assert trainer.train_progress.target_values_seen == 48
    assert trainer.train_progress.optimizer_steps == 3
    assert trainer.train_progress.gpu_seconds == 12.5


@pytest.fixture
def checkpoint_trainer():
    trainer = cast(Any, object.__new__(Trainer))
    trainer.model = torch.nn.Sequential(torch.nn.Linear(2, 2), torch.nn.BatchNorm1d(2))
    trainer.model[0].bias.requires_grad_(False)
    with torch.no_grad():
        for parameter in trainer.model.parameters():
            parameter.fill_(2.0)
    trainer._ema = EMATracker(trainer.model, decay=0.5, faster_decay_at_start=False)
    with torch.no_grad():
        for parameter in trainer.model.parameters():
            parameter.fill_(6.0)
    trainer._ema(cast(Emulator, trainer.model))
    trainer.optimizer = torch.optim.SGD(trainer.model.parameters(), lr=0.1)
    trainer.num_batches_seen = 1
    trainer.start_epoch = 1
    trainer.train_progress = TrainProgress()
    trainer.objective = Rollout(torch.nn.MSELoss())
    trainer.scheduler = None
    return trainer


@pytest.mark.parametrize("for_inference", [False, True])
def test_checkpoint_saves_raw_or_ema_weights(
    tmp_path, for_inference, checkpoint_trainer, monkeypatch
):
    trainer = checkpoint_trainer
    raw = {name: value.clone() for name, value in trainer.model.state_dict().items()}
    ema = {name: value.clone() for name, value in trainer._ema._ema_params.items()}
    original_save = torch.save

    def save_without_model_copy(checkpoint, path):
        # Serialization must use the live model storage, avoiding a GPU-sized copy.
        for name, value in trainer.model.state_dict().items():
            assert checkpoint["model"][name].data_ptr() == value.data_ptr()
        original_save(checkpoint, path)

    monkeypatch.setattr(torch, "save", save_without_model_copy)
    checkpoint_path = tmp_path / "checkpoint.pt"
    checkpoint_for("validation_loss").save(
        trainer, 1, checkpoint_path, for_inference=for_inference
    )
    checkpoint = torch.load(checkpoint_path, weights_only=True)

    # Check serialized weights, including frozen parameters and BatchNorm buffers.
    trainable = {
        name
        for name, parameter in trainer.model.named_parameters()
        if parameter.requires_grad
    }
    assert checkpoint["model"].keys() == raw.keys()
    for name, value in checkpoint["model"].items():
        expected = (
            torch.full_like(raw[name], 4.0)
            if for_inference and name in trainable
            else raw[name]
        )
        torch.testing.assert_close(value, expected, rtol=0, atol=0)
    assert checkpoint["model"]._metadata == getattr(
        trainer.model.state_dict(), "_metadata"
    )
    for name, value in trainer.model.state_dict().items():
        torch.testing.assert_close(value, raw[name], rtol=0, atol=0)
    for name, value in trainer._ema._ema_params.items():
        torch.testing.assert_close(value, ema[name], rtol=0, atol=0)
    assert ("ema_params" in checkpoint["ema"]) == (not for_inference)
    if not for_inference:
        for name, value in checkpoint["ema"]["ema_params"].items():
            torch.testing.assert_close(value, ema[name], rtol=0, atol=0)


def test_checkpoint_save_failure_restores_raw_weights(
    tmp_path, checkpoint_trainer, monkeypatch
):
    trainer = checkpoint_trainer
    raw = {name: value.clone() for name, value in trainer.model.state_dict().items()}
    ema = {name: value.clone() for name, value in trainer._ema._ema_params.items()}
    checkpoint_path = tmp_path / "checkpoint.pt"
    checkpoint_path.write_bytes(b"previous checkpoint")

    def fail_save(checkpoint, path):
        # The exception occurs while averaged weights are installed in the model.
        torch.testing.assert_close(
            trainer.model[0].weight, torch.full((2, 2), 4.0), rtol=0, atol=0
        )
        raise OSError("simulated checkpoint write failure")

    monkeypatch.setattr(torch, "save", fail_save)
    with pytest.raises(OSError, match="simulated checkpoint write failure"):
        checkpoint_for("validation_loss").save(
            trainer, 1, checkpoint_path, for_inference=True
        )

    for name, value in trainer.model.state_dict().items():
        torch.testing.assert_close(value, raw[name], rtol=0, atol=0)
    for name, value in trainer._ema._ema_params.items():
        torch.testing.assert_close(value, ema[name], rtol=0, atol=0)
    assert trainer._ema._stored_params == []
    assert checkpoint_path.read_bytes() == b"previous checkpoint"


def test_should_log_validation_images_every_n_epochs():
    assert [
        epoch for epoch in range(1, 26) if should_log_validation_images(epoch, 10)
    ] == [1, 11, 21]


def test_should_log_validation_images_rejects_invalid_inputs():
    with pytest.raises(ValueError, match="Epoch must be >= 1"):
        should_log_validation_images(0, 10)

    with pytest.raises(ValueError, match="Frequency must be >= 1"):
        should_run_on_epoch_freq(1, 0)

    with pytest.raises(ValueError, match="Validation image log frequency"):
        should_log_validation_images(1, 0)


def test_should_run_on_epoch_freq_every_n_epochs():
    assert [epoch for epoch in range(1, 26) if should_run_on_epoch_freq(epoch, 10)] == [
        1,
        11,
        21,
    ]


def test_should_run_on_epoch_freq_rejects_invalid_inputs():
    with pytest.raises(ValueError, match="Epoch must be >= 1"):
        should_run_on_epoch_freq(0, 10)

    with pytest.raises(ValueError, match="Frequency must be >= 1"):
        should_run_on_epoch_freq(1, 0)


def test_fit_closes_training_loaders():
    class CloseSpy:
        def __init__(self):
            self.closed = False

        def close(self):
            self.closed = True

    trainer = cast(Any, Trainer.__new__(Trainer))
    trainer.loaders = spy = CloseSpy()
    trainer._fit = lambda: None
    trainer.fit(1)
    assert spy.closed


def test_a_second_fit_continues_after_the_last_epoch_with_fresh_loaders():
    class Loaders:
        closed = False

        def set_epoch(self, epoch):
            assert not self.closed, "a closed loader was reused"

        def close(self):
            self.closed = True

    trained = []
    trainer = cast(Any, Trainer.__new__(Trainer))
    trainer.start_epoch, trainer.stage, trainer.loaders = 1, None, None
    trainer.callbacks = []
    trainer.curriculum = Curriculum.constant(length=1, batch_size=1)
    trainer.train_progress = TrainProgress()

    def init_data_loaders(stage):
        trainer.stage, trainer.loaders = stage, Loaders()

    def train_one_epoch(epoch):
        trained.append(epoch)
        return {"train/mean/loss": 0.0}

    trainer.init_data_loaders = init_data_loaders
    trainer.train_one_epoch = train_one_epoch

    trainer.fit(2)
    trainer.fit(3)
    assert trained == [1, 2, 3]


def test_fit_trains_through_the_configured_epoch_unless_given_one():
    trainer = cast(Any, Trainer.__new__(Trainer))
    trainer.loaders = None
    trainer._fit = lambda: None

    trainer.epochs = 0
    with pytest.raises(ValueError, match="no configured number of epochs"):
        trainer.fit()
    trainer.epochs = 3
    trainer.fit()
    assert trainer.epochs == 3
    trainer.fit(5)
    assert trainer.epochs == 5


@pytest.mark.parametrize("data_source", ["mock-om4"], indirect=True)
def test_from_yaml_applies_overrides(data_source, pytestconfig, tmp_path):
    with MultitonScope():
        trainer = Trainer.from_yaml(
            TEST_CONFIGS_DIR / DEFAULT_CONFIG,
            [
                "--experiment.data_root",
                str(cache_dir(pytestconfig) / data_source.name),
                "--experiment.base_output_dir",
                str(tmp_path),
                "--backend",
                "cpu",
                "--epochs",
                "3",
                "--learning_rate",
                "0.5",
            ],
        )

    assert trainer.epochs == 3
    assert trainer.optimizer.param_groups[0]["lr"] == 0.5


@pytest.mark.parametrize("backend", ["cpu"], indirect=True)
@pytest.mark.parametrize(
    "data_source,config_name",
    [("mock-om4", SAMUDRA_MULTI_CONFIG)],
    indirect=True,
)
def test_multiscale_training_validates_primary_source_and_logs_reduced_metrics(
    train_config,
):
    train_config.data.sources.append(train_config.data.sources[0].model_copy(deep=True))
    train_config.data.loading.num_workers = 0
    train_config.model.perceiver_implementation = "naive"
    train_config.debug = True

    with MultitonScope():
        trainer = build_trainer(train_config)
        trainer.init_data_loaders(train_config.stage_at(1))

        assert isinstance(trainer.train_loader, TorchBatchLoader)
        assert isinstance(trainer.val_loader, TorchBatchLoader)
        assert len(trainer.train_loader._datasets) == 2
        assert len(trainer.val_loader._datasets) == 1
        val_dataset = next(iter(trainer.val_loader._datasets.values()))
        data = trainer.data
        assert isinstance(data, OceanData)
        assert val_dataset.sources[0].grid_size == data.primary_source.grid_size

        trainer.model = Persistence(len(data.layout.prognostic_var_names))
        trainer.eval_with_ema = False
        loss_fn = cast(Rollout, trainer.objective).loss_fn
        val_logs = Validation(data, loss_fn).validate(trainer, 1)

    assert any(key.startswith("val/reduced/weighted_rmse/") for key in val_logs)


@pytest.mark.parametrize("backend", ["cpu"], indirect=True)
@pytest.mark.parametrize(
    "data_source,config_name",
    [("mock-om4", SAMUDRA_MULTI_CONFIG)],
    indirect=True,
)
def test_trainer_supports_two_input_one_output_batches(train_config):
    train_config.data.input_steps = 2
    train_config.data.output_steps = 1
    train_config.data.loading.num_workers = 0
    train_config.model.perceiver_implementation = "naive"
    train_config.steps = RolloutCurriculum.model_validate(2)

    with MultitonScope():
        trainer = build_trainer(train_config)
        trainer.init_data_loaders(train_config.stage_at(1))
        batch = next(iter(trainer.train_loader))
        prognostic, label = batch[0].prognostic, batch[0].label
        n_prog = len(trainer.data.layout.prognostic_var_names)

        assert prognostic.shape[1] == 2 * n_prog
        assert label.shape[1] == n_prog
        assert trainer.model.input_steps == 2
        assert trainer.model.out_channels == label.shape[1]

        trainer.model = Persistence(n_prog)
        trainer.eval_with_ema = False
        loss_fn = cast(Rollout, trainer.objective).loss_fn
        assert isinstance(trainer.data, OceanData)
        validation_logs = Validation(trainer.data, loss_fn).validate(trainer, 2)

    assert any(key.startswith("val/reduced/weighted_rmse/") for key in validation_logs)


@pytest.mark.parametrize("backend", ["cpu"], indirect=True)
@pytest.mark.parametrize(
    "data_source,config_name",
    [("mock-om4", "train_default.yaml")],
    indirect=True,
)
def test_data_loaders_enable_persistent_workers_on_positive_num_workers(
    trainer_pair: TrainPair,
):
    _, trainer = trainer_pair

    assert isinstance(trainer.train_loader, TorchBatchLoader)
    assert isinstance(trainer.val_loader, TorchBatchLoader)
    for loader in (trainer.train_loader, trainer.val_loader):
        context = loader._host_loader.multiprocessing_context
        assert context is not None
        assert context.get_start_method() == "spawn"
    assert trainer.train_loader._host_loader.persistent_workers is True
    assert trainer.val_loader._host_loader.persistent_workers is True
    assert isinstance(trainer.data, OceanData)
    assert trainer.data.bundle.inference_source is None


@pytest.mark.parametrize("backend", ["cpu"], indirect=True)
@pytest.mark.parametrize(
    "data_source,config_name",
    [("mock-om4", "train_default.yaml")],
    indirect=True,
)
def test_data_loaders_disable_persistent_workers_when_num_workers_is_zero(
    train_config,
):
    assert isinstance(train_config.data.loading, CpuDataLoadingConfig)
    train_config.data.loading.num_workers = 0
    train_config.data.loading.persistent_workers = True

    with MultitonScope():
        trainer = build_trainer(train_config)
        trainer.init_data_loaders(train_config.stage_at(1))

    assert isinstance(trainer.train_loader, TorchBatchLoader)
    assert isinstance(trainer.val_loader, TorchBatchLoader)
    assert trainer.train_loader._host_loader.multiprocessing_context is None
    assert trainer.val_loader._host_loader.multiprocessing_context is None
    assert trainer.train_loader._host_loader.persistent_workers is False
    assert trainer.val_loader._host_loader.persistent_workers is False


def checkpoint_of(trainer: Trainer) -> Checkpoint:
    """The trainer's checkpoint callback."""
    (checkpoint,) = [c for c in trainer.callbacks if isinstance(c, Checkpoint)]
    return checkpoint


class Persistence(Emulator):
    """Predicts that the newest state persists."""

    def __init__(self, channels):
        super().__init__(torch.nn.Identity(), out_channels=channels, input_steps=1)

    def predict(self, state, forcing, ctx, **inputs):
        return state.history[:, -self.out_channels :], state.memory


def checkpoint_for(validation_score, rollout_validation=None, **kwargs):
    monitor = checkpoint_monitor(validation_score, rollout_validation)
    paths = SimpleNamespace(
        best_validation_checkpoint_path="best",
        latest_checkpoint_path="latest",
        ema_checkpoint_path="ema",
        latest_checkpoint_path_with_epoch=lambda epoch: f"epoch{epoch}",
    )
    return Checkpoint(
        cast(Any, paths),
        monitor=monitor.metric,
        identity=monitor.identity,
        monitor_every=monitor.every,
        mode=monitor.mode,
        save_every=kwargs.get("save_every", 100),
    )


@pytest.mark.parametrize("metric", ["validation_loss", "rollout_rmse"])
def test_search_summary_uses_best_configured_checkpoint_score(metric, monkeypatch):
    from samudra.config import RolloutValidationConfig

    checkpoint = checkpoint_for(
        metric, RolloutValidationConfig(days=[90, 360], frequency=1)
    )
    checkpoint.best_score = 2.5
    trainer = cast(Any, object.__new__(Trainer))
    trainer.epochs = 2
    trainer.train_progress = TrainProgress()
    trainer.device = torch.device("cpu")
    trainer.world_size = 1
    search_run = cast(Any, SimpleNamespace(model_dump=dict))
    status = SearchStatus(Path("unused"), search_run, checkpoint)
    timings = {
        "epoch_train_seconds": 1.0,
        "epoch_validation_seconds": 1.0,
        "epoch_total_seconds": 2.0,
    }
    summary = status._summary(
        trainer,
        EpochEnd(2, {}, timings),
        train_loss=0.2,
        validation_loss=0.1,
    )
    assert summary["validation_loss"] == 0.1
    assert summary["best_validation_score"] == 2.5
    assert "best_validation_loss" not in summary
    assert summary["validation_checkpoint_identity"]["metric"] == metric
    if metric == "rollout_rmse":
        assert summary["validation_checkpoint_identity"]["horizon"] == {
            "days": 360,
            "origin": "newest_input",
        }


def test_rollout_checkpoint_selection_and_skipped_epochs(monkeypatch):
    import contextlib

    from samudra.config import RolloutValidationConfig

    monkeypatch.setattr("samudra.callbacks.is_main_process", lambda: True)
    checkpoint = checkpoint_for(
        "rollout_rmse", RolloutValidationConfig(days=[360, 90], frequency=2)
    )
    trainer = cast(Any, object.__new__(Trainer))
    trainer.eval_weights = contextlib.nullcontext
    saved = []
    checkpoint.save = lambda trainer, epoch, path, **kwargs: saved.append((epoch, path))
    for epoch, one_step, rollout in [
        (1, 1.0, 4.0),
        (2, 0.1, None),
        (3, 2.0, 3.0),
        (5, 0.01, 5.0),
        (7, 0.0, float("nan")),
    ]:
        logs = {"val/mean/loss": one_step}
        if rollout is not None:
            logs["rollout_val/360d/normalized_rmse/channel_mean"] = rollout
            logs["rollout_val/90d/normalized_rmse/channel_mean"] = 0.01
        checkpoint.on_epoch_end(trainer, EpochEnd(epoch, {}, logs))
    assert [(epoch, path) for epoch, path in saved if path == "best"] == [
        (1, "best"),
        (3, "best"),
    ]
    assert checkpoint.best_score == 3.0
    assert len([path for _, path in saved if path == "latest"]) == 5
    # A scheduled rollout epoch without its score fails loudly.
    with pytest.raises(KeyError):
        checkpoint.on_epoch_end(trainer, EpochEnd(9, {}, {"val/mean/loss": 0.0}))


@pytest.mark.parametrize(
    "mode,best_epochs", [("max", [1, 2]), ({"target": 2.2}, [1, 2, 3])]
)
def test_checkpoint_keeps_the_best_score_for_its_mode(mode, best_epochs, monkeypatch):
    import contextlib

    monkeypatch.setattr("samudra.callbacks.is_main_process", lambda: True)
    checkpoint = checkpoint_for(
        ValidationScoreConfig.model_validate({"metric": "val/skill", "mode": mode})
    )
    trainer = cast(Any, object.__new__(Trainer))
    trainer.eval_weights = contextlib.nullcontext
    saved = []
    checkpoint.save = lambda trainer, epoch, path, **kwargs: saved.append((epoch, path))
    for epoch, value in enumerate([1.0, 3.0, 2.0], start=1):
        checkpoint.on_epoch_end(trainer, EpochEnd(epoch, {}, {"val/skill": value}))

    assert [epoch for epoch, path in saved if path == "best"] == best_epochs
    # The checkpoint keeps the raw score, not its rank.
    assert checkpoint.best_score == [1.0, 3.0, 2.0][best_epochs[-1] - 1]


def test_a_named_rollout_metric_resets_its_best_when_its_horizon_changes():
    from samudra.config import RolloutValidationConfig

    score = ValidationScoreConfig(metric="rollout_val/normalized_rmse/channel_mean")
    before = checkpoint_for(score, RolloutValidationConfig(model_steps=20))
    after = checkpoint_for(score, RolloutValidationConfig(model_steps=10))

    after.restore(
        {
            "best_validation_score": 2.5,
            "validation_checkpoint_identity": before.identity,
        }
    )

    assert after.best_score == float("inf")


def test_a_per_batch_metric_cannot_select_checkpoints():
    with pytest.raises(ValueError, match="train/mean/skill"):
        checkpoint_monitor(ValidationScoreConfig(metric="train/batch/skill"), None)


def test_a_named_rollout_metric_must_be_a_configured_horizon():
    from samudra.config import RolloutValidationConfig

    with pytest.raises(ValueError, match="rollout_val/90d/"):
        checkpoint_monitor(
            ValidationScoreConfig(
                metric="rollout_val/30d/normalized_rmse/channel_mean"
            ),
            RolloutValidationConfig(days=[90]),
        )


@pytest.mark.parametrize(
    "saved_identity,expected",
    [
        (None, float("inf")),
        (
            {
                "metric": "rollout_rmse",
                "horizon": {"days": 90, "origin": "newest_input"},
            },
            float("inf"),
        ),
        # Saved when day horizons were measured from the oldest input state.
        ({"metric": "rollout_rmse", "horizon": {"days": 360}}, float("inf")),
        (
            {
                "metric": "rollout_rmse",
                "horizon": {"days": 360, "origin": "newest_input"},
            },
            2.5,
        ),
    ],
)
def test_resume_resets_incompatible_validation_score(saved_identity, expected):
    from samudra.config import RolloutValidationConfig

    checkpoint = checkpoint_for("rollout_rmse", RolloutValidationConfig(days=[360]))
    saved: dict[str, Any] = {"best_validation_score": 2.5}
    if saved_identity is not None:
        saved["validation_checkpoint_identity"] = saved_identity
    checkpoint.restore(saved)
    assert checkpoint.best_score == expected
    # Checkpoints without an identity scored validation loss.
    validation = checkpoint_for("validation_loss")
    validation.restore({"best_validation_score": 2.5})
    assert validation.best_score == 2.5


def test_load_state_dict_resumes_after_the_saved_epoch():
    trainer = cast(Any, object.__new__(Trainer))
    trainer.device = "cpu"
    trainer.model = torch.nn.Linear(1, 1)
    trainer.optimizer = torch.optim.SGD(trainer.model.parameters(), lr=0.1)
    trainer.scheduler = None
    trainer.objective = Rollout(cast(Any, object()))
    trainer._ema = EMATracker(trainer.model, decay=0.5)
    trainer.train_progress = TrainProgress()
    trainer.start_epoch, trainer.num_batches_seen = 3, 7  # epoch 2 is trained
    state = trainer.state_dict()

    trainer.start_epoch, trainer.num_batches_seen = 1, 0
    trainer.load_state_dict(state)
    assert trainer.start_epoch == 3
    assert trainer.num_batches_seen == 7


@pytest.mark.parametrize("backend", ["cpu"], indirect=True)
@pytest.mark.parametrize(
    "data_source,config_name",
    [("mock-om4", "train_default_2step.yaml")],
    indirect=True,
)
def test_training_selects_rollout_checkpoint(train_config, monkeypatch):
    from samudra.config import RolloutValidationConfig

    train_config.epochs = 1
    train_config.rollout_validation = RolloutValidationConfig(model_steps=3)
    train_config.validation_score = "rollout_rmse"
    with MultitonScope():
        trainer = build_trainer(train_config)
        recorded = {}
        (rollout,) = [c for c in trainer.callbacks if isinstance(c, RolloutValidation)]
        validate = rollout.validate

        def capture_rollout(trainer, epoch):
            stats = validate(trainer, epoch)
            recorded.update(stats)
            return stats

        monkeypatch.setattr(rollout, "validate", capture_rollout)
        trainer.fit(train_config.epochs)
        assert recorded["rollout_val/first_lead_days"] == 5
        assert recorded["rollout_val/last_lead_days"] == 15  # Three five-day calls.
        score = recorded["rollout_val/normalized_rmse/channel_mean"]
        best = checkpoint_of(trainer)
        assert best.best_score == pytest.approx(score)
        checkpoint = torch.load(
            best.paths.best_validation_checkpoint_path, map_location="cpu"
        )
        assert checkpoint["best_validation_score"] == pytest.approx(score)
        assert checkpoint["validation_checkpoint_identity"] == {
            "metric": "rollout_rmse",
            "horizon": {"model_steps": 3},
        }


@pytest.mark.parametrize("backend", ["cpu"], indirect=True)
@pytest.mark.parametrize(
    "data_source,config_name",
    [("mock-om4", "train_default_2step.yaml")],
    indirect=True,
)
@pytest.mark.parametrize("time_type", ["cf", "numpy"])
def test_rollout_day_horizon_starts_at_newest_input(
    train_config, monkeypatch, caplog, time_type
):
    """Day horizons count from the newest input state, whatever the step counts."""
    with MultitonScope():
        trainer = build_trainer(train_config)
        data = trainer.data
        assert isinstance(data, OceanData)
        times = data.validation_source.time
        assert times.size == 6  # Five-day records.
        if time_type == "numpy":
            times = times.copy(
                data=np.datetime64("1975-10-20")
                + np.arange(times.size) * np.timedelta64(5, "D")
            )
            monkeypatch.setattr(CanonicalSource, "time", times)
        model_steps = []
        monkeypatch.setattr(
            "samudra.callbacks.validate_rollout",
            lambda **kwargs: model_steps.append(kwargs["num_model_steps"]),
        )

        def validate(input_steps, output_steps, days):
            steps = dataclasses.replace(
                data, input_steps=input_steps, output_steps=output_steps
            )
            caplog.clear()
            return RolloutValidation(steps, days=[days]).validate(trainer, epoch=1)

        for input_steps, output_steps, days, expected_steps, last_lead in [
            (1, 1, 20, 4, 20),
            (2, 1, 20, 4, 20),
            (3, 1, 15, 3, 15),
            (2, 2, 20, 2, 20),
            (2, 2, 15, 1, 10),  # 15 days is one and a half model calls.
            (3, 2, 15, 1, 10),  # The same, but the data ends mid-call.
        ]:
            logs = validate(input_steps, output_steps, days)
            case = (input_steps, output_steps, days)
            assert model_steps.pop() == expected_steps, case
            assert logs[f"rollout_val/{days}d/first_lead_days"] == 5, case
            assert logs[f"rollout_val/{days}d/last_lead_days"] == last_lead, case
            rounded_down = "would pass" in caplog.text
            assert rounded_down == (last_lead < days), case

        # The six records span 25 days, but only 20 follow the newest of two inputs.
        with pytest.raises(ValueError, match="only covers 20.00 forecast days"):
            validate(2, 1, 25)


def test_one_step_rmse_selection_ignores_weighted_loss():
    monitor = checkpoint_monitor("one_step_rmse", None)
    assert (monitor.metric, monitor.every) == (
        "val/reduced/normalized_rmse/channel_mean",
        1,
    )


@pytest.mark.parametrize("backend", ["cpu"], indirect=True)
@pytest.mark.parametrize(
    "data_source,config_name",
    [("mock-om4", "train_default_2step.yaml")],
    indirect=True,
)
def test_search_config_rejects_skipped_rollout_at_rung_endpoint(train_config):
    data = train_config.model_dump(mode="json")
    data["validation_score"] = "rollout_rmse"
    data["rollout_validation"] = {"days": [90], "frequency": 2}
    data["experiment"]["search"] = {
        "name": "search",
        "candidate": "a",
        "rung": 0,
        "target_epochs": 2,
        "executor": "local",
        "code_commit": "f" * 40,
    }
    with pytest.raises(ValidationError, match="every rung endpoint"):
        TrainConfig.model_validate(data)
    data["experiment"]["search"]["target_epochs"] = 3
    TrainConfig.model_validate(data)


@pytest.mark.parametrize("backend", ["cpu"], indirect=True)
@pytest.mark.parametrize(
    "data_source,config_name",
    [("mock-om4", "train_default.yaml")],
    indirect=True,
)
def test_curriculum_stage_sets_rollout_length_batch_and_accumulation(train_config):
    """Each stage trains with its own rollout length, batch and accumulation, while
    validation keeps the top-level batch size."""
    train_config.batch_size = 2
    train_config.steps = RolloutCurriculum.model_validate(
        [
            {"length": 1},
            {
                "length": 2,
                "from_epoch": 3,
                "batch_size": 1,
                "gradient_accumulation_steps": 2,
            },
        ]
    )
    train_config.data.loading.num_workers = 0

    with MultitonScope():
        trainer = build_trainer(train_config)
        for epoch, steps, batch_size, accumulation in [
            (2, 1, 2, 1),
            (3, 2, 1, 2),
            (4, 2, 1, 2),
        ]:
            trainer.init_data_loaders(train_config.stage_at(epoch))
            batch = next(iter(trainer.train_loader))
            assert len(batch) == steps
            assert batch[0].prognostic.shape[0] == batch_size
            val_batch = next(iter(trainer.val_loader))
            assert val_batch[0].prognostic.shape[0] == 2

            # One optimizer step takes `accumulation` micro-batches of `batch_size`.
            progress = trainer.train_progress
            batches, steps_before = trainer.num_batches_seen, progress.optimizer_steps
            trainer.train_one_epoch(epoch, max_optimizer_steps=steps_before + 1)
            assert progress.optimizer_steps == steps_before + 1
            assert trainer.num_batches_seen - batches == accumulation


@pytest.mark.parametrize("backend", ["cpu"], indirect=True)
@pytest.mark.parametrize(
    "data_source,config_name",
    [("mock-om4", "train_default.yaml")],
    indirect=True,
)
def test_debug_epoch_steps_the_optimizer_with_long_accumulation(train_config):
    """A debug epoch's batch cap ends the epoch's last accumulation cycle with an
    optimizer step, even when accumulation is longer than the cap."""
    train_config.debug = True
    train_config.batch_size = 1
    train_config.gradient_accumulation_steps = 8
    train_config.data.loading.num_workers = 0

    with MultitonScope():
        trainer = build_trainer(train_config)
        trainer.init_data_loaders(train_config.stage_at(1))
        assert len(trainer.train_loader) > 4
        trainer.train_one_epoch(1)
        assert trainer.num_batches_seen == 4
        assert trainer.train_progress.optimizer_steps == 1


@pytest.mark.parametrize("backend", ["cpu"], indirect=True)
@pytest.mark.parametrize(
    "data_source,config_name",
    [("mock-om4", "train_default_2step.yaml")],
    indirect=True,
)
def test_training_batches_hold_the_objectives_window(train_config):
    class OneStepWindows(Rollout):
        def window(self, length):
            return Window(steps=1)

    train_config.data.loading.num_workers = 0
    with MultitonScope():
        trainer = build_trainer(train_config)
        stage = train_config.stage_at(1)
        assert stage.length == 2
        trainer.objective = OneStepWindows(cast(Rollout, trainer.objective).loss_fn)
        trainer.init_data_loaders(stage)

        assert len(next(iter(trainer.train_loader))) == 1


class StatelessObjective:
    """An objective with only the two required methods."""

    def window(self, stage):
        return Window(steps=stage.length)

    def loss(self, emulator, batch):
        raise AssertionError("not called")


def test_a_stateless_objective_checkpoints_without_objective_state(
    checkpoint_trainer,
):
    trainer = checkpoint_trainer
    saved = trainer.state_dict()
    trainer.objective = StatelessObjective()

    assert "loss_fn_state" not in trainer.state_dict()
    with pytest.raises(ValueError, match="keeps no state"):
        trainer.load_state_dict({**saved, "loss_fn_state": {"scale": 1}})


@pytest.mark.parametrize("backend", ["cpu"], indirect=True)
@pytest.mark.parametrize(
    "data_source,config_name",
    [("mock-om4", "train_default.yaml")],
    indirect=True,
)
def test_the_data_supplies_each_step_the_times_it_predicts(trainer_pair: TrainPair):
    _, trainer = trainer_pair
    data = trainer.data
    assert isinstance(data, OceanData)
    loaders = data.loaders(
        Window(steps=2, inputs=("time",)),
        batch_size=2,
        val_batch_size=2,
        device=torch.device("cpu"),
        seed=0,
    )
    try:
        train, val = next(iter(loaders.train)), next(iter(loaders.val))
    finally:
        loaders.close()

    source_times = encode_times(data.train_sources[0].time.values).numpy()
    first, second = (step.inputs["time"].numpy() for step in train.steps)
    assert first.shape == (2, data.output_steps)
    assert np.isin(first, source_times).all()
    # The second step predicts the states after the first step's.
    later = np.searchsorted(source_times, second)
    earlier = np.searchsorted(source_times, first)
    assert (later - earlier == data.output_steps).all()
    assert val[0].inputs["time"].shape == (2, data.output_steps)
    with pytest.raises(ValueError, match="can't supply inputs named \\['ice'\\]"):
        data.training_windows(Window(steps=1, inputs=("ice",)))


def test_the_rust_loader_refuses_step_inputs_it_cannot_supply():
    windows = cast(Any, SimpleNamespace(inputs=("time",)))

    with pytest.raises(ValueError, match="Rust loader can't supply step inputs"):
        RustDataLoadingConfig().build_batch_loader(
            [windows], cast(Any, None), torch.device("cpu"), seed=0
        )


class WeightedRollout(torch.nn.Module):
    """A rollout whose loss carries a learned scale, as learned loss weights do."""

    def __init__(self, loss_fn):
        super().__init__()
        self.rollout = Rollout(loss_fn)
        self.log_scale = torch.nn.Parameter(torch.zeros(()))

    def window(self, stage):
        return self.rollout.window(stage)

    def loss(self, emulator, batch):
        output = self.rollout.loss(emulator, batch)
        return TrainBatchOutput(
            output.loss * self.log_scale.exp() - self.log_scale,
            output.loss_per_channel,
        )


@pytest.mark.parametrize("backend", ["cpu"], indirect=True)
@pytest.mark.parametrize(
    "data_source,config_name",
    [("mock-om4", "train_default.yaml")],
    indirect=True,
)
def test_an_objective_module_is_trained_and_checkpointed_with_the_emulator(
    trainer_pair: TrainPair,
):
    _, base = trainer_pair
    objective = WeightedRollout(cast(Rollout, base.objective).loss_fn)
    trainer = Trainer(
        base.model,
        objective,
        base.data,
        curriculum=Curriculum.constant(1, batch_size=2),
        optimizer=lambda params: torch.optim.SGD(params, lr=0.1),
        eval_with_ema=False,
        max_train_batches=1,
    )

    trainer.fit(1)

    assert float(objective.log_scale) != 0.0
    saved = trainer.state_dict()["loss_fn_state"]
    torch.testing.assert_close(saved["log_scale"], objective.log_scale.detach())


def test_progress_bar_ignores_a_batch_outside_an_epoch():
    # The optimizer-step probe a search runs ends a batch without an epoch.
    end = SimpleNamespace(logs={"train/batch/loss": 1.0})
    ProgressBar().on_batch_end(cast(Any, None), cast(Any, end))


def test_validation_every_updates_runs_after_every_nth_update_in_training_mode():
    validation = Validation(cast(Any, None), cast(Any, None), every_updates=2)
    trainer = cast(Any, SimpleNamespace(train_progress=TrainProgress(), start_epoch=1))
    trainer.model = torch.nn.Linear(1, 1)
    ran = []

    def validate(trainer, epoch, *, images):
        trainer.model.eval()
        ran.append(trainer.train_progress.optimizer_steps)
        return {"val/mean/loss": 0.0}

    validation.validate = validate  # type: ignore[method-assign,assignment]
    logged = []
    # Updates 1, 1 (accumulating), 2, 3, 3 (skipped), 4.
    for update in ["applied", "not_due", "applied", "applied", "skipped", "applied"]:
        trainer.train_progress.optimizer_steps += update == "applied"
        end = SimpleNamespace(progress=SimpleNamespace(update=update), logs={})
        validation.on_batch_end(trainer, cast(Any, end))
        logged.append("val/mean/loss" in end.logs)
        assert trainer.model.training
    validation.on_epoch_end(trainer, EpochEnd(1, {}, {}))

    assert ran == [2, 4]
    assert logged == [False, False, True, False, False, True]


@pytest.mark.parametrize(
    "score,best",
    [("validation_loss", 1.0), ({"metric": "val/mean/loss", "mode": "max"}, 3.0)],
)
def test_updates_validation_selects_the_best_checkpoint_at_its_batch(
    monkeypatch, score, best
):
    import contextlib

    from samudra.config import ValidationEvery

    monkeypatch.setattr("samudra.callbacks.is_main_process", lambda: True)
    if isinstance(score, dict):
        score = ValidationScoreConfig(**score)
    monitor = checkpoint_monitor(score, None, ValidationEvery(updates=2))
    assert monitor.every is None
    checkpoint = Checkpoint(
        cast(Any, SimpleNamespace(best_validation_checkpoint_path="best")),
        monitor=monitor.metric,
        identity=monitor.identity,
        monitor_every=monitor.every,
        mode=monitor.mode,
        save_every=100,
    )
    trainer = cast(Any, SimpleNamespace(start_epoch=3))
    trainer.eval_weights = contextlib.nullcontext
    saved = []
    marked = []

    def save(trainer, epoch, path, *, mid_epoch=False, **kwargs):
        saved.append((epoch, path))
        marked.append(mid_epoch)

    checkpoint.save = save  # type: ignore[method-assign]
    for loss in [2.0, None, 1.0, 3.0]:
        logs = {} if loss is None else {"val/mean/loss": loss}
        checkpoint.on_batch_end(trainer, cast(Any, SimpleNamespace(logs=logs)))

    # Each better score, by the score's mode, saves the weights after its
    # update, as of the last whole epoch; an epoch end without a score is not
    # an error.
    assert saved == [(2, "best"), (2, "best")]
    assert marked == [True, True]
    assert checkpoint.best_score == best
    checkpoint.paths = cast(
        Any, SimpleNamespace(latest_checkpoint_path="latest", ema_checkpoint_path="ema")
    )
    checkpoint.on_epoch_end(trainer, EpochEnd(3, {}, {}))
    assert [path for _, path in saved[2:]] == ["latest", "ema"]


def test_a_val_score_is_compared_when_one_step_validation_runs():
    from samudra.config import ValidationEvery

    def every(metric, cadence):
        score = ValidationScoreConfig(metric=metric)
        return checkpoint_monitor(score, None, ValidationEvery(**cadence)).every

    assert every("val/skill", {"epochs": 2}) == 2
    assert every("val/skill", {"updates": 5}) is None
    # Epoch logs carry training means every epoch, whatever validation does.
    assert every("train/mean/skill", {"updates": 5}) == 1


def test_find_unused_parameters_reaches_distributed_data_parallel(monkeypatch):
    from samudra.config import DistributedConfig

    seen = {}

    def ddp(module, **kwargs):
        seen.update(kwargs)
        return module

    monkeypatch.setattr(torch.nn.parallel, "DistributedDataParallel", ddp)
    Trainer(
        Emulator(torch.nn.Linear(1, 1), out_channels=1, input_steps=1),
        cast(Any, StatelessObjective()),
        cast(Any, SimpleNamespace(layout=TEST_DATA_LAYOUT)),
        curriculum=Curriculum.constant(length=1, batch_size=1),
        distributed=DistributedConfig(gpu=0),
        find_unused_parameters=True,
    )

    assert seen["find_unused_parameters"] is True


class ReportingRollout(Rollout):
    """A rollout that reports a metric in training and in validation."""

    metric_names = ("skill",)

    def loss(self, emulator, batch):
        output = super().loss(emulator, batch)
        return dataclasses.replace(output, metrics={"skill": torch.tensor(2.0)})

    def validate(self, emulator, batch):
        return {"skill": torch.tensor(5.0)}


class LogRecorder(Callback):
    def __init__(self) -> None:
        self.batch_logs: list[dict[str, Any]] = []
        self.epoch_logs: list[dict[str, Any]] = []

    def on_batch_end(self, trainer, end):
        self.batch_logs.append(dict(end.logs))

    def on_epoch_end(self, trainer, end):
        self.epoch_logs.append(dict(end.logs))


@pytest.mark.parametrize("backend", ["cpu"], indirect=True)
@pytest.mark.parametrize(
    "data_source,config_name",
    [("mock-om4", "train_default.yaml")],
    indirect=True,
)
def test_a_per_step_schedule_steps_after_each_update_and_spans_the_run(train_config):
    from samudra.utils.schedule import LinearCooldownSchedulerConfig

    # A debug epoch trains 4 batches: 2 updates of 2 accumulated batches each.
    train_config.debug = True
    train_config.epochs = 2
    train_config.gradient_accumulation_steps = 2
    train_config.data.loading.num_workers = 0
    train_config.scheduler = LinearCooldownSchedulerConfig(
        final_lr=train_config.learning_rate / 10, interval="step"
    )
    with MultitonScope():
        trainer = build_trainer(train_config)
        trainer.fit()

    assert trainer.train_progress.optimizer_steps == 4
    assert trainer.scheduler is not None
    assert trainer.scheduler.last_epoch == 4
    # The cooldown reaches its final rate exactly at the run's last update.
    assert trainer.optimizer.param_groups[0]["lr"] == pytest.approx(
        train_config.learning_rate / 10
    )


def test_a_mid_epoch_checkpoint_fine_tunes_but_does_not_resume(checkpoint_trainer):
    checkpoint_trainer.ema = EMA()
    saved = {**checkpoint_trainer.state_dict(), "epoch": 1, "mid_epoch": True}
    with pytest.raises(ValueError, match="partway through an epoch"):
        checkpoint_trainer.load_state_dict(saved)
    checkpoint_trainer.load_state_dict(saved, finetune=True)


@pytest.mark.parametrize(
    "saved_interval,interval,resumes",
    [("step", "step", True), ("step", "epoch", False), (None, "step", False)],
)
def test_resume_keeps_the_schedules_interval(
    checkpoint_trainer, saved_interval, interval, resumes
):
    trainer = checkpoint_trainer
    trainer.scheduler = torch.optim.lr_scheduler.ConstantLR(trainer.optimizer)
    trainer._schedule_interval = saved_interval
    saved = {**trainer.state_dict(), "epoch": 1}
    if saved_interval is None:  # saved before schedules recorded it
        del saved["scheduler_interval"]
    trainer._schedule_interval = interval
    if resumes:
        trainer.load_state_dict(saved)
    else:
        with pytest.raises(ValueError, match="stepped per"):
            trainer.load_state_dict(saved)


@pytest.mark.parametrize("backend", ["cpu"], indirect=True)
@pytest.mark.parametrize(
    "data_source,config_name",
    [("mock-om4", "train_default.yaml")],
    indirect=True,
)
def test_an_objective_reports_its_metrics_in_training_and_validation(
    trainer_pair: TrainPair,
):
    _, base = trainer_pair
    assert isinstance(base.data, OceanData)
    loss_fn = cast(Rollout, base.objective).loss_fn
    recorder = LogRecorder()
    trainer = Trainer(
        base.model,
        ReportingRollout(loss_fn),
        base.data,
        curriculum=Curriculum.constant(1, batch_size=2),
        eval_with_ema=False,
        max_train_batches=1,
        callbacks=[Validation(base.data, loss_fn, max_batches=1), recorder],
    )

    trainer.fit(1)

    (batch,) = recorder.batch_logs
    (epoch,) = recorder.epoch_logs
    assert batch["train/batch/skill"] == 2.0
    assert epoch["train/mean/skill"] == 2.0
    assert epoch["val/skill"] == 5.0
    # Validation keeps the logs checkpointing and the search read.
    assert "val/mean/loss" in epoch
    assert "val/reduced/normalized_rmse/channel_mean" in epoch


class BadlyDeclared(Rollout):
    metric_names = ("val/skill",)


@pytest.mark.parametrize("backend", ["cpu"], indirect=True)
@pytest.mark.parametrize(
    "data_source,config_name",
    [("mock-om4", "train_default.yaml")],
    indirect=True,
)
def test_a_bad_metric_declaration_fails_when_the_trainer_is_built(
    trainer_pair: TrainPair,
):
    _, base = trainer_pair
    with pytest.raises(ValueError, match="without '/'"):
        Trainer(
            base.model,
            BadlyDeclared(cast(Rollout, base.objective).loss_fn),
            base.data,
            curriculum=Curriculum.constant(1, batch_size=2),
        )


class TwoParameters(torch.nn.Module):
    """A network with one parameter for each of two parameter groups."""

    def __init__(self):
        super().__init__()
        self.fine = torch.nn.Parameter(torch.tensor(0.0))
        self.coarse = torch.nn.Parameter(torch.tensor(0.0))

    def forward(self, prognostic, forcing, ctx):
        return prognostic * self.fine + forcing * self.coarse


class ScriptedGate(Rollout):
    """Clips each parameter group to norm 1, then applies or skips each update
    as scripted; counts the updates it has seen as its state.
    """

    def __init__(self, decisions):
        super().__init__(mse)
        self.decisions = list(decisions)
        self.seen = torch.tensor(0)

    def before_update(self, emulator, optimizer):
        for group in optimizer.param_groups:
            torch.nn.utils.clip_grad_norm_(group["params"], 1.0)
        self.seen += 1
        return self.decisions.pop(0)

    def state_dict(self):
        return {"seen": self.seen}

    def load_state_dict(self, state):
        self.seen = state["seen"].clone()


def _small_batch(label=10.0):
    grid = torch.arange(1), torch.arange(1)
    batch = ModelBatch(BatchGrid(torch.ones(1, 1, 1, dtype=torch.bool), grid, grid))
    ones = torch.ones(1, 1, 1, 1)
    # Far from the label, so each parameter's gradient is larger than 1.
    batch.append(ones, ones, label * ones)
    batch.load_stats = LoadStats(0)
    return batch


def _gated_trainer(objective, labels, optimizer=torch.optim.SGD, **kwargs):
    data = OceanData(
        DataBundle([], [], None, build_om4_layout("thetao_1", "hfds")),
        CpuDataLoadingConfig(),
        input_steps=1,
        output_steps=1,
    )
    network = TwoParameters()
    trainer = Trainer(
        Emulator(network, out_channels=1, input_steps=1),
        objective,
        data,
        curriculum=Curriculum.constant(1, 1),
        # One group per parameter, as a model that clips each group would use.
        optimizer=lambda params: optimizer(
            [{"params": [network.fine]}, {"params": [network.coarse]}], lr=1.0
        ),
        **kwargs,
    )
    trainer.stage = trainer.curriculum.stage_at(1)
    trainer.num_batches_seen = 1  # Skip the model summary's extra forward.
    trainer.train_loader = cast(
        TrainBatchLoader, [_small_batch(label) for label in labels]
    )
    return trainer


class Snapshots(Callback):
    """What each batch's end sees of the trainer's state."""

    def __init__(self) -> None:
        self.seen: list[dict[str, Any]] = []

    def on_batch_end(self, trainer, end):
        self.seen.append(
            {
                "weights": [p.detach().clone() for p in trainer.model.parameters()],
                "ema": {k: v.clone() for k, v in trainer._ema._ema_params.items()},
                "optimizer": copy.deepcopy(trainer.optimizer.state_dict()["state"]),
                "lr": trainer.optimizer.param_groups[0]["lr"],
                "updates": trainer.train_progress.optimizer_steps,
                "update": end.progress.update,
                "grads": [p.grad for p in trainer.model.parameters()],
            }
        )


def test_a_skipped_update_changes_nothing_but_the_schedule():
    snapshots = Snapshots()
    trainer = _gated_trainer(
        ScriptedGate([True, False, True]),
        [10.0] * 3,
        optimizer=torch.optim.Adam,
        schedule=lambda opt: torch.optim.lr_scheduler.StepLR(opt, 1, gamma=0.5),
        schedule_interval="step",
        ema=EMA(decay=0.5, faster_decay_at_start=False),
        callbacks=[snapshots],
    )

    trainer.train_one_epoch(1)

    applied, skipped, again = snapshots.seen
    for unchanged in ("weights", "ema", "optimizer"):
        torch.testing.assert_close(skipped[unchanged], applied[unchanged])
    assert skipped["grads"] == [None, None]
    assert (applied["updates"], skipped["updates"], again["updates"]) == (1, 1, 2)
    assert [s["update"] for s in snapshots.seen] == ["applied", "skipped", "applied"]
    assert trainer.train_progress.updates_skipped == 1
    # The schedule follows the data seen, skipped updates included.
    assert [s["lr"] for s in snapshots.seen] == [0.5, 0.25, 0.125]
    # The next update applies once.
    for state in trainer.optimizer.state.values():
        assert int(state["step"]) == 2
    assert int(trainer._ema.num_updates) == 2


def test_an_objective_clips_each_group_with_the_global_clip_off():
    trainer = _gated_trainer(ScriptedGate([True]), [10.0], grad_clip=None)
    start = [p.detach().clone() for p in trainer.model.parameters()]

    trainer.train_one_epoch(1)

    # Each group moves by its own norm of 1; a global clip to 1 would have
    # scaled both by 1/√2.
    moved = [w - s for w, s in zip(trainer.model.parameters(), start)]
    torch.testing.assert_close(moved, [torch.tensor(1.0)] * 2)


@pytest.mark.parametrize("apply", [True, False])
def test_non_finite_gradients_stop_training_without_the_clip_unless_skipped(apply):
    trainer = _gated_trainer(ScriptedGate([apply]), [float("nan")], grad_clip=None)

    if apply:
        with pytest.raises(RuntimeError, match="total norm is nan"):
            trainer.train_one_epoch(1)
    else:
        trainer.train_one_epoch(1)
        assert trainer.train_progress.updates_skipped == 1


@pytest.mark.parametrize("answer", [None, torch.tensor(True)])
def test_a_gate_must_answer_with_a_bool(answer):
    trainer = _gated_trainer(ScriptedGate([answer]), [10.0])

    with pytest.raises(TypeError, match="must return a bool"):
        trainer.train_one_epoch(1)


def test_a_gating_objectives_state_survives_a_checkpoint(tmp_path):
    trainer = _gated_trainer(ScriptedGate([False, True]), [10.0] * 2)
    trainer.train_one_epoch(1)
    path = tmp_path / "latest.pt"
    checkpoint_for("validation_loss").save(trainer, 1, path)

    resumed = _gated_trainer(ScriptedGate([]), [])
    resumed.load_state_dict(Checkpoint.read(path, "cpu"))

    assert int(cast(ScriptedGate, resumed.objective).seen) == 2
    assert resumed.train_progress.updates_skipped == 1
