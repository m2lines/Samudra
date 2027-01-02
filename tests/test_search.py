# SPDX-FileCopyrightText: 2026 Samudra Authors
#
# SPDX-License-Identifier: Apache-2.0

import json
from pathlib import Path

import pandas as pd
import pytest
import yaml
from pydantic import ValidationError

from samudra.config import TrainConfig
from samudra.search import SearchConfig
from samudra.search.config import ArtifactConfig, SlurmExecutorConfig
from samudra.search.executors import LocalExecutor, SlurmExecutor
from samudra.utils.location import S3Location
from samudra.utils.schedule import CosineSchedulerConfig
from samudra.utils.training_summary import (
    write_search_metrics,
    write_search_worker_status,
    write_training_summary,
)


def config(tmp_path: Path, *, executor: str = "local") -> SearchConfig:
    executor_config = {"type": "local", "output_dir": tmp_path / "runs"}
    if executor == "slurm":
        harness = tmp_path / "train.sbatch"
        harness.touch()
        executor_config = {
            "type": "slurm",
            "output_dir": tmp_path / "runs",
            "harness": harness,
            "account": "account",
            "partition": "gpu",
            "apptainer_module": "singularity-ce/4.3.3",
        }
    return SearchConfig.model_validate(
        {
            "name": "test-search",
            "run_id": "test-search--run",
            "algorithm": {"type": "successive_halving", "rungs": [1, 3]},
            "metrics": ["best_validation_score", "train_loss"],
            "executor": executor_config,
            "allow_dirty": executor == "local",
            "candidates": [
                {"name": "anchor", "config": "anchor.yaml", "fixed": True},
                {"name": "a", "config": "a.yaml"},
                {"name": "b", "config": "b.yaml"},
                {"name": "c", "config": "c.yaml"},
            ],
        }
    )


def search_state(search, *, status="running") -> dict:
    """Build the complete durable state shape used by production controllers."""
    return {
        "name": search.config.name,
        "run_id": search.run_id,
        "created_at": "2026-01-01T00:00:00+00:00",
        "status": status,
        "provenance": {
            "commit": "f" * 40,
            "dirty": False,
            "package_version": "1.0",
        },
        "anchors": {"candidates": [], "results": []},
        "rungs": [
            {
                "index": index,
                "epochs": epochs,
                "candidates": [],
                "results": [],
                "promoted": [],
                "advanced": False,
            }
            for index, epochs in enumerate(search.rungs)
        ],
    }


def test_default_objective_promotes_by_configured_checkpoint_score(
    tmp_path, monkeypatch
):
    value = config(tmp_path).model_dump(mode="json")
    value.pop("metrics")
    search = SearchConfig.model_validate(value).build()
    assert search.config.metrics == ["best_validation_score"]
    search.search_dir.mkdir(parents=True)
    search.config_path.write_text("test", encoding="utf-8")
    state = search_state(search)
    state["rungs"][0]["candidates"] = ["a", "b", "c"]
    search.write_state(state)
    identity = {"metric": "rollout_rmse", "horizon": {"days": 360}}
    for name, loss, score in [("a", 0.1, 3.0), ("b", 0.3, 1.0), ("c", 0.2, 2.0)]:
        write_result(search, name, 0, loss)
        path = search.output_dir(name, 0) / "training_summary.json"
        summary = json.loads(path.read_text())
        summary.update(
            validation_loss=loss,
            best_validation_score=score,
            validation_checkpoint_identity=identity,
        )
        path.write_text(json.dumps(summary), encoding="utf-8")
    monkeypatch.setattr(search.executor, "submit_rung", lambda *args: None)
    search.advance(0)
    updated = search.read_state()
    assert updated["rungs"][0]["promoted"] == ["b", "c"]
    results = pd.read_parquet(search.results_parquet_path)
    assert results.iloc[0]["validation_checkpoint_identity"]["metric"] == "rollout_rmse"


def test_config_validates_objective_and_rungs(tmp_path):
    value = config(tmp_path).model_dump(mode="json")
    value["metrics"] = ["train_loss"]
    with pytest.raises(ValidationError, match="best_validation_score"):
        SearchConfig.model_validate(value)

    value["metrics"] = ["best_validation_score"]
    value["algorithm"]["rungs"] = [3, 1]
    with pytest.raises(ValidationError, match="strictly increasing"):
        SearchConfig.model_validate(value)

    value["algorithm"]["rungs"] = [1, 3]
    value["algorithm"]["minimum_promoted"] = 4
    with pytest.raises(ValidationError, match=r"non-fixed candidates \(3\)"):
        SearchConfig.model_validate(value)


def test_config_rejects_candidate_names_with_colliding_resource_slugs(tmp_path):
    value = config(tmp_path).model_dump(mode="json")
    value["candidates"][1]["name"] = "same name"
    value["candidates"][2]["name"] = "same-name"

    with pytest.raises(ValidationError, match="unique after slug normalization"):
        SearchConfig.model_validate(value)


def test_slurm_rejects_dirty_worktree_before_submission(tmp_path):
    value = config(tmp_path, executor="slurm").model_dump(mode="json")
    value["allow_dirty"] = True

    with pytest.raises(ValidationError, match="only supported by the local executor"):
        SearchConfig.model_validate(value)


def test_executor_dictionary_is_an_explicit_extension_point(tmp_path):
    local = config(tmp_path).build()
    slurm = config(tmp_path, executor="slurm").build()
    assert isinstance(local.executor, LocalExecutor)
    assert isinstance(slurm.executor, SlurmExecutor)


def test_search_generates_a_readable_run_id_once(tmp_path, monkeypatch):
    search_config = config(tmp_path)
    search_config.run_id = None
    monkeypatch.setattr(
        "samudra.search.successive_halving._new_run_id",
        lambda name: f"{name}--20260813T192612.123456Z",
    )

    search = search_config.build()

    assert search.run_id == "test-search--20260813T192612.123456Z"
    assert search_config.run_id == search.run_id
    assert search.search_dir.name == search.run_id


def test_immutable_environment_uses_verified_commit_provenance(monkeypatch):
    from samudra.search.successive_halving import _git_provenance

    monkeypatch.setenv("SAMUDRA_CODE_COMMIT", "A" * 40)
    provenance = _git_provenance(allow_dirty=False)

    assert provenance is not None
    assert provenance["commit"] == "a" * 40
    assert provenance["dirty"] is False


def test_immutable_environment_rejects_ambiguous_commit(monkeypatch):
    from samudra.search.successive_halving import _git_provenance

    monkeypatch.setenv("SAMUDRA_CODE_COMMIT", "main")

    with pytest.raises(ValueError, match="full 40-character Git SHA"):
        _git_provenance(allow_dirty=False)


def _without_git_checkout(monkeypatch, *, editable: bool) -> None:
    monkeypatch.setattr(
        "samudra.search.successive_halving._git_provenance", lambda **kw: None
    )
    monkeypatch.setattr(
        "samudra.search.successive_halving._is_editable_install", lambda: editable
    )


def test_local_search_from_package_install_records_package_version(monkeypatch):
    from samudra.search.state import ProvenanceState
    from samudra.search.successive_halving import _code_provenance

    _without_git_checkout(monkeypatch, editable=False)
    provenance = ProvenanceState.model_validate(
        _code_provenance(allow_dirty=False, local=True)
    )

    assert provenance.source == "package"
    assert provenance.commit is None
    assert provenance.package_version


def test_package_install_without_git_executable_records_package_version(
    monkeypatch,
):
    from samudra.search import successive_halving

    def no_git(*args, **kwargs):
        raise FileNotFoundError("git")

    monkeypatch.delenv("SAMUDRA_CODE_COMMIT", raising=False)
    monkeypatch.setattr(successive_halving.subprocess, "run", no_git)
    monkeypatch.setattr(successive_halving, "_is_editable_install", lambda: False)

    provenance = successive_halving._code_provenance(allow_dirty=False, local=True)

    assert provenance["source"] == "package"


def test_slurm_search_without_git_checkout_fails(monkeypatch):
    from samudra.search.successive_halving import _code_provenance

    _without_git_checkout(monkeypatch, editable=False)
    with pytest.raises(ValueError, match="Cannot identify the code"):
        _code_provenance(allow_dirty=False, local=False)


def test_editable_install_without_git_checkout_fails(monkeypatch):
    from samudra.search.successive_halving import _code_provenance

    _without_git_checkout(monkeypatch, editable=True)
    with pytest.raises(ValueError, match="Cannot identify the code"):
        _code_provenance(allow_dirty=False, local=True)


def test_start_snapshots_resolved_candidate_configs(tmp_path, monkeypatch):
    search_config = config(tmp_path)
    search_config.executor.dry_run = True
    source = str(Path("tests/configs/train_default.yaml").resolve())
    for candidate in search_config.candidates:
        candidate.config = source
        candidate.args = ["--batch_size=1"]
    monkeypatch.setattr(
        "samudra.search.successive_halving._git_provenance",
        lambda allow_dirty: {
            "commit": "f" * 40,
            "dirty": False,
            "package_version": "1.0",
        },
    )
    search = search_config.build()

    state_path = search.start()

    bundled = SearchConfig.from_yaml_and_cli([str(search.config_path)])
    assert state_path.is_file()
    assert all(not candidate.args for candidate in bundled.candidates)
    assert all(Path(candidate.config).is_file() for candidate in bundled.candidates)


def test_slurm_probe_gates_fixed_anchors_at_search_start(tmp_path, monkeypatch):
    search_config = config(tmp_path, executor="slurm")
    assert isinstance(search_config.executor, SlurmExecutorConfig)
    search_config.executor.dry_run = True
    search_config.executor.rung0_probe = True
    source = str(Path("tests/configs/train_default.yaml").resolve())
    for candidate in search_config.candidates:
        candidate.config = source
    monkeypatch.setattr(
        "samudra.search.successive_halving._git_provenance",
        lambda allow_dirty: {
            "commit": "f" * 40,
            "dirty": False,
            "package_version": "1.0",
        },
    )

    search = search_config.build()
    search.start()

    state = search.read_state()
    assert "job_id" not in state["anchors"]
    assert state["rungs"][0]["probe"]["status"] == "submitted"


def test_start_snapshot_preserves_structured_s3_locations(tmp_path, monkeypatch):
    search_config = config(tmp_path)
    search_config.executor.dry_run = True
    train_config = TrainConfig.from_yaml_and_cli(
        [str(Path("tests/configs/train_default.yaml").resolve())]
    )
    train_config.data.sources[0].data_location = S3Location(
        endpoint_url="https://osn.example.test",
        anon=True,
        bucket="public",
        path="data/test.zarr",
    )
    source_path = tmp_path / "s3-train.yaml"
    source_path.write_text(
        yaml.safe_dump(train_config.model_dump(mode="json")), encoding="utf-8"
    )
    source = str(source_path)
    for candidate in search_config.candidates:
        candidate.config = source
    monkeypatch.setattr(
        "samudra.search.successive_halving._git_provenance",
        lambda allow_dirty: {
            "commit": "f" * 40,
            "dirty": False,
            "package_version": "1.0",
        },
    )
    search = search_config.build()

    search.start()

    bundled = SearchConfig.from_yaml_and_cli([str(search.config_path)])
    train_config = TrainConfig.from_yaml_and_cli([bundled.candidates[0].config])
    assert isinstance(train_config.data.sources[0].data_location, S3Location)
    assert train_config.data.sources[0].data_location.anon is True


def test_local_artifact_publisher_writes_queryable_research_record(
    tmp_path, monkeypatch
):
    search_config = config(tmp_path)
    search_config.executor.dry_run = True
    search_config.artifacts = ArtifactConfig.model_validate(
        {
            "destination": {"type": "local", "path": tmp_path / "published"},
            "checkpoints": "final",
            "public_url": "https://example.test/experiments",
        }
    )
    source = str(Path("tests/configs/train_default.yaml").resolve())
    for candidate in search_config.candidates:
        candidate.config = source
    monkeypatch.setattr(
        "samudra.search.successive_halving._git_provenance",
        lambda allow_dirty: {
            "commit": "f" * 40,
            "dirty": False,
            "package_version": "1.0",
        },
    )
    search = search_config.build()
    search.start()
    published = tmp_path / "published/test-search--run"
    published_state = json.loads((published / "state.json").read_text(encoding="utf-8"))
    assert published_state["status"] == "running"
    initial_results = pd.read_parquet(published / "results.parquet")
    assert initial_results.empty
    assert {"candidate", "rung", "best_validation_score"}.issubset(
        initial_results.columns
    )
    output = search.output_dir("a", 1)
    (output / "saved_nets").mkdir(parents=True)
    (output / "saved_nets/ckpt.pt").write_bytes(b"checkpoint")
    (output / "config.yaml").write_text("epochs: 3\n", encoding="utf-8")
    (output / "experiment.log").write_text("trained\n", encoding="utf-8")
    (output / "analysis").mkdir()
    (output / "analysis/loss.png").write_bytes(b"figure")
    write_search_metrics(output, {"candidate": "a", "epoch": 1, "loss": 0.5})
    write_search_metrics(output, {"candidate": "a", "epoch": 2, "loss": 0.25})
    state = search.read_state()
    state["rungs"][1]["results"] = [
        {
            "candidate": "a",
            "rung": 1,
            "epochs": 3,
            "eligible": True,
            "best_validation_score": 0.25,
            "train_loss": 0.2,
            "output_dir": str(output),
        }
    ]
    search._write_results(state)

    search.publish(state)

    assert (published / "results.parquet").is_file()
    assert (published / "epochs.parquet").is_file()
    assert (published / f"runs/{output.name}/saved_nets/ckpt.pt").is_file()
    epochs = pd.read_parquet(published / "epochs.parquet")
    assert epochs[["epoch", "loss"]].to_dict("records") == [
        {"epoch": 1, "loss": 0.5},
        {"epoch": 2, "loss": 0.25},
    ]
    catalog = pd.read_parquet(published / "artifacts.parquet")
    checkpoint = catalog[catalog["artifact"].str.endswith("ckpt.pt")].iloc[0]
    assert checkpoint["sha256"]
    assert checkpoint["public_url"].startswith(
        "https://example.test/experiments/test-search--run/"
    )
    figure = catalog[catalog["artifact"].str.endswith("loss.png")].iloc[0]
    assert figure["kind"] == "figure"
    assert figure["media_type"] == "image/png"
    assert figure["candidate"] == "a"
    report = catalog[catalog["artifact"] == "analysis/report.md"].iloc[0]
    assert report["kind"] == "report"
    assert report["media_type"] == "text/markdown"


def test_all_checkpoint_publication_includes_epoch_checkpoints(tmp_path):
    search_config = config(tmp_path)
    search_config.artifacts = ArtifactConfig.model_validate(
        {
            "destination": {"type": "local", "path": tmp_path / "published"},
            "checkpoints": "all",
        }
    )
    search = search_config.build()
    state = search_state(search)
    output = search.output_dir("a", 0)
    saved_nets = output / "saved_nets"
    saved_nets.mkdir(parents=True)
    epoch_checkpoint = saved_nets / "ckpt_1.pt"
    epoch_checkpoint.touch()
    state["rungs"][0]["results"] = [
        {
            "candidate": "a",
            "rung": 0,
            "eligible": True,
            "output_dir": str(output),
        }
    ]

    assert search.publisher is not None
    files = search.publisher._files(state)
    relative = f"runs/{output.name}/saved_nets/ckpt_1.pt"
    assert (epoch_checkpoint, relative) in files
    assert search.publisher._kind(relative) == "checkpoint"


def test_start_records_and_publishes_submission_failure(tmp_path, monkeypatch):
    search_config = config(tmp_path)
    search_config.executor.dry_run = True
    search_config.artifacts = ArtifactConfig.model_validate(
        {"destination": {"type": "local", "path": tmp_path / "published"}}
    )
    source = str(Path("tests/configs/train_default.yaml").resolve())
    for candidate in search_config.candidates:
        candidate.config = source
    monkeypatch.setattr(
        "samudra.search.successive_halving._git_provenance",
        lambda allow_dirty: {
            "commit": "f" * 40,
            "dirty": False,
            "package_version": "1.0",
        },
    )
    search = search_config.build()
    monkeypatch.setattr(search.executor, "submit_anchors", lambda state: None)

    def fail_submission(state, rung):
        raise RuntimeError("scheduler unavailable")

    monkeypatch.setattr(search.executor, "submit_rung", fail_submission)

    with pytest.raises(RuntimeError, match="scheduler unavailable"):
        search.start()

    local_state = search.read_state()
    published_state = json.loads(
        (tmp_path / "published/test-search--run/state.json").read_text(encoding="utf-8")
    )
    assert local_state["status"] == "failed"
    assert local_state["failure"]["stage"] == "submission"
    assert local_state["failure"]["type"] == "RuntimeError"
    assert local_state["failure"]["message"] == "scheduler unavailable"
    assert published_state == local_state


def test_s3_publication_is_executor_independent_and_uses_configured_endpoint(
    tmp_path, monkeypatch
):
    search_config = config(tmp_path)
    search_config.executor.dry_run = True
    search_config.artifacts = ArtifactConfig.model_validate(
        {
            "destination": {
                "type": "s3",
                "endpoint_url": "https://osn.example.test",
                "bucket": "public",
                "path": "experiments/searches",
                "anon": False,
            },
            "checkpoints": "none",
        }
    )
    source = str(Path("tests/configs/train_default.yaml").resolve())
    for candidate in search_config.candidates:
        candidate.config = source
    monkeypatch.setattr(
        "samudra.search.successive_halving._git_provenance",
        lambda allow_dirty: {
            "commit": "f" * 40,
            "dirty": False,
            "package_version": "1.0",
        },
    )
    uploaded = []

    class FakeS3:
        def exists(self, path):
            assert path == "public/experiments/searches/test-search--run"
            return False

        def put_file(self, source, destination):
            uploaded.append(destination)

    fake = FakeS3()
    monkeypatch.setattr(
        "samudra.search.artifacts.ArtifactPublisher._s3",
        staticmethod(lambda destination: fake),
    )

    search_config.build().start()

    assert "public/experiments/searches/test-search--run/config.yaml" in uploaded
    assert "public/experiments/searches/test-search--run/artifacts.parquet" in uploaded


def write_result(search, name: str, rung: int, validation: float) -> None:
    output = search.output_dir(name, rung)
    (output / "saved_nets").mkdir(parents=True)
    (output / "saved_nets/ckpt.pt").touch()
    (output / "training_summary.json").write_text(
        json.dumps(
            {
                "epoch": search.rungs[rung],
                "complete": True,
                "best_validation_score": validation,
                "train_loss": validation + 0.1,
                "optimizer_steps": 10,
                "executor": "local",
                "code_commit": "f" * 40,
            }
        ),
        encoding="utf-8",
    )


def test_ineligible_result_captures_bounded_scheduler_context(tmp_path):
    search = config(tmp_path).build()
    search.search_dir.mkdir(parents=True)
    logs = search.search_dir / "logs"
    logs.mkdir()
    state = search_state(search)
    state["anchors"]["candidates"] = ["anchor"]
    state["rungs"][0].update(candidates=["a", "b", "c"], job_id="123")
    search.write_state(state)
    (logs / "r0-123_1.out").write_text("starting\n", encoding="utf-8")
    (logs / "r0-123_1.err").write_text(
        "container runtime unavailable\n", encoding="utf-8"
    )

    result = search._result("b", 0)

    assert result["eligible"] is False
    assert "training_summary.json" in result["error"]
    assert result["scheduler_task_id"] == "123_1"
    assert result["scheduler_stdout_log"] == "logs/r0-123_1.out"
    assert result["scheduler_stderr_log"] == "logs/r0-123_1.err"


def test_nonfinite_metric_is_reported_as_divergence_not_missing_summary(tmp_path):
    search = config(tmp_path).build()
    search.search_dir.mkdir(parents=True)
    state = search_state(search)
    state["rungs"][0]["candidates"] = ["a"]
    search.write_state(state)
    output = search.output_dir("a", 0)
    (output / "saved_nets").mkdir(parents=True)
    (output / "saved_nets/ckpt.pt").touch()
    write_training_summary(
        output,
        {
            "epoch": 1,
            "complete": True,
            "best_validation_score": float("nan"),
            "train_loss": 1.0,
            "code_commit": "f" * 40,
        },
    )

    result = search._result("a", 0)

    assert result["eligible"] is False
    assert result["error"] == "metric 'best_validation_score' is not finite"


def test_worker_status_path_matches_published_catalog_key(tmp_path):
    search_config = config(tmp_path)
    search_config.artifacts = ArtifactConfig.model_validate(
        {"destination": {"type": "local", "path": tmp_path / "published"}}
    )
    search = search_config.build()
    search.search_dir.mkdir(parents=True)
    state = search_state(search)
    state["rungs"][0]["candidates"] = ["a"]
    search.write_state(state)
    write_result(search, "a", 0, 0.1)
    output = search.output_dir("a", 0)
    write_search_worker_status(output, "completed", optimizer_steps=10)

    result = search._result("a", 0)
    state["rungs"][0]["results"] = [result]
    assert result["worker_status_log"] == (
        f"runs/{output.name}/search_worker_status.json"
    )
    assert search.publisher is not None
    published_keys = {relative for _, relative in search.publisher._files(state)}
    assert result["worker_status_log"] in published_keys


def test_public_artifacts_exclude_raw_logs_by_default(tmp_path):
    search_config = config(tmp_path)
    search_config.artifacts = ArtifactConfig.model_validate(
        {"destination": {"type": "local", "path": tmp_path / "published"}}
    )
    search = search_config.build()
    search.search_dir.mkdir(parents=True)
    (search.search_dir / "logs").mkdir()
    (search.search_dir / "logs/r0.err").write_text(
        "WANDB_API_KEY=secret", encoding="utf-8"
    )
    state = search_state(search)

    assert search.publisher is not None
    published_keys = {relative for _, relative in search.publisher._files(state)}
    assert "logs/r0.err" not in published_keys


def test_artifact_retry_skips_objects_with_already_published_hashes(
    tmp_path, monkeypatch
):
    search_config = config(tmp_path)
    search_config.artifacts = ArtifactConfig.model_validate(
        {"destination": {"type": "local", "path": tmp_path / "published"}}
    )
    search = search_config.build()
    search.search_dir.mkdir(parents=True)
    state = search_state(search)
    search.write_state(state)
    search._write_results(state)
    calls: list[str] = []
    assert search.publisher is not None
    monkeypatch.setattr(
        search.publisher,
        "_put",
        lambda source, relative: calls.append(relative),
    )

    search.publish(state)
    first_counts = {relative: calls.count(relative) for relative in calls}
    search.publish(state)

    assert calls.count("state.json") == first_counts["state.json"] == 1
    assert calls.count("results.parquet") == first_counts["results.parquet"] == 1


def test_successive_halving_promotes_with_dataframe_and_reports_metrics(
    tmp_path, monkeypatch
):
    search_config = config(tmp_path)
    search = search_config.build()
    search.search_dir.mkdir(parents=True)
    search.config_path.write_text("test", encoding="utf-8")
    state = search_state(search)
    state["anchors"]["candidates"] = ["anchor"]
    state["rungs"][0]["candidates"] = ["a", "b", "c"]
    search.write_state(state)
    for name, score in {"a": 0.3, "b": 0.1, "c": 0.2}.items():
        write_result(search, name, 0, score)
    submitted = []
    monkeypatch.setattr(
        search.executor,
        "submit_rung",
        lambda state, rung: submitted.append(
            (rung, state["rungs"][rung]["candidates"])
        ),
    )

    search.advance(0)

    updated = search.read_state()
    assert updated["rungs"][0]["promoted"] == ["b", "c"]
    assert submitted == [(1, ["b", "c"])]
    report = search.results_path.read_text(encoding="utf-8")
    assert "best_validation_score" in report
    assert "train_loss" in report
    markdown = (search.search_dir / "analysis/report.md").read_text(encoding="utf-8")
    assert "## Latest eligible result per candidate" in markdown
    assert "`b` | 0 | 1 | 0.1" in markdown
    assert "`b`, `c`" in markdown


@pytest.mark.parametrize(
    "mode,promoted,described",
    [
        ("max", ["a", "c"], "(max of `val/skill`)"),
        ({"target": 0.22}, ["c", "a"], "(nearest 0.22 of `val/skill`)"),
    ],
)
def test_promotion_ranks_by_the_score_mode(
    tmp_path, monkeypatch, mode, promoted, described
):
    search = config(tmp_path).build()
    search.search_dir.mkdir(parents=True)
    search.config_path.write_text("test", encoding="utf-8")
    state = search_state(search)
    state["score"] = {"metric": "val/skill", "mode": mode}
    state["rungs"][0]["candidates"] = ["a", "b", "c"]
    search.write_state(state)
    for name, score in {"a": 0.3, "b": 0.1, "c": 0.2}.items():
        write_result(search, name, 0, score)
    monkeypatch.setattr(search.executor, "submit_rung", lambda *args: None)

    search.advance(0)

    assert search.read_state()["rungs"][0]["promoted"] == promoted
    markdown = (search.search_dir / "analysis/report.md").read_text(encoding="utf-8")
    assert described in markdown
    # The report ranks by the mode too, and shows the raw scores.
    assert f"| 1 | `{promoted[0]}` | 0 | 1 | " in markdown


def test_local_executor_runs_tasks_then_advances(tmp_path, monkeypatch):
    search = config(tmp_path).build()
    search.search_dir.mkdir(parents=True)
    state = search_state(search, status="prepared")
    state["rungs"][0]["candidates"] = ["a", "b"]
    search.write_state(state)
    events: list[tuple[object, ...]] = []
    monkeypatch.setattr(
        search,
        "train_task",
        lambda rung, task, anchor: events.append(("train", rung, task, anchor)),
    )
    monkeypatch.setattr(
        search, "advance", lambda rung: events.append(("advance", rung))
    )

    search.executor.submit_rung(state, 0)

    assert events == [
        ("train", 0, 0, False),
        ("train", 0, 1, False),
        ("advance", 0),
    ]


def test_advance_retry_finishes_publication_and_submission(tmp_path, monkeypatch):
    search = config(tmp_path).build()
    search.search_dir.mkdir(parents=True)
    state = search_state(search)
    state["rungs"][0].update(
        advanced=True,
        results=[{"candidate": "a"}],
        candidates=["a"],
        promoted=["a"],
    )
    state["rungs"][1].update(candidates=["a"], job_id="orphaned-array")
    search.write_state(state)
    events: list[object] = []
    monkeypatch.setattr(search, "_write_results", lambda state: events.append("write"))
    monkeypatch.setattr(search, "_write_report", lambda state: events.append("report"))
    monkeypatch.setattr(search, "publish", lambda state: events.append("publish"))
    monkeypatch.setattr(
        search.executor,
        "submit_rung",
        lambda state, rung: events.append(("submit", rung)),
    )

    search.advance(0)

    assert events == [
        "write",
        "publish",
        ("submit", 1),
        "report",
        "publish",
    ]


def test_report_failure_does_not_block_next_rung_submission(tmp_path, monkeypatch):
    search = config(tmp_path).build()
    search.search_dir.mkdir(parents=True)
    state = search_state(search)
    state["rungs"][0]["candidates"] = ["a", "b", "c"]
    search.write_state(state)
    for name, score in {"a": 0.3, "b": 0.1, "c": 0.2}.items():
        write_result(search, name, 0, score)
    submitted = []
    monkeypatch.setattr(
        search.executor,
        "submit_rung",
        lambda state, rung: submitted.append(rung),
    )
    monkeypatch.setattr(
        search,
        "_write_report",
        lambda state: (_ for _ in ()).throw(RuntimeError("report failed")),
    )

    with pytest.raises(RuntimeError, match="report failed"):
        search.advance(0)

    assert submitted == [1]
    assert search.read_state()["rungs"][0]["advanced"] is True


def test_final_rung_with_failed_jobs_is_partial_not_complete(tmp_path):
    search = config(tmp_path).build()
    search.search_dir.mkdir(parents=True)
    search.config_path.write_text("test", encoding="utf-8")
    state = search_state(search)
    state["rungs"][0].update(candidates=["a", "b"], promoted=["a", "b"], advanced=True)
    state["rungs"][1]["candidates"] = ["a", "b"]
    search.write_state(state)
    write_result(search, "a", 1, 0.1)

    search.advance(1)

    updated = search.read_state()
    assert updated["status"] == "partial"
    assert updated["rungs"][1]["results"][0]["eligible"] is True
    assert updated["rungs"][1]["results"][1]["eligible"] is False
    report = (search.search_dir / "analysis/report.md").read_text(encoding="utf-8")
    assert "Best completed finalist" in report


def test_intermediate_worker_failure_makes_terminal_search_partial(tmp_path):
    search = config(tmp_path).build()
    search.search_dir.mkdir(parents=True)
    search.config_path.write_text("test", encoding="utf-8")
    state = search_state(search)
    state["rungs"][0].update(
        candidates=["a", "b"],
        promoted=["a"],
        advanced=True,
        results=[
            {"candidate": "a", "rung": 0, "eligible": True},
            {"candidate": "b", "rung": 0, "eligible": False, "error": "OOM"},
        ],
    )
    state["rungs"][1]["candidates"] = ["a"]
    search.write_state(state)
    write_result(search, "a", 1, 0.1)

    search.advance(1)

    assert search.read_state()["status"] == "partial"
    report = (search.search_dir / "analysis/report.md").read_text(encoding="utf-8")
    assert "Best completed finalist" in report


def test_rank_zero_refuses_to_overwrite_existing_worker_output(tmp_path, monkeypatch):
    search = config(tmp_path).build()
    search.search_dir.mkdir(parents=True)
    state = search_state(search)
    state["rungs"][0]["candidates"] = ["a"]
    search.write_state(state)
    search.output_dir("a", 0).mkdir(parents=True)
    monkeypatch.setenv("RANK", "0")

    with pytest.raises(ValueError, match="Refusing to overwrite"):
        search.train_task(0, 0, anchor=False)


def test_state_schema_rejects_incomplete_persistent_state(tmp_path):
    search = config(tmp_path).build()
    search.search_dir.mkdir(parents=True)

    with pytest.raises(ValidationError, match="rungs.0.epochs"):
        search.write_state(
            {
                **search_state(search),
                "rungs": [{"candidates": ["a"]}],
            }
        )


def test_task_builds_train_config_and_calls_trainer_directly(tmp_path, monkeypatch):
    search_config = config(tmp_path)
    search_config.artifacts = ArtifactConfig.model_validate(
        {"destination": {"type": "local", "path": tmp_path / "published"}}
    )
    candidate_config = TrainConfig.from_yaml_and_cli(
        [str(Path("tests/configs/train_default.yaml").resolve())]
    )
    candidate_config.scheduler = CosineSchedulerConfig()
    candidate_path = tmp_path / "candidate.yaml"
    candidate_path.write_text(
        yaml.safe_dump(candidate_config.model_dump(mode="json")), encoding="utf-8"
    )
    search_config.candidates = [
        search_config.candidates[1].model_copy(update={"config": str(candidate_path)})
    ]
    search = search_config.build()
    search.search_dir.mkdir(parents=True)
    state = search_state(search)
    state["rungs"][0]["candidates"] = ["a"]
    search.write_state(state)
    received = []

    class FakeTrainer:
        def __init__(self, train_config):
            received.append(train_config)
            self.num_batches_seen = 0
            self.train_progress = type("Progress", (), {"optimizer_steps": 0})()

        def fit(self, epochs):
            received.append(("fit", epochs))

    monkeypatch.setattr("samudra.search.successive_halving.build_trainer", FakeTrainer)
    monkeypatch.setattr(
        "samudra.search.successive_halving.handle_logging", lambda *args: None
    )
    monkeypatch.setattr(
        "samudra.search.successive_halving.handle_warnings", lambda: None
    )

    search.train_task(0, 0, anchor=False)

    train_config = received[0]
    assert train_config.epochs == 1
    assert train_config.scheduler is not None
    assert train_config.scheduler.target_epochs == 3
    assert train_config.experiment.search.candidate == "a"
    assert train_config.experiment.search.artifacts_uri == str(
        tmp_path / "published/test-search--run"
    )
    assert train_config.experiment.wandb.group == "test-search--run"
    assert "search" in train_config.experiment.wandb.tags
    assert received[1] == ("fit", 1)


def test_slurm_executor_submits_array_and_automatic_advance(tmp_path, monkeypatch):
    search = config(tmp_path, executor="slurm").build()
    search.search_dir.mkdir(parents=True)
    state = search_state(search, status="prepared")
    state["rungs"][0]["candidates"] = ["a", "b"]
    search.write_state(state)
    commands = []

    def submit(command):
        commands.append(command)
        return str(len(commands))

    monkeypatch.setattr(
        search.executor,
        "_submit",
        submit,
    )

    search.executor.submit_rung(state, 0)

    assert "--array=0-1%2" in commands[0]
    assert f"--chdir={tmp_path / 'runs'}" in commands[0]
    assert "APPTAINER_MODULE=singularity-ce/4.3.3" in next(
        value for value in commands[0] if value.startswith("--export=")
    )
    assert any(value.startswith("--dependency=afterany:1") for value in commands[1])
    assert f"--chdir={tmp_path / 'runs'}" in commands[1]
    assert f"--export=ALL,SAMUDRA_CODE_COMMIT={'f' * 40}" in commands[1]
    assert "module load singularity-ce/4.3.3" in commands[1][-1]
    assert "samudra.search.worker" in commands[1][-1]
    saved = search.read_state()["rungs"][0]
    assert saved["job_id"] == "1"
    assert saved["controller_job_id"] == "2"


def test_slurm_reuses_array_when_controller_submission_is_retried(
    tmp_path, monkeypatch
):
    search = config(tmp_path, executor="slurm").build()
    search.search_dir.mkdir(parents=True)
    state = search_state(search, status="prepared")
    state["rungs"][0]["candidates"] = ["a"]
    search.write_state(state)
    submissions = 0

    def submit(command):
        nonlocal submissions
        submissions += 1
        if submissions == 2:
            raise RuntimeError("controller submission failed")
        return "array-job"

    monkeypatch.setattr(search.executor, "_submit", submit)

    with pytest.raises(RuntimeError, match="controller submission failed"):
        search.executor.submit_rung(state, 0)

    saved = search.read_state()
    assert saved["status"] == "running"
    assert saved["rungs"][0]["job_id"] == "array-job"
    assert "controller_job_id" not in saved["rungs"][0]

    search.executor.submit_rung(saved, 0)

    assert submissions == 3
    saved = search.read_state()
    assert saved["rungs"][0]["job_id"] == "array-job"
    assert saved["rungs"][0]["controller_job_id"] == "array-job"


def test_slurm_probe_gates_first_rung_array(tmp_path, monkeypatch):
    search_config = config(tmp_path, executor="slurm")
    assert isinstance(search_config.executor, SlurmExecutorConfig)
    search_config.executor.rung0_probe = True
    search = search_config.build()
    search.search_dir.mkdir(parents=True)
    state = search_state(search, status="prepared")
    state["rungs"][0]["candidates"] = ["a", "b"]
    search.write_state(state)
    commands = []

    def submit(command):
        commands.append(command)
        return str(len(commands))

    monkeypatch.setattr(search.executor, "_submit", submit)

    search.executor.submit_rung(state, 0)

    assert len(commands) == 2
    assert "--array=0-0%1" in commands[0]
    assert "r0-probe" in next(
        value for value in commands[0] if value.startswith("--output=")
    )
    assert "SAMUDRA_MODULE_ARGS=probe " in next(
        value for value in commands[0] if value.startswith("--export=")
    )
    assert "module load singularity-ce/4.3.3" in commands[1][-1]
    assert "release-probe" in commands[1][-1]
    saved = search.read_state()
    assert saved["status"] == "validating"
    assert saved["rungs"][0]["probe"] == {
        "candidate": "a",
        "job_id": "1",
        "controller_job_id": "2",
        "status": "submitted",
    }


def test_successful_probe_releases_full_rung(tmp_path, monkeypatch):
    monkeypatch.setenv("SAMUDRA_CODE_COMMIT", "f" * 40)
    search = config(tmp_path, executor="slurm").build()
    search.search_dir.mkdir(parents=True)
    state = search_state(search, status="validating")
    state["rungs"][0].update(
        candidates=["a", "b"],
        probe={
            "candidate": "a",
            "job_id": "1",
            "controller_job_id": "2",
            "status": "submitted",
        },
    )
    search.write_state(state)
    output = search.search_dir / "probe/a"
    output.mkdir(parents=True)
    write_search_worker_status(
        output,
        "completed",
        optimizer_steps=1,
        batches_seen=32,
    )
    released: list[object] = []
    monkeypatch.setattr(
        search.executor,
        "submit_anchors",
        lambda state: released.append("anchors"),
    )
    monkeypatch.setattr(
        search.executor,
        "submit_validated_rung",
        lambda state, rung: released.append(("rung", rung)),
    )

    search.release_probe(0)

    updated = search.read_state()
    assert updated["rungs"][0]["probe"]["status"] == "complete"
    assert updated["rungs"][0]["probe"]["optimizer_steps"] == 1
    assert released == ["anchors", ("rung", 0)]


def test_failed_probe_terminates_search_before_array(tmp_path, monkeypatch):
    monkeypatch.setenv("SAMUDRA_CODE_COMMIT", "f" * 40)
    search = config(tmp_path, executor="slurm").build()
    search.search_dir.mkdir(parents=True)
    state = search_state(search, status="validating")
    state["rungs"][0].update(
        candidates=["a", "b"],
        probe={
            "candidate": "a",
            "job_id": "1",
            "controller_job_id": "2",
            "status": "submitted",
        },
    )
    search.write_state(state)
    output = search.search_dir / "probe/a"
    output.mkdir(parents=True)
    write_search_worker_status(output, "failed", error="bad data")
    monkeypatch.setattr(search, "publish", lambda state: None)

    with pytest.raises(ValueError, match="probe failed"):
        search.release_probe(0)

    updated = search.read_state()
    assert updated["status"] == "failed"
    assert updated["failure"]["stage"] == "rung_probe"
    assert updated["rungs"][0]["probe"]["status"] == "failed"


@pytest.mark.parametrize(
    "problem",
    [
        "schedule",
        "metric_schedule",
        "score",
        "anchor_score",
        "horizon",
        "steps_forward",
        "validation_every",
    ],
)
def test_search_rejects_incomparable_scores_before_launch(
    tmp_path, monkeypatch, problem
):
    search_config = config(tmp_path)
    source = str(Path("tests/configs/train_default.yaml").resolve())
    for candidate in search_config.candidates:
        candidate.config = source
        candidate.args = [
            "--validation_score=rollout_rmse",
            "--rollout_validation.days=[90]",
            "--rollout_validation.frequency=1",
        ]
    if problem == "schedule":
        search_config.candidates[1].args[-1] = "--rollout_validation.frequency=4"
        message = "every rung endpoint"
    elif problem == "metric_schedule":
        # A metric named under rollout_val/ needs rollout validation as rollout_rmse does.
        for candidate in search_config.candidates:
            candidate.args[0] = (
                "--validation_score="
                '{"metric": "rollout_val/90d/normalized_rmse/channel_mean"}'
            )
        search_config.candidates[1].args[-1] = "--rollout_validation.frequency=4"
        message = "every rung endpoint"
    elif problem == "score":
        search_config.candidates[1].args[0] = "--validation_score=one_step_rmse"
        message = "same validation score and rollout config"
    elif problem == "anchor_score":
        # The report ranks the fixed anchor by the competitors' score.
        search_config.candidates[0].args[0] = "--validation_score=one_step_rmse"
        message = "Fixed anchor anchor scores"
    elif problem == "validation_every":
        search_config.candidates[1].args.append("--validation_every.epochs=2")
        message = "reads one-step validation every epoch"
    elif problem == "steps_forward":
        search_config.candidates[1].args.append("--rollout_validation.steps_forward=7")
        message = "same validation score and rollout config"
    else:
        search_config.candidates[1].args[1] = "--rollout_validation.days=[360]"
        message = "same validation score and rollout config"
    monkeypatch.setattr(
        "samudra.search.successive_halving._git_provenance", lambda **kw: {}
    )
    search = search_config.build()
    with pytest.raises(ValueError, match=message):
        search.start()
    assert not search.search_dir.exists()
