# SPDX-FileCopyrightText: 2026 Samudra Authors
# SPDX-License-Identifier: Apache-2.0
"""Bounded Rust/prefetch/DDP qualification with matched checkpoint comparisons."""

import gc
import hashlib
import json
import math
import os
import resource
import subprocess
import time
from collections.abc import Mapping, Sequence
from typing import Any

import torch
import torch.distributed as dist

from samudra.backend import init_train_backend
from samudra.models.surface_initialized import SurfaceInitializedModel
from samudra.observations import training as baseline
from samudra.observations.config import ObservationTrainConfig
from samudra.observations.constants import FORECAST_STEPS
from samudra.observations.pipeline import World, pin_host_tensor
from samudra.observations.qualify import equal_tree
from samudra.observations.state import TrainingState, write_json
from samudra.observations.train import build_sources, init_tracking
from samudra.utils.distributed import set_seed


def input_parity(
    cfg: ObservationTrainConfig, native: baseline.Sources
) -> list[dict[str, Any]]:
    """Compare real fresh and shifted replay windows, including all loss tensors."""
    config = cfg.model_copy(deep=True)
    # The Python reference reads the original stores, without any Rust cache.
    config.data.loading = None
    config.data.native_om4 = config.data.native_om4_proof_sha256 = None
    python = build_sources(config, torch.device("cpu"))
    checks = []
    origins: dict[str, Sequence[str | int]] = {"obs": ["1993-05", "2001-01"]}
    if "om4" in native.models:
        origins["om4"] = [
            index
            for index in range(len(native.models["om4"].windows))
            if native.layout("om4", index, 1) is not None
        ][:2]
    for source, starts in origins.items():
        for origin in starts:
            for month in (0, 1):
                actual = dict(native.load(source, origin, month))
                expected = dict(python.load(source, origin, month))
                keys = [
                    key for key in expected if isinstance(expected[key], torch.Tensor)
                ]
                for key in keys:
                    torch.testing.assert_close(
                        actual[key], expected[key], rtol=0, atol=0, equal_nan=True
                    )
                checks.append(
                    dict(source=source, origin=origin, month=month, tensors=keys)
                )
    return checks


def state_dict_digest(values: Mapping[str, Any]) -> str:
    """Hash a state dict's tensors and its modules' extra state."""
    digest = hashlib.sha256()

    def update(value: Any) -> None:
        if isinstance(value, torch.Tensor):
            digest.update(
                value.detach()
                .cpu()
                .contiguous()
                .reshape(-1)
                .view(torch.uint8)
                .numpy()
                .tobytes()
            )
        elif isinstance(value, Mapping):
            for key in sorted(value):
                digest.update(repr(key).encode())
                update(value[key])
        else:
            digest.update(repr(value).encode())

    for name, value in values.items():
        digest.update(name.encode())
        update(value)
    return digest.hexdigest()


def model_digest(model: torch.nn.Module) -> str:
    return state_dict_digest(model.state_dict())


def nvidia_smi_uuid(value: object) -> str:
    """NVML needs GPU- before the UUID returned by PyTorch's CUDA properties."""
    value = str(value)
    return value if value.startswith("GPU-") else f"GPU-{value}"


def verify_telemetry_devices(uuids: Sequence[str]) -> None:
    actual = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=uuid",
            "--format=csv,noheader,nounits",
            f"--id={','.join(uuids)}",
        ],
        text=True,
        timeout=15,
    )
    if sorted(actual.split()) != sorted(uuids):
        raise RuntimeError(f"GPU telemetry device mismatch: {actual!r}")


def run(cfg: ObservationTrainConfig) -> None:
    if cfg.engine != "pipeline" or cfg.data.loading is None:
        raise ValueError(
            "Scaling qualification requires the pipeline engine and Rust loading"
        )
    if (
        cfg.gradient_accumulation_steps != 8
        or cfg.main_updates < 32
        or cfg.post_training_updates != 2
    ):
        raise ValueError(
            "Qualify global batch eight, at least 32 main and two post-training updates"
        )
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    size = int(os.environ.get("WORLD_SIZE", "1"))
    device, distributed = init_train_backend("nccl" if size > 1 else "cuda")
    device = torch.device("cuda", torch.cuda.current_device())
    world = World(device)
    output = cfg.experiment.output_dir
    output.mkdir(parents=True, exist_ok=True)
    if world.broadcast(
        (output / "QUALIFIED.json").exists() if world.rank == 0 else None
    ):
        world.close()
        if distributed is not None:
            dist.destroy_process_group()
        return
    set_seed(cfg.experiment.rand_seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    # Exercise CUDA host staging before expensive archive checks/model setup.
    # OM4 validity broadcasts a spatial mask over the time dimension.
    spatial_mask = torch.arange(12).reshape(1, 1, 3, 4).remainder(2).bool()
    expanded_mask = spatial_mask.expand(1, 26, 3, 4)
    pinned = pin_host_tensor(expanded_mask)
    if not pinned.is_pinned():
        raise AssertionError("Host staging did not allocate pinned memory")
    torch.testing.assert_close(
        pinned.to(device, non_blocking=True).cpu(), expanded_mask, rtol=0, atol=0
    )
    if world.rank == 0:
        print(json.dumps({"event": "expanded_mask_cuda_staging_passed"}), flush=True)
    uuid = nvidia_smi_uuid(torch.cuda.get_device_properties(device).uuid)
    uuids = [uuid]
    if world.size > 1:
        uuids = [""] * world.size
        dist.all_gather_object(uuids, uuid, group=world.group)
    if world.rank == 0:
        verify_telemetry_devices(uuids)
    world.broadcast(True)
    started = time.time()
    sources = build_sources(cfg, torch.device("cpu"), verify_data=world.rank == 0)
    manifest = world.broadcast(
        baseline.run_manifest(cfg, sources.obs, sources) if world.rank == 0 else None
    )
    if world.rank == 0:
        path = output / "manifest.json"
        if path.exists() and json.loads(path.read_text()) != manifest:
            raise ValueError("Scaling output belongs to different code/data/config")
        write_json(manifest, path)
        cfg.save_yaml(output / "config.yaml")
        parity_path = output / "input-parity.json"
        if not parity_path.exists():
            write_json(input_parity(cfg, sources), parity_path)
    world.broadcast(True)
    data = sources.obs.to(device)
    model = cfg.model.build(data.grid["names"].tolist(), data.increment_scale).to(
        device
    )
    state = TrainingState(
        model,
        torch.optim.AdamW(
            model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay
        ),
        sources.names,
        cfg.experiment.rand_seed,
        config=cfg,
        ema_decay=cfg.ema_decay,
        faster_decay_at_start=cfg.faster_decay_at_start,
        replay_per_month=cfg.replay.per_month,
        replay_max_age=cfg.replay.max_age,
    )
    assert manifest is not None
    tracker = init_tracking(cfg, manifest) if world.rank == 0 else None
    records = []
    stage = "warmup"
    telemetry = telemetry_file = None
    if world.rank == 0:
        telemetry_file = (output / "gpu-utilization.csv").open("a")
        telemetry = subprocess.Popen(
            [
                "nvidia-smi",
                "--query-gpu=timestamp,uuid,utilization.gpu,utilization.memory,memory.used",
                "--format=csv,noheader,nounits",
                "--loop-ms=1000",
                f"--id={','.join(uuids)}",
            ],
            stdout=telemetry_file,
        )

    def record(value: dict[str, Any]) -> None:
        if telemetry is not None and telemetry.poll() is not None:
            raise RuntimeError("GPU utilization telemetry stopped unexpectedly")
        event = {"stage": stage, "timestamp": time.time(), **value}
        records.append(event)
        with (output / "scaling.jsonl").open("a") as stream:
            stream.write(json.dumps(event, allow_nan=False) + "\n")
        print(json.dumps(event, allow_nan=False), flush=True)
        if tracker is not None:
            tracker.log(
                {
                    key: number
                    for key, number in event.items()
                    if isinstance(number, (float, int))
                },
                step=len(records),
            )

    def validate(current: SurfaceInitializedModel) -> dict[str, float]:
        trajectory = data.trajectory(
            cfg.validation_origin, steps=FORECAST_STEPS, split="validation"
        )
        metrics = baseline.annual_metrics(current, data, trajectory)
        if metrics["rollout_val/365d/scored_channels"] != 29 or not all(
            math.isfinite(x) for x in metrics.values()
        ):
            raise AssertionError("Invalid annual observation metrics")
        return metrics

    def train_until(name: str, limit: int, *, prefetch: bool = True) -> None:
        nonlocal stage
        stage = name
        directory = output / name
        directory.mkdir(exist_ok=True)
        config = cfg.model_copy(update={"prefetch_enabled": prefetch})
        baseline.train(
            config,
            state,
            sources,
            directory,
            manifest,
            validate,
            record,
            stop_after=limit,
        )

    try:
        # Each stage repeats from a saved anchor after interruption. No unbounded
        # retraining or checkpoint from another world size is accepted.
        anchor = output / "warmup/ckpt.pt"
        if anchor.exists():
            state.restore(anchor, manifest)
        else:
            train_until("warmup", 4)
        for name, enabled in (("sync", False), ("async", True), ("sync-repeat", False)):
            state.restore(anchor, manifest)
            train_until(name, 20, prefetch=enabled)
        if world.rank == 0:
            expected = torch.load(
                output / "async/ckpt.pt", map_location="cpu", weights_only=False
            )
            for name in ("sync", "sync-repeat"):
                actual = torch.load(
                    output / name / "ckpt.pt", map_location="cpu", weights_only=False
                )
                equal_tree(actual, expected)
                del actual
            del expected
            gc.collect()
            record({"event": "exact_prefetch_and_resume", "updates": 20})
        world.broadcast(True)
        state.restore(output / "async/ckpt.pt", manifest)
        train_until("steady", cfg.main_updates)
        main_path = output / "steady/main.pt"
        parent_sha = baseline.digest(main_path) if world.rank == 0 else None
        fork = cfg.model_copy(
            update={
                "main_updates": 2 * cfg.main_updates,
                "milestone_updates": [2 * cfg.main_updates],
            }
        )
        fork_manifest = {**manifest, "config": fork.scientific_config()}
        state.restore(main_path, fork_manifest, fork=True)
        if state.in_post_training or state.updates != cfg.main_updates:
            raise AssertionError("Main continuation inherited post-training")
        state.restore(main_path, manifest)
        train_until("post-training", cfg.total_updates)
        if not state.in_post_training or state.ema.num_updates != 2:
            raise AssertionError("Post-training did not reset EMA exactly once")
        hashes = [model_digest(model)]
        if world.size > 1:
            hashes = [None] * world.size
            dist.all_gather_object(hashes, model_digest(model), group=world.group)
        if len(set(hashes)) != 1:
            raise AssertionError("DDP ranks disagree on final model weights")
        memory = {
            "rank": world.rank,
            "uuid": uuid,
            "peak_gpu_allocated_bytes": torch.cuda.max_memory_allocated(),
            "peak_gpu_reserved_bytes": torch.cuda.max_memory_reserved(),
            "peak_host_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            * 1024,
        }
        memories = [memory]
        if world.size > 1:
            memories = [None] * world.size
            dist.all_gather_object(memories, memory, group=world.group)
        if world.rank == 0:
            if baseline.digest(main_path) != parent_sha:
                raise AssertionError(
                    "Post-training modified its main-phase parent checkpoint"
                )
            if telemetry.poll() is not None:
                raise RuntimeError("GPU utilization telemetry stopped unexpectedly")
            report = {
                "purpose": "engineering qualification",
                "world_size": world.size,
                "global_examples": 8,
                "gpu": torch.cuda.get_device_name(device),
                "torch": str(torch.__version__),
                "cuda": torch.version.cuda,
                "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
                "parameters": sum(p.numel() for p in model.parameters()),
                "exact_prefetch_and_resume": True,
                "isolated_main_phase_fork": True,
                "rank_model_sha256": hashes,
                "memory": memories,
                "exposure": state.exposure,
                "training_records": records,
                "started_at": started,
                "finished_at": time.time(),
                "wandb_url": tracker.run.url if tracker and tracker.run else None,
                "utilization_release_gate": "Assess per-GPU steady telemetry; this receipt does not assert >50%",
            }
            write_json(report, output / "QUALIFIED.json")
            record({"event": "qualified", "updates": state.updates})
    finally:
        if telemetry is not None:
            telemetry.terminate()
            telemetry.wait(timeout=10)
            assert telemetry_file is not None
            telemetry_file.close()
        if tracker is not None:
            tracker.finish()
        world.close()
        if distributed is not None:
            dist.destroy_process_group()


if __name__ == "__main__":
    run(ObservationTrainConfig.from_yaml_and_cli())
