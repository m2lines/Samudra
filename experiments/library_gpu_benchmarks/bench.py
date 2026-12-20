# SPDX-FileCopyrightText: 2026 Samudra Authors
#
# SPDX-License-Identifier: Apache-2.0

r"""Training throughput through Samudra's own trainer, on whichever code is installed.

Run under torchrun with a training config and its CLI overrides, as ``samudra train``
takes them:

    BENCH_MODEL=samudra2 BENCH_OUT=results.jsonl \\
      torchrun --standalone --nproc_per_node=4 bench.py train.yaml --experiment.data_root=...

``BENCH_MODEL`` is ``samudra2`` (the config's model, through the config's trainer: works on
``main`` and on the library stack, so the two compare like for like), or one of the library
demos, ``convlstm`` or ``column``, trained with ``sam.Trainer`` on the same data, device and
DDP setup. Each run warms up for ``BENCH_WARMUP`` optimizer steps (an epoch of its own, so
loader start-up and cuDNN autotuning are outside the timing), then times ``BENCH_STEPS``
optimizer steps, and rank 0 appends one JSON line to ``BENCH_OUT``.
"""

import json
import os
import subprocess
import time
from pathlib import Path
from typing import Any

import torch

import samudra.train as train_module
from samudra.config import TrainConfig


def code_commit() -> str:
    if commit := os.environ.get("CODE_COMMIT"):
        return commit
    try:
        return subprocess.run(
            ["git", "-C", str(Path(train_module.__file__).parent), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def config_trainer(cfg: TrainConfig) -> Any:
    """The trainer ``samudra train`` builds, on either codebase."""
    if hasattr(train_module, "build_trainer"):
        return train_module.build_trainer(cfg)
    return train_module.Trainer(cfg)


def demo_trainer(name: str, cfg: TrainConfig) -> Any:
    """A library demo trained with ``sam.Trainer`` on the config's data and backend."""
    from demos import ConservativeColumn, ConvLSTM, RecurrentEmulator

    import samudra as sam
    from samudra.backend import init_train_backend
    from samudra.data import OceanData

    device, distributed = init_train_backend(cfg.backend)
    bundle = cfg.data.build(
        data_root=cfg.experiment.resolved_data_root, include_inference=False
    )
    assert isinstance(cfg.data_stride, list)
    data = OceanData(
        bundle,
        cfg.data.loading,
        input_steps=cfg.data.input_steps,
        output_steps=cfg.data.output_steps,
        strides=cfg.data_stride,
        normalize_before_mask=cfg.data.normalize_before_mask,
        masked_fill_value=cfg.data.masked_fill_value,
    )
    if name == "convlstm":
        network = ConvLSTM(data.in_channels, data.out_channels, hidden=128)
    elif name == "column":
        names = data.layout.prognostic_var_names
        levels = sum(n.startswith("thetao_") for n in names)
        network = ConservativeColumn(data, torch.ones(levels), hidden=64)
    else:
        raise ValueError(f"unknown BENCH_MODEL {name!r}")
    return sam.Trainer(
        RecurrentEmulator.for_data(network, data),
        sam.objective.Rollout(sam.losses.mse, detach_every=2),
        data,
        curriculum=cfg.curriculum(),
        optimizer=lambda params: torch.optim.AdamW(params, lr=cfg.learning_rate),
        eval_with_ema=False,
        device=device,
        distributed=distributed,
        seed=cfg.experiment.rand_seed,
    )


def main() -> None:
    model = os.environ.get("BENCH_MODEL", "samudra2")
    warmup = int(os.environ.get("BENCH_WARMUP", "10"))
    steps = int(os.environ.get("BENCH_STEPS", "40"))
    out = Path(os.environ["BENCH_OUT"])

    cfg = TrainConfig.from_yaml_and_cli()
    cfg.prepare_output_dirs()
    trainer = config_trainer(cfg) if model == "samudra2" else demo_trainer(model, cfg)
    stage = cfg.stage_at(1)
    trainer.init_data_loaders(stage)

    world = (
        torch.distributed.get_world_size() if torch.distributed.is_initialized() else 1
    )
    parameters = sum(p.numel() for p in trainer.model.parameters())
    cuda = torch.cuda.is_available()
    trainer.train_one_epoch(1, max_optimizer_steps=warmup)
    if cuda:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    trainer.train_one_epoch(2, max_optimizer_steps=steps)
    if cuda:
        torch.cuda.synchronize()
    seconds = time.perf_counter() - start

    samples = steps * stage.batch_size * stage.gradient_accumulation_steps * world
    record = {
        "label": os.environ.get("BENCH_LABEL", model),
        "model": model,
        "loader": cfg.data.loading.type,
        "code_commit": code_commit(),
        "library": hasattr(train_module, "build_trainer"),
        "gpus": world,
        "gpu_name": torch.cuda.get_device_name() if cuda else "cpu",
        "parameters": parameters,
        "batch_size_per_gpu": stage.batch_size,
        "rollout_length": stage.length,
        "optimizer_steps": steps,
        "seconds": seconds,
        "seconds_per_step": seconds / steps,
        "samples_per_second": samples / seconds,
        "peak_memory_gb_rank0": (
            torch.cuda.max_memory_allocated() / 2**30 if cuda else None
        ),
    }
    if not torch.distributed.is_initialized() or torch.distributed.get_rank() == 0:
        with out.open("a") as f:
            f.write(json.dumps(record) + "\n")
        print(json.dumps(record), flush=True)
    if torch.distributed.is_initialized():
        torch.distributed.barrier()
        torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()
