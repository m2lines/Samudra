# SPDX-FileCopyrightText: 2026 Samudra Authors
#
# SPDX-License-Identifier: Apache-2.0

from contextlib import nullcontext
from datetime import timedelta
from typing import cast
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.distributed.algorithms.ddp_comm_hooks.default_hooks import allreduce_hook
from torch.nn.parallel import DistributedDataParallel

from samudra.config import CpuDataLoadingConfig
from samudra.constants import build_om4_layout
from samudra.curriculum import Curriculum
from samudra.data import OceanData
from samudra.datasets import ModelBatch, TrainBatchLoader
from samudra.emulator import Emulator
from samudra.losses import mse
from samudra.objective import Rollout
from samudra.train import Trainer
from samudra.utils.ctx import BatchGrid
from samudra.utils.data import DataBundle, LoadStats
from samudra.utils.ema import EMATracker
from samudra.utils.multiton import MultitonScope


class _Scale(torch.nn.Module):
    offset: torch.Tensor

    def __init__(self, conditional):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor(0.5))
        self.fine = torch.nn.Parameter(torch.tensor(0.25)) if conditional else None
        self.register_buffer("offset", torch.tensor(0.0))

    def forward(self, prognostic, forcing, ctx):
        # Local updates make a missing rank-zero buffer broadcast observable.
        self.offset.add_(forcing.mean())
        weight = self.weight
        if self.fine is not None and prognostic.shape[-1] == 2:
            weight = self.fine
        return prognostic * weight + self.offset


def _batch(rank, width):
    grid = torch.arange(1), torch.arange(width)
    ctx = BatchGrid(torch.ones(1, 1, width, dtype=torch.bool), grid, grid)
    batch = ModelBatch(ctx)
    x = torch.full((1, 1, 1, width), 0.5 + rank)
    batch.append(x, torch.full_like(x, 0.1 * rank), torch.zeros_like(x))
    batch.load_stats = LoadStats(0)
    return batch


def _train(rank, accumulation, conditional, *, cap=7, detect_unused=True, loss_fn=mse):
    data = OceanData(
        DataBundle([], [], None, build_om4_layout("thetao_1", "hfds")),
        CpuDataLoadingConfig(),
        input_steps=1,
        output_steps=1,
    )
    trainer = Trainer(
        Emulator(_Scale(conditional), out_channels=1, input_steps=1),
        Rollout(loss_fn),
        data,
        curriculum=Curriculum.constant(1, 1, accumulation),
        optimizer=lambda params: torch.optim.SGD(params, lr=0.1),
        grad_clip=10,
        max_train_batches=cap,
    )
    trainer.stage = trainer.curriculum.stage_at(1)
    trainer.num_batches_seen = 1  # Skip the extra torchinfo forward.
    batches = [_batch(rank, 1 + i % 2) for i in range(8)]
    trainer.train_loader = cast(TrainBatchLoader, batches)

    # The production launcher sets GPU device IDs. Wrap the same objective on CPU.
    ddp = DistributedDataParallel(
        trainer._trained, find_unused_parameters=conditional and detect_unused
    )
    trainer._objective_loss = ddp
    forward_sync: list[bool] = []
    reductions: list[int] = []

    def record_forward(module, args):
        forward_sync.append(module.require_backward_grad_sync)

    def reduce(state, bucket):
        reductions.append(len(forward_sync))
        return allreduce_hook(state, bucket)

    ddp.register_forward_pre_hook(record_forward)
    ddp.register_comm_hook(None, reduce)
    trainer.train_one_epoch(1)
    weights = trainer.model.network.state_dict()
    ema = trainer._ema.get_state(True)["ema_params"]
    return (
        (weights, ema),
        trainer.train_progress.optimizer_steps,
        forward_sync,
        reductions,
    )


def _worker(rank, rendezvous):
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo",
        init_method=rendezvous,
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=60),
    )
    try:
        # With alternating resolutions, each window uses a parameter absent on its last batch.
        for accumulation, conditional in [(4, False), (4, True), (1, False)]:
            with (
                MultitonScope(),
                patch.object(DistributedDataParallel, "no_sync", nullcontext),
            ):
                expected, _, _, every_batch = _train(rank, accumulation, conditional)
            with MultitonScope():
                actual, steps, sync, reductions = _train(
                    rank, accumulation, conditional
                )

            assert every_batch == list(range(1, 8))
            boundaries = [4, 7] if accumulation == 4 else every_batch
            assert sync == [i in boundaries for i in range(1, 8)]
            assert reductions == boundaries
            assert steps == len(boundaries)
            torch.testing.assert_close(actual, expected)

        # Without unused-parameter detection the last backward cannot finish
        # the reduction. Even the final window must fail before stepping.
        with (
            MultitonScope(),
            patch.object(torch.optim.SGD, "step") as step,
            pytest.raises(RuntimeError, match="finished reduction"),
        ):
            _train(rank, 4, conditional=True, cap=4, detect_unused=False)
        step.assert_not_called()

        # A disconnected loss starts no reduction at all. Backward still
        # succeeds, leaving rank-local gradients from the first microbatch.
        def disconnected(pred, target, ctx):
            if pred.shape[-1] == 2:
                return torch.zeros(1, requires_grad=True)
            return mse(pred, target, ctx)

        for conditional in (False, True):
            with (
                MultitonScope(),
                patch.object(torch.optim.SGD, "step") as step,
                patch.object(EMATracker, "__call__") as update_ema,
                pytest.raises(RuntimeError, match="did not reach"),
            ):
                _train(rank, 2, conditional, cap=2, loss_fn=disconnected)
            step.assert_not_called()
            update_ema.assert_not_called()

        # A zero gradient still triggers DDP and reduces the earlier gradients.
        def connected(pred, target, ctx):
            return mse(pred, target, ctx) * (pred.shape[-1] == 1)

        with MultitonScope():
            _, steps, _, reductions = _train(rank, 2, False, cap=2, loss_fn=connected)
        assert steps == 1
        assert reductions == [2]
        # The failed reductions above can leave collectives running on Gloo's
        # threads; tearing down under them aborts the worker ("terminate called
        # without an active exception"). Gloo's barrier waits for all earlier work.
        dist.barrier()
    finally:
        dist.destroy_process_group()


class _ScriptedGate(Rollout):
    """Answers each update as scripted for this rank."""

    def __init__(self, answers):
        super().__init__(mse)
        self.answers = list(answers)

    def before_update(self, emulator, optimizer):
        return self.answers.pop(0)


def _gated_trainer(rank, answers):
    data = OceanData(
        DataBundle([], [], None, build_om4_layout("thetao_1", "hfds")),
        CpuDataLoadingConfig(),
        input_steps=1,
        output_steps=1,
    )
    trainer = Trainer(
        Emulator(_Scale(False), out_channels=1, input_steps=1),
        _ScriptedGate(answers),
        data,
        curriculum=Curriculum.constant(1, 1),
        optimizer=lambda params: torch.optim.SGD(params, lr=0.1),
    )
    trainer.stage = trainer.curriculum.stage_at(1)
    trainer.num_batches_seen = 1  # Skip the extra torchinfo forward.
    trainer.train_loader = cast(TrainBatchLoader, [_batch(rank, 1) for _ in answers])
    trainer._objective_loss = DistributedDataParallel(trainer._trained)
    return trainer


def _gating_worker(rank, rendezvous):
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo",
        init_method=rendezvous,
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=60),
    )
    try:
        # The ranks agree to apply, then to skip, then disagree: the agreed
        # decisions go through, and the third stops every rank.
        with MultitonScope():
            trainer = _gated_trainer(rank, [True, False, rank == 0])
            with pytest.raises(RuntimeError, match="decided differently"):
                trainer.train_one_epoch(1)
        progress = trainer.train_progress
        assert (progress.optimizer_steps, progress.updates_skipped) == (1, 1)

        # An answer that isn't a bool, on one rank, raises on both.
        with MultitonScope():
            trainer = _gated_trainer(rank, [True if rank == 0 else None])
            with pytest.raises(TypeError, match="must return a bool"):
                trainer.train_one_epoch(1)
    finally:
        dist.destroy_process_group()


def test_ranks_apply_agreed_gate_decisions_and_fail_together_otherwise(tmp_path):
    # Each worker fails unless its own rank behaves as expected.
    mp.spawn(
        _gating_worker,
        args=((tmp_path / "rendezvous").as_uri(),),
        nprocs=2,
        join=True,
    )


def test_ddp_reduces_gradients_only_at_optimizer_steps(tmp_path):
    mp.spawn(_worker, args=((tmp_path / "rendezvous").as_uri(),), nprocs=2, join=True)
