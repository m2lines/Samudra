# SPDX-FileCopyrightText: 2026 Samudra Authors
#
# SPDX-License-Identifier: Apache-2.0

import builtins
import contextlib
import datetime
import logging
import os
import random
from collections.abc import Iterator

logger = logging.getLogger(__name__)

import numpy as np
import torch
import torch.backends.cudnn as cudnn
import torch.distributed as dist

from samudra.config import DistributedConfig


def set_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    random.seed(seed)
    cudnn.benchmark = (
        True  # False # Set to True for better performance but lose reproducibility
    )
    # cudnn.deterministic = True
    # torch.use_deterministic_algorithms(True)


@contextlib.contextmanager
def seeded_rng(seed: int, device: torch.device) -> Iterator[None]:
    """Run the block with torch's random state seeded with ``seed``, on the
    CPU and on ``device``, then restore the state from before it.

    The library runs its own rollouts (validation, ``samudra eval``) in one,
    so a stochastic network, which draws from torch's random state as dropout
    does, draws the same noise each time: scores compare across epochs, and
    validating doesn't change the noise training draws afterwards.
    """
    devices = [] if device.type == "cpu" else [device]
    with torch.random.fork_rng(devices=devices, device_type=device.type):
        torch.manual_seed(seed)
        yield


builtin_print = builtins.print


def print(*args, **kwargs):
    force = kwargs.pop("force", False)
    force = force or (get_world_size() > 8)
    if force:
        now = datetime.datetime.now().time()
        builtin_print(f"[{now}] ", end="")  # print with time stamp
        builtin_print(*args, **kwargs)


def suppress_prints(is_master):
    """This function disables printing when not in master process."""
    if not is_master:
        builtins.print = print


def suppress_logging(is_master):
    """Suppress logging for non-master processes."""
    if not is_master:
        # Get root logger
        root = logging.getLogger()
        root.setLevel(logging.WARNING)

        # Also suppress any existing handlers on the root logger
        for handler in root.handlers:
            handler.setLevel(logging.WARNING)


def is_dist_avail_and_initialized():
    if not dist.is_available():
        return False
    if not dist.is_initialized():
        return False
    return True


def get_world_size():
    if not is_dist_avail_and_initialized():
        return 1
    return dist.get_world_size()


def get_rank():
    if not is_dist_avail_and_initialized():
        return 0
    return dist.get_rank()


def is_main_process():
    return get_rank() == 0


def init_distributed_mode() -> DistributedConfig:
    cfg = DistributedConfig()

    if "RANK" in os.environ:
        cfg.rank = int(os.environ["RANK"])
        cfg.gpu = int(os.environ["LOCAL_RANK"])
        cfg.world_size = int(os.environ["WORLD_SIZE"])
        cfg.dist_url = "env://"
    elif "SLURM_PROCID" in os.environ:
        cfg.rank = int(os.environ["SLURM_PROCID"])
        tasks_per_node = int(os.environ.get("SLURM_NTASKS_PER_NODE", 1))
        if tasks_per_node < torch.cuda.device_count():
            raise RuntimeError(
                f"SLURM_NTASKS_PER_NODE is {tasks_per_node}, but this node has {torch.cuda.device_count()} GPUs; the remainder will be idle. "
                "You probably want to allocate the same number of GPUs and tasks per node, or else use `torchrun` on a single node; please see CONTRIBUTING.md.",
            )
        elif tasks_per_node > torch.cuda.device_count():
            raise RuntimeError(
                f"SLURM_NTASKS_PER_NODE is {tasks_per_node}, but this node has {torch.cuda.device_count()} GPUs, so there aren't enough "
                "GPUs for all the tasks. You probably want to allocate the same number of GPUs and tasks per node; please see CONTRIBUTING.md."
            )
        n_nodes = int(os.environ["SLURM_NNODES"])
        cfg.world_size = tasks_per_node * n_nodes
        cfg.gpu = cfg.rank % torch.cuda.device_count()

        if "MASTER_ADDR" in os.environ and "MASTER_PORT" in os.environ:
            cfg.dist_url = "env://"
        else:
            cfg.dist_url = "tcp://localhost:40000"
    else:
        raise RuntimeError(
            "Distributed mode requires SLURM or RANK environment variables;"
            " did you mean to use `torchrun`?"
        )

    cfg.dist_backend = "nccl"
    torch.distributed.init_process_group(
        backend=cfg.dist_backend,
        init_method=cfg.dist_url,
        world_size=cfg.world_size,
        rank=cfg.rank,
        device_id=cfg.gpu,
    )
    torch.cuda.set_device(cfg.gpu)
    logger.info(
        f"| distributed init (rank {cfg.rank}), gpu {cfg.gpu}, "
        f"world_size {cfg.world_size}, dist_url {cfg.dist_url}"
    )
    torch.distributed.barrier()
    suppress_prints(cfg.rank == 0)
    suppress_logging(cfg.rank == 0)

    return cfg


def all_reduce_mean(x):
    world_size = get_world_size()
    if world_size > 1:
        dist.all_reduce(x)
        x /= world_size

    return x


def all_reduce_sum(x: torch.Tensor) -> torch.Tensor:
    """``x`` summed over ranks, in place; ``x`` itself on one process."""
    if get_world_size() > 1:
        dist.all_reduce(x)
    return x


def require_same_on_every_rank(values: dict[str, int], device: torch.device) -> None:
    """Raise on every rank unless every rank has the same ``values``.

    For settings that decide which collectives run, which ranks must agree
    on: one that disagreed would hang in a collective the others skip. It
    gathers once, so call it when building, not per batch. On one process it
    does nothing.
    """
    world_size = get_world_size()
    if world_size <= 1:
        return
    local = torch.tensor(list(values.values()), dtype=torch.int64, device=device)
    gathered = [torch.empty_like(local) for _ in range(world_size)]
    dist.all_gather(gathered, local)
    by_rank = torch.stack(gathered).cpu()
    for index, name in enumerate(values):
        column = by_rank[:, index].tolist()
        if len(set(column)) > 1:
            raise ValueError(f"The ranks disagree on {name}: {column}, by rank")
