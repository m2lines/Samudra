# SPDX-FileCopyrightText: 2026 Samudra Authors
#
# SPDX-License-Identifier: Apache-2.0

"""The experiment's configs validate, and its two arms differ only in output steps.

Run from the repository root:

    uv run pytest experiments/delta-norm-2to2/test_configs.py
"""

from pathlib import Path

import pytest

from samudra.config import EvalConfig, TrainConfig

CONFIGS = Path(__file__).parent / "configs"
JOBS = ("train", "finetune")
ARMS = ("2to1", "2to2")


def train_config(job: str, arm: str) -> TrainConfig:
    return TrainConfig.from_yaml(CONFIGS / f"{job}_{arm}.yaml")


@pytest.mark.parametrize("arm", ARMS)
@pytest.mark.parametrize("job", JOBS)
def test_train_configs_validate(job, arm):
    train_config(job, arm)


@pytest.mark.parametrize("arm", ARMS)
def test_eval_configs_validate(arm):
    EvalConfig.from_yaml(CONFIGS / f"eval_{arm}.yaml")


@pytest.mark.parametrize("job", JOBS)
def test_arms_differ_only_in_output_steps(job):
    """At every epoch both arms train the same horizon in days, with the same
    micro-batch (so BatchNorm sees the same batch) and the same effective
    batch; nothing else differs but the run's name and the checkpoint it
    starts from.
    """
    two_to_one, two_to_two = (train_config(job, arm) for arm in ARMS)
    for epoch in range(1, two_to_one.epochs + 1):
        a, b = two_to_one.stage_at(epoch), two_to_two.stage_at(epoch)
        assert (
            a.length * two_to_one.data.output_steps
            == b.length * two_to_two.data.output_steps
        ), epoch
        assert (a.batch_size, a.gradient_accumulation_steps) == (
            b.batch_size,
            b.gradient_accumulation_steps,
        ), epoch
        # 32 on the 8 GPUs the configs are written for.
        assert a.batch_size * a.gradient_accumulation_steps == 4, epoch

    def rest(cfg: TrainConfig) -> dict:
        dumped = cfg.model_dump(mode="json")
        for key in ("steps", "resume_ckpt_path"):
            dumped.pop(key)
        dumped["data"].pop("output_steps")
        dumped["experiment"].pop("name")
        return dumped

    assert rest(two_to_one) == rest(two_to_two)


@pytest.mark.parametrize("arm", ARMS)
def test_the_finetune_starts_from_its_base_runs_ema_weights(arm):
    base, finetune = (train_config(job, arm) for job in JOBS)
    assert finetune.finetune and not base.finetune
    assert finetune.resume_ckpt_path is not None
    assert Path(finetune.resume_ckpt_path) == base.experiment.nets_dir / "ema_ckpt.pt"
