# SPDX-FileCopyrightText: 2026 Samudra Authors
#
# SPDX-License-Identifier: Apache-2.0

"""Golden test: training resumes from a checkpoint saved before the library refactor.

`tests/golden/checkpoint_v0.pt` was saved by `Trainer.save_checkpoint` at commit
f8000e5de, before the refactor (docs/design/library-rfc.md) changed how the model's
state is laid out. It holds a small model with a residual head and a dynamic loss,
so it has every part a key adapter has to map: the model's weights and extra
state, the residual head's extra state, the EMA weights, the optimizer state, the
dynamic loss weights, and the training progress.

The test resumes from it, checks every part arrived, and trains one optimizer
step. Don't regenerate the file with refactored code: it would stop testing that
old checkpoints load. `test_write_v0_checkpoint` documents how it was made.
"""

import pathlib

import pytest
import torch

from samudra.train import Trainer
from samudra.utils.loss import DynamicLoss
from samudra.utils.multiton import MultitonScope

CHECKPOINT = pathlib.Path(__file__).parent / "golden" / "checkpoint_v0.pt"
CONFIG_ARGS = [
    "--model.residual",
    "true",
    "--loss.type",
    "dynamic",
    "--validation_score",
    "one_step_rmse",
    # 1x1 kernels keep the file small; it holds every part a checkpoint has.
    "--model.unet.core_block.kernel_size",
    "1",
    "--model.last_kernel_size",
    "1",
]

pytestmark = [
    pytest.mark.parametrize("backend", ["cpu"], indirect=True),
    pytest.mark.parametrize(
        "data_source,config_name",
        [("mock-om4", "train_default.yaml")],
        indirect=True,
    ),
    pytest.mark.parametrize("extra_config_args", [CONFIG_ARGS], indirect=True),
]


@pytest.mark.manual
def test_write_v0_checkpoint(train_config):
    """Write the checkpoint. Run only on the pre-refactor code (f8000e5de)."""
    train_config.data.loading.num_workers = 0
    with MultitonScope():
        trainer = Trainer(train_config)
        trainer.init_data_loaders(train_config.stage_at(1))
        torch.manual_seed(0)
        trainer.train_one_epoch(1)
        assert isinstance(trainer.loss_fn, DynamicLoss)
        trainer.loss_fn.update(torch.rand(len(trainer.prognostic_var_names)))
        trainer.best_validation_score = 0.5
        CHECKPOINT.parent.mkdir(exist_ok=True)
        trainer.save_checkpoint(1, CHECKPOINT)


def test_resume_from_v0_checkpoint(train_config):
    saved = torch.load(CHECKPOINT, map_location="cpu", weights_only=False)
    train_config.resume_ckpt_path = str(CHECKPOINT)
    train_config.data.loading.num_workers = 0

    with MultitonScope():
        trainer = Trainer(train_config)

        torch.testing.assert_close(
            {k: v for k, v in trainer.model.state_dict().items() if "extra" not in k},
            {k: v for k, v in saved["model"].items() if "extra" not in k},
        )
        assert trainer.model.residual is not None
        torch.testing.assert_close(trainer._ema._ema_params, saved["ema"]["ema_params"])
        torch.testing.assert_close(
            trainer.optimizer.state_dict()["state"], saved["optimizer"]["state"]
        )
        assert isinstance(trainer.loss_fn, DynamicLoss)
        torch.testing.assert_close(
            trainer.loss_fn.loss_scale_per_channel(),
            saved["loss_fn_state"]["per_channel_scale"],
        )
        assert trainer.start_epoch == saved["epoch"] + 1
        assert trainer.num_batches_seen == saved["num_batches_seen"]
        assert trainer.best_validation_score == saved["best_validation_score"]

        steps = trainer.train_progress.optimizer_steps
        trainer.init_data_loaders(train_config.stage_at(trainer.start_epoch))
        trainer.train_one_epoch(trainer.start_epoch, max_optimizer_steps=steps + 1)
        assert trainer.train_progress.optimizer_steps == steps + 1
        assert not torch.equal(
            trainer.model.state_dict()["decoder.weight"],
            saved["model"]["decoder.weight"],
        )
