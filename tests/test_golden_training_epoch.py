# SPDX-FileCopyrightText: 2026 Samudra Authors
#
# SPDX-License-Identifier: Apache-2.0

"""Golden test: what one training epoch does to the model, the EMA and the loss.

The library refactor (docs/design/library-rfc.md) splits `Trainer.train_one_epoch`
into a short loop, an objective and callbacks. `reference_epoch` below states, in
order, what today's loop does to the numbers; this test checks the trainer against
it, so the refactor keeps every step in place:

- each micro-batch's loss is divided by the number of micro-batches in its
  accumulation cycle, which is shorter for an epoch's last, partial cycle;
- the optimizer steps after every `gradient_accumulation_steps` micro-batches and
  after the epoch's last one, clipping the gradient norm to 1 first, and the EMA
  updates right after each step;
- the dynamic loss weights update after **every micro-batch**, not after each
  optimizer step: from the training loss when `delayed_loss_estimate` is set, and
  otherwise from a fresh one-step forward pass in training mode.

The rollout inside each micro-batch is the frozen copy in
`tests/reference/rollout_v0.py`, which `tests/test_golden_rollout.py` checks.
"""

import copy
from functools import partial

import pytest
import torch

from samudra.config import DynamicLossConfig, build_loss_fn
from samudra.datasets import ModelBatch
from samudra.train import build_trainer
from samudra.utils.ema import EMATracker
from samudra.utils.loss import DynamicLoss
from samudra.utils.multiton import MultitonScope
from tests.reference.rollout_v0 import ReferenceRollout

ACCUMULATION = 4


def reference_epoch(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    ema: EMATracker,
    loss_fn: DynamicLoss,
    batches: list[ModelBatch],
    *,
    accumulation: int,
    delayed_loss_estimate: bool,
) -> None:
    rollout = ReferenceRollout.of(model)
    model.train()
    optimizer.zero_grad()
    total = len(batches)
    remainder = total % accumulation
    for index, batch in enumerate(batches):
        in_partial_cycle = remainder and index >= total - remainder
        micro_batches = remainder if in_partial_cycle else accumulation

        loss_per_channel = rollout.forward(
            batch, loss_fn=partial(loss_fn, ctx=batch.ctx)
        )
        assert isinstance(loss_per_channel, torch.Tensor)
        (torch.mean(loss_per_channel) / micro_batches).backward()

        if (index + 1) % accumulation == 0 or index + 1 == total:
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), 1.0, error_if_nonfinite=True
            )
            optimizer.step()
            optimizer.zero_grad()
            ema(model=model)

        if delayed_loss_estimate:
            scale = loss_fn.loss_scale_per_channel()
            raw = loss_per_channel.detach().reshape(-1, scale.shape[0]) / scale
            loss_fn.update(raw.reshape(-1))
        else:
            with torch.no_grad():
                first = batch[0]
                prognostic, boundary, label = (
                    first.prognostic,
                    first.forcing,
                    first.label,
                )
                first_step = ModelBatch(batch.ctx)
                first_step.append(prognostic, boundary, label)
                prediction = rollout.forward(first_step)[0]
                raw = loss_fn.loss_fn(
                    *rollout.loss_coordinates(prognostic, prediction, label),
                    ctx=batch.ctx,
                )
            loss_fn.update(raw)


@pytest.mark.parametrize("backend", ["cpu"], indirect=True)
@pytest.mark.parametrize(
    "data_source,config_name",
    [("mock-om4", "train_default_2step.yaml")],
    indirect=True,
)
@pytest.mark.parametrize(
    "delayed_loss_estimate", [True, False], ids=["delayed", "fresh"]
)
def test_training_epoch_matches_reference(
    train_config, delayed_loss_estimate, monkeypatch
):
    train_config.batch_size = 1
    train_config.gradient_accumulation_steps = ACCUMULATION
    train_config.loss = DynamicLossConfig(metric="mse", limit=10.0)
    train_config.delayed_loss_estimate = delayed_loss_estimate
    train_config.data.loading.num_workers = 0

    with MultitonScope():
        trainer = build_trainer(train_config)
        trainer_loss_fn = trainer.objective.loss_fn  # type: ignore[attr-defined]
        trainer.init_data_loaders(train_config.stage_at(1))
        batches = list(trainer.train_loader)
        assert len(batches) % ACCUMULATION, (
            "the epoch should end with a partial accumulation cycle"
        )

        model = copy.deepcopy(trainer.model)
        optimizer = torch.optim.Adam(model.parameters(), lr=train_config.learning_rate)
        ema = EMATracker(
            model,
            decay=train_config.ema_decay,
            faster_decay_at_start=train_config.faster_decay_at_start,
        )
        loss_fn = build_loss_fn(
            train_config.loss,
            device=torch.device("cpu"),
            num_channels=len(trainer.data.layout.prognostic_var_names),
            pad_mode=train_config.model.pad,
        )
        assert isinstance(loss_fn, DynamicLoss)

        # Clipping to norm 1 hides a gradient's scale, so record each gradient
        # norm before clipping as well.
        norms: list[torch.Tensor] = []
        clip = torch.nn.utils.clip_grad_norm_

        def recording_clip(*args, **kwargs):
            norms.append(norm := clip(*args, **kwargs))
            return norm

        monkeypatch.setattr(torch.nn.utils, "clip_grad_norm_", recording_clip)

        torch.manual_seed(0)
        reference_epoch(
            model,
            optimizer,
            ema,
            loss_fn,
            batches,
            accumulation=ACCUMULATION,
            delayed_loss_estimate=delayed_loss_estimate,
        )

        reference_norms, norms = norms, []
        # The epoch only iterates the loader, so a list of its batches will do.
        trainer.train_loader = batches  # type: ignore[assignment]
        torch.manual_seed(0)
        trainer.train_one_epoch(1)

        torch.testing.assert_close(norms, reference_norms)
        assert trainer.train_progress.optimizer_steps == -(
            -len(batches) // ACCUMULATION
        )
        # Extra states hold names (the target's kind), which assert_close can't
        # compare; they must be equal.
        live, ref = trainer.model.state_dict(), model.state_dict()
        assert live.keys() == ref.keys()
        extra = [k for k in live if k.endswith("_extra_state")]
        for k in extra:
            assert live[k].keys() == ref[k].keys()
            for field, value in live[k].items():
                if isinstance(value, torch.Tensor):
                    torch.testing.assert_close(value, ref[k][field])
                else:
                    assert value == ref[k][field], (k, field)
        torch.testing.assert_close(
            {k: v for k, v in live.items() if k not in extra},
            {k: v for k, v in ref.items() if k not in extra},
        )
        torch.testing.assert_close(trainer._ema._ema_params, ema._ema_params)
        assert int(trainer._ema.num_updates) == int(ema.num_updates)
        assert isinstance(trainer_loss_fn, DynamicLoss)
        torch.testing.assert_close(
            trainer_loss_fn.loss_scale_per_channel(), loss_fn.loss_scale_per_channel()
        )
        torch.testing.assert_close(
            trainer.optimizer.state_dict()["state"], optimizer.state_dict()["state"]
        )
