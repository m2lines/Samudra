# SPDX-FileCopyrightText: 2026 Samudra Authors
#
# SPDX-License-Identifier: Apache-2.0

"""Checks of memory.py, on a tiny U-Net.

    uv run pytest experiments/lstm-vs-samudra2/test_memory.py

The end-to-end check trains a memory arm with `samudra train`'s code and runs
it through `samudra eval`'s, on the mock OM4 data the root test suite caches;
it is skipped until a root test (e.g. tests/test_trainer.py) has built that.
"""

from typing import cast

import memory
import pytest
import torch
import xarray as xr
import yaml
from fixtures import CTX, DATA, ROOT, TINY_UNET, carried, inputs, mock_om4, tiny_control

from samudra.config import EvalConfig, TrainConfig
from samudra.eval import Eval
from samudra.train import run_training
from samudra.utils.multiton import MultitonScope


def _config(**fields) -> memory.UNetMemoryConfig:
    return memory.UNetMemoryConfig.model_validate(
        {"checkpointing": None, "unet": TINY_UNET, **fields}
    )


def test_the_cells_start_as_the_identity_whatever_their_state():
    control = tiny_control().eval()
    network = cast(memory.UNetWithMemory, _config().build(DATA).network).eval()
    network.samudra.load_state_dict(control.network.state_dict())
    history, forcing = inputs(0)
    with torch.no_grad():
        expected = control.network(history, forcing, CTX)
        fresh, states = network(history, forcing, CTX, None)
        noisy = tuple(2 * torch.rand_like(h) - 1 for h in states)
        with_state, _ = network(history, forcing, CTX, noisy)
    torch.testing.assert_close(fresh, expected, rtol=0, atol=0)
    torch.testing.assert_close(with_state, expected, rtol=0, atol=0)


@pytest.mark.parametrize("carry", [True, False])
def test_the_state_carries_only_with_carry(carry):
    seen = carried(_config(carry=carry).build(DATA).eval())
    assert all((memory is None) == (not carry) for memory in seen)


def test_the_controls_weights_start_a_memory_arm_and_others_do_not(tmp_path):
    trained = tiny_control()
    path = tmp_path / "control.pt"
    torch.save({"format_version": 1, "model": trained.state_dict()}, path)
    mem = _config(init_from=str(path)).build(DATA)
    loaded = cast(memory.UNetWithMemory, mem.network).samudra.state_dict()
    for name, value in trained.network.state_dict().items():
        torch.testing.assert_close(loaded[name], value)

    stray = {**trained.state_dict(), "extra.weight": torch.zeros(1)}
    torch.save({"format_version": 1, "model": stray}, path)
    with pytest.raises(RuntimeError, match="state_dict"):
        _config(init_from=str(path)).build(DATA)


def test_a_memory_arm_trains_and_evaluates_with_the_stock_commands(tmp_path):
    data_root = mock_om4()
    with open(ROOT / "tests" / "configs" / "train_default.yaml") as f:
        values = yaml.safe_load(f)
    values["plugins"] = ["memory"]
    values["model"] = {
        "type": "unet_memory",
        "levels": 1,
        "hidden": 4,
        "unet": {"ch_width": [4, 4], "dilation": [1, 1], "n_layers": [1, 1]},
    }
    values["experiment"] |= {
        "data_root": str(data_root),
        "base_output_dir": str(tmp_path),
    }
    values["backend"] = "cpu"
    values["data"]["loading"]["num_workers"] = 0
    values["data"]["inference_loading"] = {"num_workers": 0}
    path = tmp_path / "train.yaml"
    path.write_text(yaml.safe_dump(values))
    with MultitonScope():
        cfg = TrainConfig.from_yaml_and_cli([str(path)])
        cfg.prepare_output_dirs()
        run_training(cfg)
    run = cfg.experiment.output_dir

    evaluation = {
        key: values[key] for key in ("plugins", "model", "data", "backend")
    } | {
        "experiment": {**values["experiment"], "name": "eval"},
        "ckpt_path": str(run / "saved_nets" / "ema_ckpt.pt"),
        "save_zarr": True,
        "num_model_steps_forward": 2,  # Memory crosses the chunks' seams.
    }
    path = tmp_path / "eval.yaml"
    path.write_text(yaml.safe_dump(evaluation))
    with MultitonScope():
        eval_cfg = EvalConfig.from_yaml_and_cli([str(path)])
        eval_cfg.prepare_output_dirs()
        Eval(eval_cfg).run()

    rollout = xr.open_zarr(eval_cfg.experiment.output_dir / "predictions.zarr")
    assert rollout.sizes["time"] > 2  # More than one chunk.
    assert bool(rollout["thetao"].notnull().any())
