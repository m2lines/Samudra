# SPDX-FileCopyrightText: 2026 Samudra Authors
#
# SPDX-License-Identifier: Apache-2.0

"""Contract tests for axial_attention.py, at toy size.

OMP_NUM_THREADS=2 uv run pytest experiments/axial-attention -m "not cuda and not manual"
"""

import os
from pathlib import Path
from typing import Any, cast

import pytest
import torch
import yaml
from axial_attention import AxialAttention, AxialSamudraConfig

from samudra.config import SamudraConfig, TrainConfig
from samudra.models import NetworkSpec
from samudra.train import build_trainer
from samudra.utils.multiton import MultitonScope

ROOT = Path(__file__).parents[2]
CTX = cast(Any, None)  # Samudra reads the context only for 3-D coordinates.
TINY_UNET = {
    "ch_width": [4, 8, 8],
    "dilation": [1, 1, 1],
    "n_layers": [1, 1, 1],
    "core_block": {"block_type": "conv_next_block", "norm": "batch"},
}


def test_the_block_commutes_with_longitude_rolls():
    torch.manual_seed(0)
    block = AxialAttention(channels=8, num_heads=2).eval()
    x = torch.randn(2, 8, 6, 12)
    with torch.no_grad():
        y = block(x)
        assert not torch.allclose(y, x)  # It does something: not the identity.
        for shift in (1, 5):
            rolled = block(x.roll(shift, dims=-1))
            torch.testing.assert_close(rolled, y.roll(shift, dims=-1))


def test_an_arm_computes_what_the_control_does_at_initialization():
    def network(config):
        torch.manual_seed(0)
        spec = NetworkSpec(
            history_channels=6,
            forcing_channels=4,
            out_channels=3,
            input_steps=2,
            output_steps=1,
            grid_shapes=((16, 32),),
            grid_type="gaussian",
        )
        net = config.build_network(spec)
        return net.eval()

    common = {"checkpointing": None, "unet": TINY_UNET}
    control = network(SamudraConfig.model_validate(common))
    arm = network(
        AxialSamudraConfig.model_validate(
            {**common, "attention_levels": 1, "attention_heads": 2}
        )
    )
    # The middle block, the coarsest downward level and the coarsest upward one.
    assert sum(isinstance(m, AxialAttention) for m in arm.modules()) == 3

    generator = torch.Generator().manual_seed(1)
    prognostic = torch.randn(2, 6, 16, 32, generator=generator)
    boundary = torch.randn(2, 4, 16, 32, generator=generator)
    with torch.no_grad():
        assert torch.equal(
            arm(prognostic, boundary, CTX), control(prognostic, boundary, CTX)
        )


@pytest.fixture
def mock_om4() -> Path:
    """The mock OM4 store the root test suite caches."""
    # Library gap: tests/conftest.py builds the mock OM4 data, and it isn't
    # public API, so a plugin's tests find its cache by convention or skip.
    if shared := os.environ.get("SAMUDRA_TEST_DATA_CACHE"):
        path = Path(shared).expanduser() / "v1" / "mock-om4"
    else:
        path = ROOT / ".data_cache" / "mock-om4"
    if not path.exists():
        pytest.skip("no mock OM4 data: run `uv run pytest tests/test_trainer.py`")
    return path


def test_the_registered_type_trains_from_a_config(mock_om4, tmp_path):
    with open(ROOT / "tests" / "configs" / "train_default.yaml") as f:
        values = yaml.safe_load(f)
    values["plugins"] = ["axial_attention"]
    values["model"] = {
        "type": "samudra_axial",
        "attention_levels": 1,
        "attention_heads": 2,
        "unet": TINY_UNET,
    }
    path = tmp_path / "train.yaml"
    path.write_text(yaml.safe_dump(values))
    cfg = TrainConfig.from_yaml_and_cli(
        [
            str(path),
            f"--experiment.data_root={mock_om4}",
            f"--experiment.base_output_dir={tmp_path}",
            "--backend=cpu",
            "--epochs=1",
            "--data.loading.num_workers=0",
        ]
    )
    assert isinstance(cfg.model, AxialSamudraConfig)

    with MultitonScope():
        trainer = build_trainer(cfg)
        trainer.fit(cfg.epochs)

    blocks = [m for m in trainer.model.modules() if isinstance(m, AxialAttention)]
    # Started as the identity, the attention still learns: its output
    # projections have left zero.
    assert blocks and all(
        b.attn_lat.out_proj.weight.any() and b.attn_lon.out_proj.weight.any()
        for b in blocks
    )
