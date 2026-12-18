# SPDX-FileCopyrightText: 2026 Samudra Authors
#
# SPDX-License-Identifier: Apache-2.0

"""Golden test: the state-dict layout that trained checkpoints are saved in.

A checkpoint stores the model's state dict, so renaming or reshaping a parameter
stops old checkpoints from loading. The library refactor (docs/design/library-rfc.md)
splits the model into a network and an emulator, which changes these keys on
purpose; a key adapter must then map every key recorded here onto the new layout.
This test records the layout each bundled model preset builds today, so that
change is visible in review and the adapter can be tested against all of it.

The presets are built on the meta device, so no parameter memory is allocated. A
residual head checks its scale's values when it's built, which meta tensors can't
do, so the residual variant is the small test model on the CPU.

To regenerate the record after an intended change:

    uv run python -m tests.test_golden_checkpoint_keys
"""

import dataclasses
import json
import pathlib
from typing import Any

import numpy as np
import pytest
import torch

from samudra.config import TrainConfig
from samudra.utils.data import ChannelStatistics

RECORD = pathlib.Path(__file__).parent / "golden" / "checkpoint_keys.json"
TEST_CONFIG = str(pathlib.Path(__file__).parent / "configs" / "train_default.yaml")


@dataclasses.dataclass(frozen=True)
class Variant:
    config: str
    overrides: tuple[str, ...] = ()
    device: str = "meta"


VARIANTS = {
    "samudra_om4_v1": Variant("samudra_om4_v1/train.yaml"),
    "samudra_om4": Variant("samudra_om4/train.yaml"),
    "samudra_om4_v2": Variant("samudra_om4_v2/train.yaml"),
    "samudra_om4_v2_highres": Variant("samudra_om4_v2_highres/train.yaml"),
    "samudra_multi_om4": Variant("samudra_multi_om4/train.yaml"),
    "samudra_mini_om4": Variant("samudra_mini_om4/train.yaml"),
    "samudra_llc": Variant("samudra_llc/train.yaml"),
    "test_model_residual": Variant(
        TEST_CONFIG, ("--model.residual", "true"), device="cpu"
    ),
}

# Grid size by the resolution named in a source's data location. The presets read
# Gaussian-grid stores; a location naming none of these is 1°.
GRID_SIZES = {"quarterdeg": (720, 1440), "halfdeg": (360, 720)}
ONE_DEGREE = (180, 360)


def grid_size(data_location: str) -> tuple[int, int]:
    matches = [size for name, size in GRID_SIZES.items() if name in data_location]
    assert len(matches) <= 1, data_location
    return matches[0] if matches else ONE_DEGREE


def state_dict_layout(variant: Variant) -> dict[str, Any]:
    """Build a config's model as training would, and describe its state dict."""
    cfg = TrainConfig.from_yaml_and_cli(
        [variant.config, "--experiment.data_root", "/unused", *variant.overrides]
    )
    layout, *others = [source.build_layout() for source in cfg.data.sources]
    for other in others:
        assert other.prognostic_var_names == layout.prognostic_var_names, variant
        assert other.boundary_var_names == layout.boundary_var_names, variant
    n_prog = len(layout.prognostic_var_names)
    n_bound = len(layout.boundary_var_names)
    input_steps, output_steps = cfg.data.input_steps, cfg.data.output_steps
    statistics = ChannelStatistics(
        mean=np.zeros(n_prog), std=np.ones(n_prog), increment_rms=np.ones(n_prog)
    )
    with torch.device(variant.device):
        model = cfg.model.build(
            prog_channels=input_steps * n_prog,
            boundary_channels=input_steps * n_bound,
            out_channels=output_steps * n_prog,
            input_steps=input_steps,
            grid_sizes=[grid_size(str(s.data_location)) for s in cfg.data.sources],
            statistics=statistics,
        )
    return {
        "model": type(model).__name__,
        "state_dict": {
            key: describe(value) for key, value in model.state_dict().items()
        },
    }


def describe(value: Any) -> str:
    """A tensor's shape, or the fields of a module's extra state."""
    if isinstance(value, torch.Tensor):
        return "x".join(map(str, value.shape)) or "scalar"
    assert isinstance(value, dict), type(value)
    return "extra: " + ", ".join(sorted(value))


def record() -> dict[str, Any]:
    return {name: state_dict_layout(variant) for name, variant in VARIANTS.items()}


@pytest.fixture(scope="module")
def recorded() -> dict[str, Any]:
    return json.loads(RECORD.read_text())


def test_record_covers_every_variant(recorded: dict[str, Any]):
    assert recorded.keys() == VARIANTS.keys()


@pytest.mark.parametrize("name", VARIANTS)
def test_checkpoint_layout_is_unchanged(name: str, recorded: dict[str, Any]):
    assert state_dict_layout(VARIANTS[name]) == recorded[name], (
        f"{name}'s state dict changed, so its saved checkpoints won't load as they "
        "are. If that's intended, add a key adapter and regenerate the record: "
        "uv run python -m tests.test_golden_checkpoint_keys"
    )


if __name__ == "__main__":
    RECORD.parent.mkdir(exist_ok=True)
    RECORD.write_text(json.dumps(record(), indent=1, sort_keys=True) + "\n")
    print(f"wrote {RECORD}")
