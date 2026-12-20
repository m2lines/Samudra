# SPDX-FileCopyrightText: 2026 Samudra Authors
#
# SPDX-License-Identifier: Apache-2.0

"""Golden test: the state-dict layout that trained checkpoints are saved in.

A checkpoint stores the model's state dict, its EMA weights, and the optimizer
state, so renaming, reshaping or reordering parameters stops old checkpoints from
loading. For each bundled model preset, `tests/golden/checkpoint_keys.json`
records the layout today's code (commit f8000e5de) saves:

- the state dict's keys and shapes;
- the parameters in order, because the optimizer stores its state by position;
- the EMA's parameter names, which keep `_checkpoint_wrapped_module` where
  activation checkpointing wraps a module, unlike the state dict.

The library refactor (docs/design/library-rfc.md) splits the model into a network
and an emulator, which changes this layout on purpose. Its key adapter replaces
`upgrade` below, and this test then checks the adapter maps every recorded layout
onto the one the new code builds. The record stays as it is: it is the old layout.

The presets are built on the meta device, so no parameter memory is allocated. A
residual head checks its scale's values when it's built, which meta tensors can't
do, so the residual variant is the small test model on the CPU.

Regenerate it (`uv run python -m tests.test_golden_checkpoint_keys`) only from
code that still saves the old layout, for example after a preset's architecture
changes on purpose before the refactor lands.
"""

import dataclasses
import json
import pathlib
from typing import Any

import numpy as np
import pytest
import torch

from samudra.config import TrainConfig
from samudra.emulator import migrate_checkpoint
from samudra.utils.data import ChannelStatistics
from samudra.utils.ema import EMATracker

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
        "model": type(model.network).__name__,
        "state_dict": {
            key: describe(value) for key, value in model.state_dict().items()
        },
        "parameter_order": [name for name, _ in model.named_parameters()],
        "ema": sorted(
            EMATracker(model).get_state(include_ema_params=True)["ema_params"]
        ),
    }


def describe(value: Any) -> str:
    """A tensor's shape, or the fields of a module's extra state."""
    if isinstance(value, torch.Tensor):
        return "x".join(map(str, value.shape)) or "scalar"
    assert isinstance(value, dict), type(value)
    return "extra: " + ", ".join(sorted(value))


def record() -> dict[str, Any]:
    return {name: state_dict_layout(variant) for name, variant in VARIANTS.items()}


def upgrade(layout: dict[str, Any]) -> dict[str, Any]:
    """The recorded layout, as the current code lays it out.

    Runs the recorded keys and names through `migrate_checkpoint`, the adapter
    every checkpoint load uses, keeping their order.
    """
    checkpoint = migrate_checkpoint(
        {
            "model": {k: _undescribe(v) for k, v in layout["state_dict"].items()},
            "ema": {"ema_params": dict.fromkeys(layout["ema"])},
        }
    )
    order = migrate_checkpoint({"model": dict.fromkeys(layout["parameter_order"])})
    return {
        **layout,
        "state_dict": {
            k: v if isinstance(v, str) else describe(v)
            for k, v in checkpoint["model"].items()
        },
        "parameter_order": list(order["model"]),
        "ema": sorted(checkpoint["ema"]["ema_params"]),
    }


def _undescribe(value: str) -> str | dict[str, None]:
    """An extra state's recorded fields as a dict, so the migration can read it."""
    if not value.startswith("extra: "):
        return value
    return dict.fromkeys(value.removeprefix("extra: ").split(", "))


@pytest.fixture(scope="module")
def recorded() -> dict[str, Any]:
    record = json.loads(RECORD.read_text())
    assert record.keys() == VARIANTS.keys(), "the record and VARIANTS disagree"
    return record


@pytest.mark.parametrize("name", VARIANTS)
def test_checkpoint_layout_is_unchanged(name: str, recorded: dict[str, Any]):
    assert state_dict_layout(VARIANTS[name]) == upgrade(recorded[name]), (
        f"{name}'s checkpoint layout changed, so its saved checkpoints won't load "
        "as they are: extend the key adapter in `upgrade`, don't rerecord"
    )


if __name__ == "__main__":
    RECORD.parent.mkdir(exist_ok=True)
    RECORD.write_text(json.dumps(record(), indent=1, sort_keys=True) + "\n")
    print(f"wrote {RECORD}")
