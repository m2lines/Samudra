# SPDX-FileCopyrightText: 2026 Samudra Authors
# SPDX-License-Identifier: Apache-2.0
"""Write one multi-step fine-tuning stage's train.yaml from the base run's config.

Usage: python make_stage.py <base train.yaml> <parent checkpoint> <arm> <stage> <run root> <out>

The base config fixes data, architecture and the residual scale. Each stage starts
from its parent's EMA weights (stage 1: the base run's checkpoint before cooldown;
later stages: the previous stage's endpoint) and trains STAGE_UPDATES updates on
windows of LADDER[stage] six-hour steps, at a constant learning rate. Fine-tuning
arms backpropagate through every window with no replay; the control keeps the base
recipe's three-day windows and replay.
"""

import sys
from pathlib import Path

import yaml

from samudra.observations.config import ObservationTrainConfig

LADDER = {"long": [20, 28, 40, 56, 84, 120], "short": [12] * 6}  # Six-hour steps.
ARMS = {
    # arm: (ladder, keep the base's replay). Every base is an increment model with
    # whole-state loss units and replay to day 21 (Beta job 249899 and its obs-only
    # twin), started here from its checkpoint before the obs-only cooldown.
    "A": ("long", False),  # LLC + obs: multi-step fine-tuning, the candidate.
    "B": ("long", False),  # Obs only: the same fine-tuning from the obs-only twin.
    "C": ("short", True),  # LLC + obs: the base recipe continued for the same updates.
}
STAGE_UPDATES = 520
LEARNING_RATE = 1e-5  # OM4's better fine-tuning rate (#1007); the base ran at 1e-4.


def main() -> None:
    base, parent, arm, stage, root, out = sys.argv[1:]
    ladder, replay = ARMS[arm]
    stage_index = int(stage)
    cfg = yaml.safe_load(Path(base).read_text())
    if (
        cfg["model"].get("residual") is None
        or cfg["snapshot"].get("forecast_loss_units") != "state"
        or cfg["fresh_examples"] == cfg["gradient_accumulation_steps"]
    ):
        raise ValueError(f"{base} is not an increment + state-loss + replay base")
    cfg["experiment"]["base_output_dir"] = root
    cfg["experiment"]["name"] = f"msft-{arm}-stage{stage_index}"
    cfg["experiment"]["wandb"].update(
        mode="online",
        group="multistep-finetune",
        tags=["llc", "six-hour", "multistep-finetune", f"arm-{arm}"],
    )
    cfg["snapshot"]["forecast_steps"] = LADDER[ladder][stage_index - 1]
    cfg["finetune"] = {"from_ckpt": parent}
    cfg["fork_ckpt_path"] = None
    cfg["resume_ckpt_path"] = None
    cfg["learning_rate"] = LEARNING_RATE
    cfg["scheduler"] = None
    cfg["main_updates"], cfg["post_training_updates"] = STAGE_UPDATES, 0
    cfg["post_training_scheduler"] = None
    cfg["post_training_learning_rate"] = None
    cfg["milestone_updates"] = []
    if not replay:
        # Full backpropagation through every window; no replayed states.
        cfg["fresh_examples"] = cfg["gradient_accumulation_steps"]
    cfg["validation_freq"] = 130
    cfg["save_freq"] = 65
    cfg["probe"] = {}
    ObservationTrainConfig.model_validate(cfg)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(yaml.safe_dump(cfg, sort_keys=False))


if __name__ == "__main__":
    main()
