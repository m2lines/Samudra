# SPDX-FileCopyrightText: 2026 Samudra Authors
#
# SPDX-License-Identifier: Apache-2.0

r"""Forecast a trained arm through the config's inference window.

The run's saved ``config.yaml`` names the arm's model type, its fields and the
plugin that registers it, so any arm forecasts the same way::

    python experiments/lstm-vs-samudra2/forecast.py RUN/config.yaml \\
        --weights RUN/saved_nets/ema_ckpt.pt --out DIR -- --experiment.data_root=...

``--ema`` takes the EMA's weights from a periodic training checkpoint
(``ckpt_12.pt``); ``--state-stats FILE.csv`` logs the model's state at every
call. Arguments after ``--`` override the config, in the ``samudra train``
syntax: ``--model.carry=false`` runs a memory arm's weights with its state
reset every call.
"""

import argparse
import json
import logging
import os
from pathlib import Path

import common


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("config", type=Path, help="The run's config.yaml")
    parser.add_argument("--weights", required=True, help="The run's EMA checkpoint")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--steps", type=int, help="Default: the whole inference window")
    parser.add_argument(
        "--ema",
        action="store_true",
        help="Take the EMA's weights from a training checkpoint (ckpt_N.pt)",
    )
    parser.add_argument("--state-stats", type=Path, help="CSV to log the state to")
    args, overrides = parser.parse_known_args()
    overrides = [o for o in overrides if o != "--"]
    record = {"config": str(args.config), "commit": os.environ.get("CODE_COMMIT")}
    logging.getLogger(__name__).info("Forecast: %s", json.dumps(record))
    common.run_forecast(
        args.config,
        args.weights,
        args.out,
        args.steps,
        overrides,
        ema=args.ema,
        state_stats=args.state_stats,
    )


if __name__ == "__main__":
    main()
