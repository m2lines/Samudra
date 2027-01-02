# SPDX-FileCopyrightText: 2026 Samudra Authors
#
# SPDX-License-Identifier: Apache-2.0

r"""Score checkpoints with 30-day forecasts from many start dates, against persistence.

For each checkpoint, starting from every ``--every``-th state of the split, it
runs ``--steps`` free-running steps with ``Emulator.forecast`` and records the
area-weighted mean squared error of each scored field at each lead, for the
forecast and for persistence (the starting state, held fixed). ``--split val``
reads the validation year, for learning curves and choosing checkpoints;
``--split test`` reads the test period, once, for the final numbers.

    python experiments/quickstart_filter/score.py train.yaml --split val \\
        --checkpoint s2-seed1-e10=runs/.../ckpt_10.pt --output scores.json \\
        --plugins /abs/path/tiny_conv.py --model.type=tiny_conv
"""

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import xarray as xr
import yaml

from samudra.config import TrainConfig
from samudra.utils.multiton import MultitonScope

SPLITS = {
    "val": ("2013-10-05", "2014-10-05"),
    "test": ("2014-10-10", "2022-12-24"),
}
# (name, forecast variable, level index or None for a 2-D field). The store
# names each level as a variable of its own (thetao_0); the forecast stacks
# levels along lev.
FIELDS = (("zos", "zos", None), ("sst", "thetao", 0), ("sss", "so", 0))


def stored_name(variable: str, level: int | None) -> str:
    return variable if level is None else f"{variable}_{level}"


def split_config(config: Path, split: str, output: Path) -> Path:
    """The config with its validation window set to ``split``, written beside ``output``."""
    raw = yaml.safe_load(config.read_text())
    start, end = SPLITS[split]
    (source,) = raw["data"]["sources"]
    source["val_time"] = {"start": start, "end": end}
    path = output.with_suffix(f".{split}.yaml")
    path.write_text(yaml.safe_dump(raw, sort_keys=False))
    return path


def mse(error: xr.DataArray, area: xr.DataArray) -> xr.DataArray:
    horizontal = [dim for dim in error.dims if dim != "time"]
    return (error**2).weighted(area).mean(horizontal)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("--split", choices=SPLITS, required=True)
    parser.add_argument(
        "--checkpoint", action="append", required=True, help="name=path, repeated"
    )
    parser.add_argument("--every", type=int, default=6, help="states between starts")
    parser.add_argument("--steps", type=int, default=6, help="steps per forecast")
    parser.add_argument("--output", type=Path, required=True)
    args, overrides = parser.parse_known_args()

    cfg = TrainConfig.from_yaml_and_cli(
        [str(split_config(args.config, args.split, args.output)), *overrides]
    )
    (source_cfg,) = cfg.data.sources
    truth = source_cfg.data_location.open()
    area = truth["areacello"].fillna(0)
    start, end = SPLITS[args.split]
    times = truth.time.sel(time=slice(start, end)).values
    # Each start needs the input history before it and `steps` states after it.
    history = cfg.data.input_steps - 1
    starts = times[history : len(times) - args.steps : args.every]
    device = "cuda" if torch.cuda.is_available() else "cpu"

    results = {
        "split": args.split,
        "window": [start, end],
        "starts": [str(t) for t in starts],
        "steps": args.steps,
        "fields": [name for name, _, _ in FIELDS],
        "checkpoints": {},
    }
    with MultitonScope():
        data = cfg.data.build(
            cfg.experiment.resolved_data_root, include_inference=False
        )
        emulator = cfg.model.build(data).to(device)
        for entry in args.checkpoint:
            name, path = entry.split("=", 1)
            emulator.load_checkpoint(path)
            began = time.time()
            model_mse = {f: [] for f, _, _ in FIELDS}
            persistence_mse = {f: [] for f, _, _ in FIELDS}
            for t0 in starts:
                forecast = emulator.forecast(data, steps=args.steps, start=t0)
                for field, variable, level in FIELDS:
                    observed = truth[stored_name(variable, level)]
                    predicted = forecast[variable]
                    if level is not None:
                        predicted = predicted.isel(lev=level)
                    target = observed.sel(time=predicted.time).load()
                    initial = observed.sel(time=t0).load()
                    model_mse[field].append(mse(predicted - target, area).values)
                    persistence_mse[field].append(
                        mse(initial.expand_dims(time=target.time) - target, area).values
                    )
            results["checkpoints"][name] = {
                "path": path,
                "seconds": round(time.time() - began, 1),
                "mse": {f: np.asarray(v).tolist() for f, v in model_mse.items()},
                "persistence_mse": {
                    f: np.asarray(v).tolist() for f, v in persistence_mse.items()
                },
            }
            summary = {
                f: [
                    round(math.sqrt(m), 4)
                    for m in np.mean(model_mse[f], axis=0).tolist()
                ]
                for f, _, _ in FIELDS
            }
            print(f"{name}: RMSE by lead {summary}", flush=True)
            args.output.write_text(json.dumps(results))
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
