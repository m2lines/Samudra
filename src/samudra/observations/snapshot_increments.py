# SPDX-FileCopyrightText: 2026 Samudra Authors
# SPDX-License-Identifier: Apache-2.0
"""Write each LLC state channel's typical six-hour change, for ``data.increment_rms``.

The residual head (``model.residual: increment_rms``) predicts each step's change
in units of the channel's typical change, as #1043 does for OM4. Here that is the
RMS of six-hour changes of the LLC state over wet cells, in physical units, over
the LLC training split, unweighted, like ``make_norm_datasets``' increment RMS.
Observations supply only daily SST and SSH, so every channel, SST and SSH
included, takes its scale from LLC.

Run where the snapshot preparation and LLC store are readable:
``python -m samudra.observations.snapshot_increments <train.yaml> <output.npz>``.
The output records its LLC store and interval; point ``data.increment_rms`` at it.
"""

import argparse
from pathlib import Path

import numpy as np
import torch
import yaml

from samudra.observations.config import ObservationTrainConfig
from samudra.observations.snapshot import LLC_STATE_NAMES
from samudra.observations.snapshot_data import SnapshotSources
from samudra.utils.data import CanonicalReadRequest


def increment_rms(
    sources: SnapshotSources, start: np.datetime64, end: np.datetime64
) -> tuple[np.ndarray, int]:
    """RMS over wet, finite cells of changes between consecutive steps in [start, end)."""
    step = np.timedelta64(sources.task.step_hours, "h")
    times = np.arange(start, end, step)
    indices = sources.llc_times.get_indexer(times)
    if len(indices) < 2 or (indices < 0).any():
        raise ValueError(
            f"Need consecutive LLC snapshots every {step} in [{start}, {end})"
        )
    wet = sources.obs.grid["wet_area"] > 0
    total = np.zeros(len(LLC_STATE_NAMES))
    count = np.zeros(len(LLC_STATE_NAMES))
    previous = None
    for index in indices:
        values = sources.reader.read(
            CanonicalReadRequest(np.array([index]), LLC_STATE_NAMES)
        )[0].astype(np.float64)
        if previous is not None:
            change = values - previous
            valid = wet & np.isfinite(change)
            total += (np.where(valid, change, 0) ** 2).sum((-2, -1))
            count += valid.sum((-2, -1))
        previous = values
    if (count == 0).any():
        raise ValueError("A channel has no wet samples")
    return np.sqrt(total / count), len(indices) - 1


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    values = yaml.safe_load(args.config.read_text())
    values["data"]["increment_rms"] = None  # This writes it; reading it is circular.
    values["model"]["residual"] = None
    cfg = ObservationTrainConfig.model_validate(values)
    sources = SnapshotSources(cfg, torch.device("cpu"))
    start, end = map(np.datetime64, sources.proof["splits"]["llc"]["train"])
    tau, pairs = increment_rms(sources, start, end)
    np.savez(
        args.output,
        names=np.array(LLC_STATE_NAMES),
        increment_rms=tau,
        over=np.array("wet"),
        step_hours=np.array(sources.task.step_hours),
        interval=np.array([str(start), str(end)]),
        llc_metadata_sha256=np.array(sources.proof["llc_metadata_sha256"]),
        pairs=np.array(pairs),
    )
    print(f"{pairs} six-hour changes; wrote {args.output}")
    for name in ("thetao_0", "zos", "uo_0", "so_10", "thetao_40"):
        print(name, float(tau[LLC_STATE_NAMES.index(name)]))


if __name__ == "__main__":
    main()
