# SPDX-FileCopyrightText: 2026 Samudra Authors
# SPDX-License-Identifier: Apache-2.0
"""Merge rollout_eval.py shards into Parquet tables for OSN.

Output, next to the shards:

* ``rollout_scores.parquet``: ``(source, estimate, origin, lead_hours, channel,
  mse_normalized, mse_physical)``, one row per origin, lead, channel and
  estimate (a checkpoint label or a baseline name).
* ``rollout_diagnostics.parquet``: daily largest normalized prediction and mean
  predicted SST/SSH per checkpoint and origin, and the first nonfinite step.
* ``rollout_manifest.json``: checkpoints, origins and code identity.

Fails unless every shard evaluated the same checkpoints and origin cohort and
every origin was scored exactly once.
"""

import argparse
import json
from pathlib import Path

import pandas as pd


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    folder = parser.parse_args().folder
    manifests = [
        json.loads(p.read_text()) for p in sorted(folder.glob("manifest-part-*.json"))
    ]
    if not manifests:
        raise ValueError(f"No shard manifests in {folder}")
    shared = ("checkpoints", "origins", "days", "preparation_sha256", "code_sha256")
    for m in manifests[1:]:
        for key in shared:
            if m[key] != manifests[0][key]:
                raise ValueError(f"Shards disagree on {key}")
    sizes = {int(m["shard"].split("/")[1]) for m in manifests}
    if sizes != {len(manifests)}:
        raise ValueError(f"Expected {sizes} shards, found {len(manifests)}")
    scores = pd.concat(
        pd.read_csv(p) for p in sorted(folder.glob("scores-part-*.csv.gz"))
    )
    for source, origins in manifests[0]["origins"].items():
        scored = scores[(scores["source"] == source)]
        counts = scored.groupby("origin")[["estimate", "lead_hours", "channel"]].apply(
            lambda frame: frame.duplicated().sum()
        )
        if set(scored["origin"]) != set(origins) or counts.any():
            raise ValueError(f"{source} origins are missing or scored twice")
    scores["origin"] = pd.to_datetime(scores["origin"])
    scores["lead_hours"] = scores["lead_hours"].astype("int16")
    scores = scores.sort_values(
        ["source", "estimate", "origin", "lead_hours", "channel"]
    )
    scores.to_parquet(
        folder / "rollout_scores.parquet", index=False, compression="zstd"
    )
    diagnostics = pd.DataFrame(
        [
            row
            for p in sorted(folder.glob("diagnostics-part-*.json"))
            for row in json.loads(p.read_text())
        ]
    )
    diagnostics["origin"] = pd.to_datetime(diagnostics["origin"])
    diagnostics["first_nonfinite_step"] = diagnostics["first_nonfinite_step"].astype(
        "Int16"
    )
    diagnostics.to_parquet(
        folder / "rollout_diagnostics.parquet", index=False, compression="zstd"
    )
    merged = {key: manifests[0][key] for key in shared}
    merged.update(
        config=manifests[0]["config"],
        scored_lead_hours=manifests[0]["scored_lead_hours"],
        obs_climatology=manifests[0].get("obs_climatology"),
        shard_seconds=[m["seconds"] for m in manifests],
    )
    (folder / "rollout_manifest.json").write_text(json.dumps(merged, indent=1))
    print(len(scores), "score rows;", len(diagnostics), "diagnostic rows")


if __name__ == "__main__":
    main()
