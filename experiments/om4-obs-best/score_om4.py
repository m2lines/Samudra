# SPDX-FileCopyrightText: 2026 Samudra Authors
# SPDX-License-Identifier: Apache-2.0
"""Score checkpoints against OM4's own 3-D state on held-out 2015-2022.

The observation scorer (``score_obs.py``) can only check the interior against
IAP's 14 monthly T/S levels. Here each forecast starts from OM4's surface
history instead, with OM4 (JRA55-do) forcing through the ``om4-family`` domain,
and every one of the 77 channels (U, V, T, S at 19 levels, SSH) is scored
against OM4's five-day means. OM4 training months end in July 2013, so these
years are held out. This is the OM4 analogue of the LLC interior scoring in #1056.

The history is masked with the satellite coverage of the same dates, as OM4
examples are masked in training (there with a random date's coverage). Recipes
trained on observations only never trained their ``om4-family`` adapters, which
stay identity: for them this tests transfer to OM4's inputs and forcing.

Two steps:

``cache <checkpoint> <data_root> <cache_dir>``
    Reads the OM4 frames the test origins need, the normalized OM4 forcing and a
    1994-2013 climatology per five-day slot of the year, once, with many reader
    threads (OM4.zarr holds one file per frame and variable).
``score <checkpoints.txt> <data_root> <cache_dir> <output_dir> [first last]``
    ``levels.parquet``: area-weighted squared-error sums and weights per model,
    origin, lead step and channel. Baselines: the 1994-2013 slot climatology,
    and persistence of OM4's true last-history state (which the models never see
    below the surface, so it is an unfair, optimistic reference).
    ``maps.npz``: squared-error sums for selected channels at days 30, 90 and
    365, and zonal sums of squared error for every channel at those leads.
"""

import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from score_obs import load_model

from samudra.observations.config import ObservationTrainConfig
from samudra.observations.constants import (
    FORECAST_STEPS,
    HISTORY_STEPS,
    LAST_HISTORY_STEP,
    MODEL_DEPTHS,
    MODEL_FORCING_VARIABLES,
    SALINITY_OFFSET,
    SSH_CHANNEL,
    STATE_CHANNELS,
    SURFACE_CHANNELS,
    TEMPERATURE_OFFSET,
)
from samudra.observations.model_data import ModelMonths, calendar_context
from samudra.observations.samples import Samples
from samudra.utils.device import autocast

FIRST, LAST = "2015-01", "2021-12"
CLIMATOLOGY_YEARS = range(1994, 2014)  # Twenty training years.
SLOTS = 73
LEADS = {5: 30, 17: 90, 72: 365}  # step index -> lead day (end of step)
MAP_DEPTHS = (0, 5, 9, 12)  # 2.5, 105, 550, 1400 m
MAP_CHANNELS = (
    [TEMPERATURE_OFFSET + d for d in MAP_DEPTHS]
    + [SALINITY_OFFSET + d for d in MAP_DEPTHS]
    + [0, SSH_CHANNEL]
)
READERS = 48
LEAP_GAP = timedelta(days=1)


def slot(midpoint) -> int:
    """Five-day slot of the year, 0..72; OM4 re-anchors each year on January 3."""
    days = (midpoint - type(midpoint)(midpoint.year, 1, 1)).total_seconds() / 86400
    return min(int(days // 5), SLOTS - 1)


def om4_reader(checkpoint: Path, data_root: str) -> tuple[ModelMonths, Samples]:
    config = yaml.safe_load((checkpoint.parents[1] / "config.yaml").read_text())
    config["experiment"]["data_root"] = data_root
    cfg = ObservationTrainConfig.model_validate(config)
    data = Samples(
        cfg.data.local_path("observations", cfg.experiment),
        torch.device("cpu"),
        daily=cfg.data.local_path("daily", cfg.experiment),
        normalization=cfg.data.local_path("normalization", cfg.experiment),
    )
    root = cfg.data.local_path("om4", cfg.experiment)
    return ModelMonths(root / "OM4.zarr", "om4", data.grid, root), data


def cache(checkpoint: Path, data_root: str, out: Path) -> None:
    om4, _ = om4_reader(checkpoint, data_root)
    z, names, mask = om4.store, om4.names, om4.mask
    starts = {}
    for origin in pd.period_range(FIRST, LAST, freq="M"):
        first = type(om4.midpoints[0])(origin.year, origin.month, 1)
        start = int(np.searchsorted(om4.bounds[:, 1], first, side="right"))
        stop = start + FORECAST_STEPS
        if om4.bounds[start, 0] - first > LEAP_GAP or stop > len(om4.bounds):
            raise ValueError(f"OM4 does not cover {origin}")
        # OM4 re-anchors each year on January 3, so the step across a leap year's
        # end is six days; its five-day-centred bounds then leave a one-day gap.
        gaps = (
            om4.bounds[start - HISTORY_STEPS + 1 : stop, 0]
            - om4.bounds[start - HISTORY_STEPS : stop - 1, 1]
        )
        if any(gap not in (timedelta(0), LEAP_GAP) for gap in gaps):
            raise ValueError(f"OM4 has a gap in the {origin} window: {set(gaps)}")
        starts[str(origin)] = start
    lo = min(starts.values()) - HISTORY_STEPS
    hi = max(starts.values()) + FORECAST_STEPS
    climatology_steps = [
        t for t, m in enumerate(om4.midpoints) if m.year in CLIMATOLOGY_YEARS
    ]

    def frame(t: int) -> tuple[np.ndarray, np.ndarray]:
        state = np.stack([z[n][t] for n in names]).astype(np.float32)
        state = np.where(mask, state, 0).astype(np.float32)
        if not np.isfinite(state).all():
            raise ValueError(f"Nonfinite OM4 state at step {t}")
        forcing = np.stack([z[n][t] for n in MODEL_FORCING_VARIABLES])
        forcing = (forcing - om4.forcing_mean[:, None, None]) / om4.forcing_std[
            :, None, None
        ]
        return state, np.where(mask[TEMPERATURE_OFFSET], forcing, 0).astype(np.float32)

    out.mkdir(parents=True, exist_ok=True)
    truth = np.lib.format.open_memmap(
        out / "truth.npy", "w+", np.float32, (hi - lo, STATE_CHANNELS, *mask.shape[-2:])
    )
    forcing = np.zeros(
        (hi - lo, len(MODEL_FORCING_VARIABLES), *mask.shape[-2:]), np.float32
    )
    with ThreadPoolExecutor(READERS) as pool:
        for k, (state, force) in enumerate(pool.map(frame, range(lo, hi))):
            truth[k], forcing[k] = state, force
        truth.flush()
        print(f"read {hi - lo} test-period frames", flush=True)
        total = np.zeros((SLOTS, STATE_CHANNELS, *mask.shape[-2:]))
        count = np.zeros(SLOTS)
        for t, (state, _) in zip(
            climatology_steps, pool.map(frame, climatology_steps), strict=True
        ):
            total[slot(om4.midpoints[t])] += state
            count[slot(om4.midpoints[t])] += 1
    if (count < len(CLIMATOLOGY_YEARS) - 1).any():
        raise ValueError(f"Climatology slots are uneven: {count}")
    np.save(
        out / "climatology.npy", (total / count[:, None, None, None]).astype(np.float32)
    )
    np.save(out / "forcing.npy", forcing)
    np.savez(
        out / "index.npz",
        first_step=lo,
        origins=np.array(list(starts)),
        starts=np.array([s - lo for s in starts.values()]),
        midpoints=np.array([m.isoformat() for m in om4.midpoints[lo:hi]]),
        slots=np.array([slot(m) for m in om4.midpoints[lo:hi]]),
        mask=mask,
        climatology_counts=count,
    )
    print(
        f"wrote {out}: steps {lo}..{hi}, climatology from {len(climatology_steps)} frames",
        flush=True,
    )


@torch.no_grad()
def forecast(model, data: Samples, surface, validity, forcing, contexts, mask):
    """Physical predictions [73, 77, y, x] from OM4 history through the om4-family path."""
    out = []
    with autocast(torch.device(data.device).type == "cuda", torch.bfloat16):
        states = model.initialize(
            surface[:, :HISTORY_STEPS],
            forcing[:, :HISTORY_STEPS],
            contexts[:, LAST_HISTORY_STEP],
            mask,
            validity,
            domain="om4-family",
        )
        for step in range(FORECAST_STEPS):
            index = slice(HISTORY_STEPS + step, HISTORY_STEPS + step + 1)
            prediction, states = model.continue_forecast(
                states, forcing[:, index], contexts[:, index], mask, domain="om4-family"
            )
            out.append(data.physical(prediction)[0, 0].float())
    return torch.stack(out)


def score(
    listing: Path, data_root: str, cache_dir: Path, output: Path, first: str, last: str
) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    labels = {}
    for line in listing.read_text().splitlines():
        if line.strip() and not line.startswith("#"):
            label, path = line.split("=", 1)
            labels[label.strip()] = Path(path.strip())
    models = {
        label: load_model(path, data_root, device) for label, path in labels.items()
    }
    data = next(iter(models.values()))[1]
    index = np.load(cache_dir / "index.npz")
    mask_np = index["mask"].astype(bool)
    if not np.array_equal(mask_np, np.asarray(data.grid["mask"], bool)):
        raise ValueError("Cached OM4 mask differs from the checkpoints' grid")
    truth = np.load(cache_dir / "truth.npy", mmap_mode="r")
    forcing_all = np.load(cache_dir / "forcing.npy", mmap_mode="r")
    climatology = torch.as_tensor(np.load(cache_dir / "climatology.npy"), device=device)
    midpoints = [datetime.fromisoformat(m) for m in index["midpoints"]]
    starts = dict(zip(index["origins"].tolist(), index["starts"].tolist(), strict=True))
    mask = torch.as_tensor(mask_np, device=device)
    lat = np.asarray(data.grid["lat"])
    area = torch.as_tensor(
        np.broadcast_to(np.cos(np.deg2rad(lat))[:, None], mask_np.shape[-2:]).copy(),
        device=device,
        dtype=torch.float64,
    )
    weight = mask * area  # [77, y, x]
    total = weight.sum((-2, -1))  # [77]
    mean = torch.as_tensor(
        np.asarray(data.grid["mean"]), device=device, dtype=torch.float32
    )
    std = torch.as_tensor(
        np.asarray(data.grid["std"]), device=device, dtype=torch.float32
    )
    names = [*labels, "climatology", "persistence"]
    sq_maps = {
        (m, lead): torch.zeros(
            (len(MAP_CHANNELS), *mask_np.shape[-2:]), device=device, dtype=torch.float64
        )
        for m in names
        for lead in LEADS
    }
    zonal = {
        (m, lead): torch.zeros(
            (STATE_CHANNELS, mask_np.shape[-2]), device=device, dtype=torch.float64
        )
        for m in names
        for lead in LEADS
    }
    rows = []
    origins = [str(p) for p in pd.period_range(first, last, freq="M")]
    for number, origin in enumerate(origins):
        start = starts[origin]
        window = slice(start - HISTORY_STEPS, start + FORECAST_STEPS)
        states = torch.as_tensor(np.array(truth[window]), device=device)
        target = states[HISTORY_STEPS:]
        coverage = data.trajectory(f"{origin}-01", steps=FORECAST_STEPS, split="test")[
            "validity"
        ]
        visible = (
            coverage[:, :HISTORY_STEPS].to(device).bool()
            & mask[SURFACE_CHANNELS].bool()
        )
        surface = (
            states[:HISTORY_STEPS, SURFACE_CHANNELS]
            - mean[SURFACE_CHANNELS, None, None]
        ) / std[SURFACE_CHANNELS, None, None]
        surface = torch.where(visible[0], surface, 0)[None]
        forcing = torch.as_tensor(np.array(forcing_all[window]), device=device)[None]
        contexts = torch.as_tensor(
            calendar_context(data.grid["lat"], data.grid["lon"], midpoints[window]),
            device=device,
        )[None]
        predictions = {
            label: forecast(model, data, surface, visible, forcing, contexts, mask)
            for label, (model, _) in models.items()
        }
        predictions["climatology"] = climatology[
            torch.as_tensor(
                index["slots"][start : start + FORECAST_STEPS], device=device
            )
        ]
        predictions["persistence"] = states[LAST_HISTORY_STEP].expand_as(target)
        for name, prediction in predictions.items():
            error = torch.where(
                mask, prediction.double() - target.double(), 0
            )  # [73, 77, y, x]
            sse = (error.square() * area).sum((-2, -1)).cpu().numpy()
            for step in range(FORECAST_STEPS):
                for channel in range(STATE_CHANNELS):
                    rows.append(
                        (
                            name,
                            origin,
                            step,
                            channel,
                            sse[step, channel],
                            float(total[channel]),
                        )
                    )
            for step in LEADS:
                sq_maps[(name, step)] += error[step, MAP_CHANNELS].square()
                zonal[(name, step)] += error[step].square().sum(-1)
        print(f"{origin} done ({number + 1}/{len(origins)})", flush=True)
    output.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        rows, columns=["model", "origin", "step", "channel", "sse", "weight"]
    ).to_parquet(output / "levels.parquet")
    n = len(origins)
    zonal_count = mask.sum(-1).double()  # [77, y]
    payload = {
        **{
            f"{m}|map|day{LEADS[s]}": np.sqrt(v.cpu().numpy() / n).astype(np.float32)
            for (m, s), v in sq_maps.items()
        },
        **{
            f"{m}|zonal|day{LEADS[s]}": np.sqrt(
                (v / (n * zonal_count).clamp(min=1)).cpu().numpy()
            ).astype(np.float32)
            for (m, s), v in zonal.items()
        },
        "map_channels": np.array(MAP_CHANNELS),
        "map_depths": np.array(MAP_DEPTHS),
        "lat": lat,
        "lon": np.asarray(data.grid["lon"]),
        "mask": mask_np,
        "names": np.asarray(data.grid["names"]),
        "model_depths": np.array(MODEL_DEPTHS),
    }
    np.savez_compressed(output / "maps.npz", **payload)
    print("wrote", output, flush=True)


def main() -> None:
    command, *args = sys.argv[1:]
    if command == "cache":
        cache(Path(args[0]), args[1], Path(args[2]))
    elif command == "score":
        first, last = (args[4], args[5]) if len(args) > 5 else (FIRST, LAST)
        score(Path(args[0]), args[1], Path(args[2]), Path(args[3]), first, last)
    else:
        raise ValueError(f"Unknown command {command}")


if __name__ == "__main__":
    main()
