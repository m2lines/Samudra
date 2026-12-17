# SPDX-FileCopyrightText: 2026 Samudra Authors
# SPDX-License-Identifier: Apache-2.0
"""Score checkpoints on the held-out observation years (2015-2022 test split).

Each origin month runs one continuous 365-day forecast (73 five-day steps) from
observed surface history, with ERA5 forcing prescribed, like the training-time
validation but on many origins the run never selected on. Outputs:

- ``surface.parquet``: per model, origin, lead step and channel (SST, SSH), the
  area-weighted squared-error sum and weight. Baselines: persistence of the last
  observed five days, monthly training climatology interpolated to each date, and anomaly persistence
  (climatology plus the last observed anomaly). Persistence fills cells unobserved
  in the last history interval with climatology.
- ``interior.parquet``: calendar-month means of forecast T and S against monthly
  IAP, per model, origin, forecast month, variable and depth (no baseline: the
  archive holds no IAP climatology).
- ``maps.npz``: squared-error sums and counts per model, channel and lead (days
  30, 90, 180, 365), and one origin's fields for figures.

Usage: python score_obs.py <checkpoints.txt> <data_root> <output_dir> [first last]
``checkpoints.txt`` holds ``label=path`` lines; each run's config.yaml sits two
directories above its checkpoint, and its EMA weights are scored.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

from samudra.observations.config import ObservationTrainConfig
from samudra.observations.constants import (
    FORECAST_STEPS,
    HISTORY_STEPS,
    LAST_HISTORY_STEP,
    MODEL_DEPTHS,
    OBSERVED_DEPTHS,
    SALINITY_OFFSET,
    SURFACE_CHANNELS,
    TEMPERATURE_OFFSET,
)
from samudra.observations.samples import Samples
from samudra.utils.device import autocast
from samudra.utils.ema import EMATracker

MAP_LEADS = {6: 30, 18: 90, 36: 180, 72: 365}  # step index -> lead day (end of step)
FIELD_LEADS = (5, 72)  # Fields saved for the figure origin: days 30 and 365.
FIELD_DEPTHS = (0, 5, 9, 12)  # Model levels for interior figure fields.
CHANNELS = ("sst", "ssh")


def load_model(path: Path, data_root: str, device: torch.device):
    config = yaml.safe_load((path.parents[1] / "config.yaml").read_text())
    config["experiment"]["data_root"] = data_root
    cfg = ObservationTrainConfig.model_validate(config)
    data = Samples(
        cfg.data.local_path("observations", cfg.experiment),
        device,
        daily=cfg.data.local_path("daily", cfg.experiment),
        normalization=cfg.data.local_path("normalization", cfg.experiment),
        increment_rms=None
        if cfg.data.increment_rms is None
        else cfg.data.local_path("increment_rms", cfg.experiment),
    )
    model = cfg.model.build(data.grid["names"].tolist(), data.increment_scale)
    model = model.to(device)
    saved = torch.load(path, map_location="cpu", weights_only=False)
    model.load_state_dict(saved["model"])
    EMATracker.from_state(saved["ema"], model).copy_to(model)
    model.eval()
    return model, data


@torch.no_grad()
def forecast(model, data: Samples, trajectory) -> torch.Tensor:
    """Physical predictions, [73, 77, y, x], float32 on CPU."""
    out = []
    with autocast(torch.device(data.device).type == "cuda", torch.bfloat16):
        states = model.initialize(
            trajectory["surface"][:, :HISTORY_STEPS],
            trajectory["forcing"][:, :HISTORY_STEPS],
            trajectory["contexts"][:, LAST_HISTORY_STEP],
            data.mask,
            trajectory["validity"][:, :HISTORY_STEPS],
            domain="observation",
        )
        for step in range(FORECAST_STEPS):
            index = slice(HISTORY_STEPS + step, HISTORY_STEPS + step + 1)
            prediction, states = model.continue_forecast(
                states,
                trajectory["forcing"][:, index],
                trajectory["contexts"][:, index],
                data.mask,
                domain="observation",
            )
            out.append(data.physical(prediction)[0, 0].float().cpu())
    return torch.stack(out)


def host(tensor: torch.Tensor) -> np.ndarray:
    return tensor.detach().cpu().numpy().astype(np.float64)


def to_device(trajectory, device):
    return {
        k: v.to(device) if isinstance(v, torch.Tensor) else v
        for k, v in trajectory.items()
    }


def seasonal(climatology: np.ndarray, dates: pd.DatetimeIndex) -> np.ndarray:
    """Monthly climatology linearly interpolated to dates, months at mid-month.

    A stepwise monthly climatology jumps at month boundaries, which handicaps
    climatology and anomaly persistence by up to a month of seasonal change.
    """
    position = (dates.dayofyear.to_numpy() - 0.5) / (
        365 + dates.is_leap_year.astype(int)
    ) * 12 - 0.5
    lower = np.floor(position).astype(int)
    weight = (position - lower)[:, None, None, None]
    return (1 - weight) * climatology[lower % 12] + weight * climatology[
        (lower + 1) % 12
    ]


def baselines(trajectory, climatology: np.ndarray) -> dict[str, np.ndarray]:
    """Physical [73, 2, y, x] SST/SSH baseline forecasts."""
    raw = np.asarray(trajectory["raw"]["surface"], dtype=np.float64)
    midpoints = pd.DatetimeIndex(trajectory["raw"]["midpoints"])
    clim = seasonal(climatology, midpoints[HISTORY_STEPS:])
    last = raw[LAST_HISTORY_STEP]
    last_clim = seasonal(climatology, midpoints[LAST_HISTORY_STEP:HISTORY_STEPS])[0]
    last = np.where(np.isfinite(last), last, last_clim)
    return {
        "persistence": np.broadcast_to(last, clim.shape),
        "climatology": clim,
        "anomaly_persistence": clim + (last - last_clim)[None],
    }


def main() -> None:
    listing, data_root, out = sys.argv[1:4]
    first, last = (
        (sys.argv[4], sys.argv[5]) if len(sys.argv) > 5 else ("2015-01", "2021-12")
    )
    output = Path(out)
    output.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    labels = {}
    for line in Path(listing).read_text().splitlines():
        if line.strip() and not line.startswith("#"):
            label, path = line.split("=", 1)
            labels[label.strip()] = Path(path.strip())
    models = {
        label: load_model(path, data_root, device) for label, path in labels.items()
    }
    data = next(iter(models.values()))[1]
    for _, other in models.values():
        if not np.array_equal(other.grid["mean"], data.grid["mean"]):
            raise ValueError("Checkpoints use different normalizations")
    climatology = np.asarray(data.stats["surface_climatology"], dtype=np.float64)
    surface_mask = np.asarray(data.grid["mask"])[SURFACE_CHANNELS].astype(bool)
    area = np.broadcast_to(
        np.cos(np.deg2rad(np.asarray(data.grid["lat"])))[:, None],
        surface_mask.shape[-2:],
    )
    ts_mask = np.asarray(data.ts_mask.cpu()).astype(bool)  # [28, y, x]; T level 0 off.
    profile = [TEMPERATURE_OFFSET + d for d in range(OBSERVED_DEPTHS)] + [
        SALINITY_OFFSET + d for d in range(OBSERVED_DEPTHS)
    ]
    names = [*labels, "persistence", "climatology", "anomaly_persistence"]
    sq_maps = {
        (m, c, lead): np.zeros(surface_mask.shape[-2:])
        for m in names
        for c in CHANNELS
        for lead in MAP_LEADS
    }
    counts = {key: np.zeros(surface_mask.shape[-2:]) for key in sq_maps}
    surface_rows, interior_rows, fields = [], [], {}
    origins = [str(p) for p in pd.period_range(first, last, freq="M")]
    for number, origin in enumerate(origins):
        trajectory = data.trajectory(f"{origin}-01", steps=FORECAST_STEPS, split="test")
        target = host(trajectory["raw_surface"][0])  # [73,2,y,x]
        valid = np.isfinite(target) & surface_mask[None]
        monthly = host(trajectory["monthly_targets"][0])
        matrix = host(trajectory["month_matrix"])
        predictions = {}
        device_trajectory = to_device(trajectory, device)
        for label, (model, _) in models.items():
            predictions[label] = forecast(model, data, device_trajectory).numpy()
        for name, values in baselines(trajectory, climatology).items():
            predictions[name] = values
        for name, prediction in predictions.items():
            surface = prediction[:, SURFACE_CHANNELS] if name in labels else prediction
            error = np.where(valid, surface - np.where(valid, target, 0), 0)
            weight = valid * area
            sse = (error**2 * area).sum(axis=(-2, -1))  # [73, 2]
            total = weight.sum(axis=(-2, -1))
            for step in range(FORECAST_STEPS):
                for c, channel in enumerate(CHANNELS):
                    surface_rows.append(
                        (name, origin, step, channel, sse[step, c], total[step, c])
                    )
            for step in MAP_LEADS:
                for c, channel in enumerate(CHANNELS):
                    sq_maps[(name, channel, step)] += error[step, c] ** 2
                    counts[(name, channel, step)] += valid[step, c]
            if name in labels:
                # Calendar-month means of the forecast, against monthly IAP T/S.
                mean = np.einsum("mt,tcyx->mcyx", matrix, prediction[:, profile])
                good = np.isfinite(monthly) & ts_mask[None]
                diff = np.where(good, mean - np.where(good, monthly, 0), 0)
                sse = (diff**2 * area).sum(axis=(-2, -1))
                total = (good * area).sum(axis=(-2, -1))
                for month in range(len(matrix)):
                    for k in range(1, len(profile)):  # Skip supplied SST (T level 0).
                        variable = "T" if k < OBSERVED_DEPTHS else "S"
                        depth = k % OBSERVED_DEPTHS
                        interior_rows.append(
                            (
                                name,
                                origin,
                                month,
                                variable,
                                depth,
                                sse[month, k],
                                total[month, k],
                            )
                        )
                if number == 0:
                    keep = (
                        [TEMPERATURE_OFFSET + d for d in FIELD_DEPTHS]
                        + [SALINITY_OFFSET + d for d in FIELD_DEPTHS]
                        + SURFACE_CHANNELS
                    )
                    for step in FIELD_LEADS:
                        fields[f"{name}|day{5 * (step + 1)}"] = prediction[
                            step, keep
                        ].astype(np.float32)
                    fields[f"{name}|monthly1"] = mean[1].astype(np.float32)
                    fields[f"{name}|monthly11"] = mean[-1].astype(np.float32)
        if number == 0:
            for step in FIELD_LEADS:
                fields[f"truth|day{5 * (step + 1)}"] = target[step].astype(np.float32)
            fields["truth|monthly1"] = monthly[1].astype(np.float32)
            fields["truth|monthly11"] = monthly[-1].astype(np.float32)
            fields["origin"] = np.array(origin)
            fields["field_depth_levels"] = np.array(FIELD_DEPTHS)
        print(f"{origin} done ({number + 1}/{len(origins)})", flush=True)
    pd.DataFrame(
        surface_rows, columns=["model", "origin", "step", "channel", "sse", "weight"]
    ).to_parquet(output / "surface.parquet")
    pd.DataFrame(
        interior_rows,
        columns=["model", "origin", "month", "variable", "depth", "sse", "weight"],
    ).to_parquet(output / "interior.parquet")
    arrays = {
        f"{m}|{c}|day{MAP_LEADS[s]}": np.sqrt(
            np.divide(
                sq_maps[(m, c, s)],
                counts[(m, c, s)],
                where=counts[(m, c, s)] > 0,
                out=np.full_like(sq_maps[(m, c, s)], np.nan),
            )
        ).astype(np.float32)
        for (m, c, s) in sq_maps
    }
    payload: dict[str, np.ndarray] = {
        **arrays,
        **{f"field|{k}": v for k, v in fields.items()},
        "lat": np.asarray(data.grid["lat"]),
        "lon": np.asarray(data.grid["lon"]),
        "model_depth_count": np.array(MODEL_DEPTHS),
    }
    np.savez_compressed(output / "maps.npz", **payload)  # type: ignore[arg-type]
    print("wrote", output, flush=True)


if __name__ == "__main__":
    main()
