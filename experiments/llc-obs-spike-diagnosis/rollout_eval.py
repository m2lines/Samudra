# SPDX-FileCopyrightText: 2026 Samudra Authors
# SPDX-License-Identifier: Apache-2.0
"""Thirty-day rollouts of saved checkpoints, scored daily against observations and LLC.

Training rolls the six-hour model forward 12 steps (72 h) and validation scores
those 72 h from eight origins. This rolls each checkpoint forward 120 steps
(30 days) from many validation origins and records, for every day:

* OBS: SST and SSH against the daily observation analyses, with the same
  footprint and area weights as in-training validation. Baselines are persistence
  of the observed day-0 field, the observed day-of-year climatology of the
  training years (+-7 days), and persisted anomaly (climatology at the target day
  plus the day-0 anomaly).
* LLC: all 205 fields against the LLC truth. Baselines are persistence of the
  true initial state (fair only at the surface; the model never sees the initial
  subsurface), the training-year mean and the same season one year earlier, as
  in ``fair_llc_baselines.py`` but centred on each target day.
* Stability: the largest absolute normalized prediction and the area-mean
  predicted SST and SSH (physical units) each day.

Weights are each checkpoint's EMA, which in-training validation uses. Origins are
evenly spaced over the validation origins that have 30 days of truth. Scores are
per-origin, per-channel MSE; aggregate across origins before taking a square root.

``--check`` instead reproduces in-training validation: 72 h rollouts from the
logged eight-origin cohort must match each checkpoint's logged per-channel MSE.

Run inside the #1037 container (rollout_eval.sbatch); ``--shard i/n`` splits
origins across processes, each writing its own part files.
"""

import argparse
import csv
import gzip
import hashlib
import json
import time
from copy import copy
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

from samudra.observations.archive import context_planes
from samudra.observations.config import ObservationTrainConfig
from samudra.observations.model_data import normalize_physical_fields
from samudra.observations.snapshot import LLC_STATE_NAMES, eligible_origins
from samudra.observations.snapshot_data import SURFACE, SnapshotSources
from samudra.observations.training import digest
from samudra.utils.data import CanonicalReadRequest
from samudra.utils.device import autocast
from samudra.utils.ema import EMATracker

HISTORY = 29
STEPS_PER_DAY = 4
COMPARED = ("model", "data", "snapshot")  # Must match between checkpoint and config.
BASELINES = (
    "persistence",
    "climatology",
    "anomaly_persistence",
    "annual_mean",
    "same_season_last_year",
)


@dataclass(frozen=True)
class Window:
    """Duck type of SnapshotTaskConfig for a longer forecast window."""

    forecast_steps: int
    step_hours: int = 6
    history_steps: int = HISTORY

    def offsets(self) -> np.ndarray:
        return np.arange(
            1 - self.history_steps, self.forecast_steps + 1
        ) * np.timedelta64(self.step_hours, "h")


def evenly(candidates: np.ndarray, count: int) -> np.ndarray:
    """The selection SnapshotSources.validate uses."""
    return candidates[np.unique(np.linspace(0, len(candidates) - 1, count, dtype=int))]


def origins(
    sources: SnapshotSources, source: str, window: Window, count: int
) -> np.ndarray:
    start, end = map(np.datetime64, sources.proof["splits"][source]["validation"])
    candidates = eligible_origins(
        sources.times,
        start + np.timedelta64(6, "h"),
        end,
        window,
        observation=source == "obs",
    )
    if len(candidates) < count:
        raise ValueError(f"Only {len(candidates)} {source} origins fit {window}")
    return evenly(candidates, count)


def load(
    sources: SnapshotSources, source: str, origin: int, window: Window, scored: list
) -> dict:
    """SnapshotSources.load for a longer window; LLC truth is read only where scored."""
    view = copy(sources)
    view.task = window
    if source == "obs":
        return SnapshotSources.load(view, "obs", origin)
    times = sources.times[origin] + window.offsets()
    indices = sources.llc_times.get_indexer(times)
    if (indices < 0).any():
        raise ValueError("Missing native LLC snapshot timestamp")
    grid = sources.obs.grid
    surface = sources.reader.read(CanonicalReadRequest(indices, ("thetao_0", "zos")))
    validity = np.isfinite(surface) & grid["wet_area"][list(SURFACE)].astype(bool)
    surface = np.where(
        validity,
        (surface - grid["mean"][list(SURFACE), None, None])
        / grid["std"][list(SURFACE), None, None],
        0,
    )
    forcing = []
    for stamp in pd.DatetimeIndex(times):
        begin = stamp - pd.Timedelta(hours=6)
        forcing.append(
            sources.shard(f"era5/{begin.year}/{begin:%Y-%m-%d}.npz", "era5")[
                begin.hour // 6
            ]
        )
    atmosphere = np.stack(forcing)
    if not np.isfinite(atmosphere).all():
        raise ValueError("Nonfinite prepared ERA5 forcing")
    stats = sources.obs.stats
    atmosphere = (atmosphere - stats["atmosphere_mean"][None, :, None, None]) / stats[
        "atmosphere_std"
    ][None, :, None, None]
    wanted = [HISTORY - 2, HISTORY - 1] + [HISTORY - 1 + step for step in scored]
    fields = normalize_physical_fields(
        sources.reader.read(CanonicalReadRequest(indices[wanted], LLC_STATE_NAMES)),
        grid["wet_area"] > 0,
        grid["mean"],
        grid["std"],
    )
    tensor = sources.obs.tensor
    return dict(
        surface=tensor(surface)[None],
        validity=torch.as_tensor(validity, device=sources.obs.device)[None],
        atmosphere=tensor(atmosphere)[None],
        contexts=tensor(context_planes(grid["lat"], grid["lon"], times))[None],
        mask=sources.obs.mask,
        initial_fields=tensor(fields[:2])[None],
        truth={step: tensor(fields[2 + i]) for i, step in enumerate(scored)},
    )


def averaged_model(
    cfg: ObservationTrainConfig,
    path: Path,
    preparation: str,
    scale: torch.Tensor | None,
):
    # Trusted, locally produced checkpoints (they hold optimizer and RNG objects).
    saved = torch.load(path, map_location="cpu", weights_only=False)
    manifest = saved["manifest"]
    if manifest["preparation_sha256"] != preparation:
        raise ValueError(f"{path} was trained on a different snapshot preparation")
    for key in COMPARED:
        # Read the stored section through today's schema, so a field added after
        # the checkpoint compares at its default (each new field's default keeps
        # the older behaviour). Removed or changed fields still fail.
        ours = getattr(cfg, key)
        theirs = type(ours).model_validate(manifest["config"][key])
        if theirs.model_dump(mode="json") != ours.model_dump(mode="json"):
            raise ValueError(f"{path}: config {key} differs from --config")
    model = cfg.model.build(LLC_STATE_NAMES, scale)
    model.load_state_dict(saved["model"])
    EMATracker.from_state(saved["ema"], model).copy_to(model)
    identity = dict(
        path=str(path),
        sha256=digest(path),
        updates=saved["updates"],
        in_post_training=saved["in_post_training"],
        adam_betas=manifest["config"].get("adam_betas"),
        pretrain_mix=manifest["config"]["pretrain_mix"],
    )
    return model.eval(), identity


@torch.no_grad()
def rollout(model, sample: dict, task: str, steps: int, device: torch.device):
    """Yield (step, prediction[channel, y, x]); the same calls as model.forecast."""
    mask = sample["mask"]
    with autocast(device.type == "cuda", torch.bfloat16):
        states = model.initialize(
            sample["surface"][:, :HISTORY],
            sample["atmosphere"][:, :HISTORY],
            sample["contexts"][:, HISTORY - 1],
            mask,
            sample["validity"][:, :HISTORY],
            task,
        )
        for k in range(steps):
            frames = slice(HISTORY + k, HISTORY + k + 1)
            prediction, states = model.continue_forecast(
                states,
                sample["atmosphere"][:, frames],
                sample["contexts"][:, frames],
                mask,
                start_lead=k + 1,
                task=task,
            )
            yield k + 1, prediction[0, 0]


def channel_mse(estimate, target, valid, area) -> torch.Tensor:
    """Per-channel area-weighted MSE over ``valid``; NaN if the estimate is nonfinite."""
    weights = area * valid
    denominator = weights.sum((-2, -1))
    if (denominator <= 0).any():
        raise ValueError("A scored channel has no valid cells")
    error = torch.where(valid, estimate - target, 0).float().square()
    return (error * weights).sum((-2, -1)) / denominator


class ObservedClimatology:
    """Day-of-year mean of the training-split daily SST/SSH analyses, +-7 days."""

    HALF_WIDTH = 7  # Days either side of the target's day of year.

    def __init__(self, sources: SnapshotSources) -> None:
        start, end = map(np.datetime64, sources.proof["splits"]["obs"]["train"])
        excluded = [tuple(map(np.datetime64, p)) for p in sources.proof["excluded"]]
        shape = (366, 2, *sources.obs.mask.shape[-2:])
        total, count = np.zeros(shape), np.zeros(shape)
        days = set()
        for relative in sources.proof["surface_shards"]:
            product, _, name = relative.split("/")
            day = np.datetime64(name.removesuffix(".npz"))
            if not start <= day < end or any(a <= day < b for a, b in excluded):
                continue
            values = sources.shard(relative, product)[0]
            j = ("sst", "adt").index(product)
            doy = pd.Timestamp(day).dayofyear - 1
            finite = np.isfinite(values)
            total[doy, j] += np.where(finite, values, 0)
            count[doy, j] += finite
            days.add(day)
        if not days:
            raise ValueError("No training-split observation days")
        window = np.arange(-self.HALF_WIDTH, self.HALF_WIDTH + 1)
        total = sum(np.roll(total, -w, axis=0) for w in window)
        count = sum(np.roll(count, -w, axis=0) for w in window)
        with np.errstate(invalid="ignore", divide="ignore"):
            physical = np.where(count > 0, total / count, np.nan)
        grid = sources.obs.grid
        normalized = (physical - grid["mean"][list(SURFACE), None, None]) / grid["std"][
            list(SURFACE), None, None
        ]
        self.values = sources.obs.tensor(normalized)
        self.years = sorted({str(d.astype("datetime64[Y]")) for d in days})
        self.days = len(days)

    def at(self, stamp: np.datetime64) -> torch.Tensor:
        return self.values[pd.Timestamp(stamp).dayofyear - 1]


class LLCMeans:
    """Training-year mean and same-season-last-year means of LLC states."""

    LAG = np.timedelta64(366, "D")  # The same calendar date; 2012 is a leap year.
    HALF_WIDTH = np.timedelta64(15, "D")
    # Sampling cadences (hours) that cycle through tidal and diurnal phases of hourly LLC.
    ANNUAL_HOURS, SEASON_HOURS = 49, 25

    def __init__(self, sources: SnapshotSources, targets: list) -> None:
        self.sources = sources
        self.start, self.end = map(
            np.datetime64, sources.proof["splits"]["llc"]["train"]
        )
        self.annual = self.mean(self.start, self.end, self.ANNUAL_HOURS)
        lo = min(targets) - self.LAG - self.HALF_WIDTH
        hi = max(targets) - self.LAG + self.HALF_WIDTH
        wanted = np.arange(
            max(lo, self.start),
            min(hi, self.end),
            np.timedelta64(self.SEASON_HOURS, "h"),
        )
        indices = sources.llc_times.get_indexer(wanted)
        keep = indices >= 0
        self.times = wanted[keep]
        self.states = [self.state(int(i)) for i in indices[keep]]
        self.cache: dict = {}

    def state(self, index: int) -> np.ndarray:
        grid = self.sources.obs.grid
        values = self.sources.reader.read(
            CanonicalReadRequest(np.array([index]), LLC_STATE_NAMES)
        )
        return normalize_physical_fields(
            values, grid["wet_area"] > 0, grid["mean"], grid["std"]
        )[0]

    def mean(self, start, end, hours: int) -> torch.Tensor:
        wanted = np.arange(start, end, np.timedelta64(hours, "h"))
        indices = self.sources.llc_times.get_indexer(wanted)
        indices = indices[indices >= 0]
        if len(indices) < 10:
            raise ValueError(f"Too few LLC states in [{start}, {end})")
        total = sum(self.state(int(i)).astype(np.float64) for i in indices)
        return self.sources.obs.tensor(total / len(indices))

    def same_season(self, target: np.datetime64) -> torch.Tensor:
        """Mean within 15 days of the target's calendar date one year earlier."""
        day = np.datetime64(target, "D")
        if day not in self.cache:
            center = day - self.LAG
            lo = max(center - self.HALF_WIDTH, self.start)
            hi = min(center + self.HALF_WIDTH, self.end)
            chosen = [s for t, s in zip(self.times, self.states) if lo <= t < hi]
            if len(chosen) < 10:
                raise ValueError(f"Too few LLC states near {center}")
            total = sum(s.astype(np.float64) for s in chosen)
            self.cache[day] = self.sources.obs.tensor(total / len(chosen))
        return self.cache[day]


class Rows:
    COLUMNS = (
        "source",
        "estimate",
        "origin",
        "lead_hours",
        "channel",
        "mse_normalized",
        "mse_physical",
    )

    def __init__(self, path: Path, std: np.ndarray) -> None:
        self.stream = gzip.open(path, "wt", newline="")
        self.writer = csv.writer(self.stream)
        self.writer.writerow(self.COLUMNS)
        self.std = std

    def add(self, source, estimate, origin, lead_hours, channels, mse) -> None:
        values = mse.double().cpu().numpy()
        for j, channel in enumerate(channels):
            physical = values[j] * self.std[channel] ** 2
            self.writer.writerow(
                (
                    source,
                    estimate,
                    origin,
                    lead_hours,
                    LLC_STATE_NAMES[channel],
                    repr(float(values[j])),
                    repr(float(physical)),
                )
            )

    def close(self) -> None:
        self.stream.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument(
        "--checkpoint", action="append", required=True, metavar="LABEL=PATH"
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--days", type=int, default=30)
    parser.add_argument("--obs-origins", type=int, default=60)
    parser.add_argument("--llc-origins", type=int, default=24)
    parser.add_argument("--shard", default="0/1")
    parser.add_argument(
        "--check",
        action="append",
        default=[],
        metavar="LABEL=METRICS_JSONL",
        help="Reproduce logged 72 h validation for these checkpoints instead.",
    )
    args = parser.parse_args()
    rank, size = map(int, args.shard.split("/"))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = ObservationTrainConfig.model_validate(yaml.safe_load(args.config.read_text()))
    sources = SnapshotSources(cfg, device)
    preparation = digest(sources.root / "COMPLETE.json")
    models, identities = {}, {}
    for item in args.checkpoint:
        label, path = item.split("=", 1)
        if label in BASELINES or label in models:
            raise ValueError(f"Checkpoint label {label!r} is taken")
        models[label], identities[label] = averaged_model(
            cfg, Path(path), preparation, sources.obs.increment_scale
        )
        models[label].to(device)
    checking = dict(item.split("=", 1) for item in args.check)
    if set(checking) - set(models):
        raise ValueError("--check names a label without a checkpoint")
    if checking and size != 1:
        raise ValueError("--check compares means over the whole cohort; use one shard")
    days = 3 if checking else args.days
    window = Window(days * STEPS_PER_DAY)
    scored = list(range(STEPS_PER_DAY, window.forecast_steps + 1, STEPS_PER_DAY))
    count = {"obs": args.obs_origins, "llc": args.llc_origins}
    if checking:
        # The logged cohort: validation origins with 12 forecast steps.
        chosen = {
            s: evenly(sources.origins[s, "validation"], cfg.validation_examples)
            for s in ("obs", "llc")
        }
    else:
        chosen = {s: origins(sources, s, window, count[s]) for s in ("obs", "llc")}
    mine = {s: chosen[s][rank::size] for s in chosen}
    args.output.mkdir(parents=True, exist_ok=True)
    part = f"part-{rank:02d}-of-{size:02d}"
    std = sources.obs.grid["std"]
    area, mask = sources.obs.area, sources.obs.mask
    started = time.perf_counter()
    climatology = None if checking else ObservedClimatology(sources)
    llc_targets = [
        sources.times[int(o)] + np.timedelta64(6 * s, "h")
        for o in mine["llc"]
        for s in scored
    ]
    llc_means = None if checking or not llc_targets else LLCMeans(sources, llc_targets)
    print(f"baselines ready in {time.perf_counter() - started:.0f} s", flush=True)
    rows = Rows(args.output / f"scores-{part}.csv.gz", std)
    diagnostics = []
    surface = list(SURFACE)
    surface_area = area[surface]
    for source in ("obs", "llc"):
        task = "observation" if source == "obs" else "llc"
        channels = surface if source == "obs" else list(range(len(LLC_STATE_NAMES)))
        for origin in mine[source]:
            t0 = time.perf_counter()
            stamp = sources.times[int(origin)]
            label_time = str(pd.Timestamp(stamp))
            sample = load(sources, source, int(origin), window, scored)
            sample = {
                k: (v.to(device) if isinstance(v, torch.Tensor) else v)
                for k, v in sample.items()
            }
            baselines = {}
            if source == "obs":
                day0 = sample["surface"][0, HISTORY - 1]
                day0_valid = sample["validity"][0, HISTORY - 1].bool()
                for step in scored:
                    target = sample["surface"][0, HISTORY - 1 + step]
                    valid = (
                        sample["validity"][0, HISTORY - 1 + step].bool() & day0_valid
                    )
                    estimates = {"persistence": day0}
                    if climatology is not None:
                        when = stamp + np.timedelta64(6 * step, "h")
                        clim, clim0 = climatology.at(when), climatology.at(stamp)
                        valid &= torch.isfinite(clim) & torch.isfinite(clim0)
                        estimates["climatology"] = clim
                        estimates["anomaly_persistence"] = clim + day0 - clim0
                    baselines[step] = (target, valid, estimates)
            else:
                day0 = sample["initial_fields"][0, -1]
                for step in scored:
                    estimates = {"persistence": day0}
                    if llc_means is not None:
                        when = stamp + np.timedelta64(6 * step, "h")
                        estimates["annual_mean"] = llc_means.annual
                        estimates["same_season_last_year"] = llc_means.same_season(when)
                    baselines[step] = (sample["truth"][step], mask, estimates)
            for step, (target, valid, estimates) in baselines.items():
                for method, estimate in estimates.items():
                    mse = channel_mse(estimate, target, valid, area[channels])
                    rows.add(source, method, label_time, step * 6, channels, mse)
            for label, model in models.items():
                first_nonfinite = None
                for step, prediction in rollout(
                    model, sample, task, window.forecast_steps, device
                ):
                    if first_nonfinite is None and not torch.isfinite(prediction).all():
                        first_nonfinite = step
                    if step not in baselines:
                        continue
                    target, valid, _ = baselines[step]
                    mse = channel_mse(
                        prediction[channels], target, valid, area[channels]
                    )
                    rows.add(source, label, label_time, step * 6, channels, mse)
                    physical = prediction[surface].float() * sources.obs.std[
                        0, 0, surface
                    ].to(device) + sources.obs.mean[0, 0, surface].to(device)
                    means = (physical * surface_area).sum((-2, -1)) / surface_area.sum(
                        (-2, -1)
                    )
                    diagnostics.append(
                        dict(
                            source=source,
                            estimate=label,
                            origin=label_time,
                            lead_hours=step * 6,
                            max_abs_normalized=float(prediction.abs().amax()),
                            mean_sst_degC=float(means[0]),
                            mean_ssh_m=float(means[1]),
                            first_nonfinite_step=first_nonfinite,
                        )
                    )
            print(
                f"{source} {label_time}: {time.perf_counter() - t0:.1f} s",
                flush=True,
            )
    rows.close()
    (args.output / f"diagnostics-{part}.json").write_text(json.dumps(diagnostics))
    identity = dict(
        config=str(args.config),
        preparation_sha256=preparation,
        checkpoints=identities,
        days=days,
        scored_lead_hours=[s * 6 for s in scored],
        origins={
            s: [str(pd.Timestamp(sources.times[int(o)])) for o in chosen[s]]
            for s in chosen
        },
        shard=args.shard,
        seconds=time.perf_counter() - started,
        code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    )
    if climatology is not None:
        identity["obs_climatology"] = dict(
            years=climatology.years, days=climatology.days
        )
    if checking:
        identity["check"] = check(
            args.output / f"scores-{part}.csv.gz", checking, identities
        )
    (args.output / f"manifest-{part}.json").write_text(json.dumps(identity, indent=1))
    print(json.dumps(identity.get("check", {}), indent=1))


def check(scores: Path, checking: dict, identities: dict) -> dict:
    """Recomputed origin-mean MSE must match the logged validation of that update."""
    frame = pd.read_csv(scores)
    means = frame.groupby(["source", "estimate", "lead_hours", "channel"])[
        "mse_normalized"
    ].mean()
    report = {}
    for label, metrics in checking.items():
        update = identities[label]["updates"]
        logged = next(
            row
            for row in map(json.loads, Path(metrics).read_text().splitlines())
            if row["updates"] == update
            and "snapshot_val/obs/normalized_rmse/channel_mean" in row
        )
        worst = 0.0
        for (source, estimate, lead, channel), ours in means.items():
            if estimate not in (label, "persistence"):
                continue
            method = "model" if estimate == label else "persistence"
            theirs = logged[
                f"snapshot_val/{source}/{method}/{lead}h/{channel}/mse_normalized"
            ]
            worst = max(worst, abs(ours - theirs) / max(abs(theirs), 1e-8))
        report[label] = dict(updates=update, max_relative_difference=worst)
        if worst > 1e-2:
            raise ValueError(f"{label} does not reproduce logged validation: {worst}")
    return report


if __name__ == "__main__":
    main()
