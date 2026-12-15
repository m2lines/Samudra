# SPDX-FileCopyrightText: 2026 Samudra Authors
# SPDX-License-Identifier: Apache-2.0
"""What about LLC4320 makes long rollouts better? Diagnostics beyond RMSE.

Rolls each checkpoint 30 days from the validation origins rollout_eval.py scores
(the same cohort and loaders) and records, for every day:

* drift: per channel, the area-weighted mean, RMS and largest absolute value of
  the normalized prediction. Shows which fields leave their range first, for
  observation origins too, where the interior is the model's own inference.
* roughness: per channel, the area-weighted mean square of the prediction minus
  its 3x3 wet-neighbour mean. Grid-scale noise that builds before a blow-up.
* perturbation growth: the same rollout from the initialized state plus white
  noise of ``--noise`` times each channel's typical six-hour change q (after
  Lehmann et al. and #1068). Per channel, RMS(perturbed - clean) divided by the
  RMS of the initial noise; below 1 means the model damps it.
* error maps: per cell, sums over origins of squared error in physical units,
  for observed SST and SSH (observation origins) and for a subset of LLC channels
  (LLC origins), at a few leads, with counts.
* fields: for the first ``--save-origins`` origins of each source, the daily
  predicted surface and the full predicted and true state at the map leads.

Run inside the #1037 container (attribution.sbatch); ``--shard i/n`` splits
origins across processes as in rollout_eval.py.
"""

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "llc-obs-spike-diagnosis"))
from rollout_eval import HISTORY, STEPS_PER_DAY, Window, averaged_model, load, origins  # noqa: E402

from samudra.observations.config import ObservationTrainConfig  # noqa: E402
from samudra.observations.snapshot import LLC_STATE_NAMES  # noqa: E402
from samudra.observations.snapshot_data import SURFACE, SnapshotSources  # noqa: E402
from samudra.observations.training import digest  # noqa: E402
from samudra.utils.device import autocast  # noqa: E402

MAP_DAYS = {"obs": (1, 7, 14, 30), "llc": (1, 7, 30)}
LLC_MAP_CHANNELS = [
    LLC_STATE_NAMES.index(f"{v}_{k}")
    for v in ("uo", "vo", "thetao", "so")
    for k in (0, 10, 20, 30, 40)
] + [LLC_STATE_NAMES.index("zos")]


@torch.no_grad()
def rollout(model, sample, task, steps, device, noise=None):
    """rollout_eval.rollout, optionally adding ``noise`` to the initialized states."""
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
        if states.ndim != 5 or states.shape[2] != len(LLC_STATE_NAMES):
            raise ValueError(
                f"Unexpected initialized state shape {tuple(states.shape)}"
            )
        if noise is not None:
            states = states + (noise * mask).to(states.dtype)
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
            yield k + 1, prediction[0, 0].float()


def weighted(values: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    """Area-weighted mean over the last two axes, per channel."""
    return (values * weights).sum((-2, -1)) / weights.sum((-2, -1))


def roughness(
    x: torch.Tensor, mask: torch.Tensor, weights: torch.Tensor
) -> torch.Tensor:
    """Mean square of x minus its 3x3 wet-neighbour mean, per channel."""
    m = mask.float()[None]
    total = F.avg_pool2d((x * mask)[None], 3, stride=1, padding=1)
    count = F.avg_pool2d(m, 3, stride=1, padding=1).clamp_min(1e-6)
    return weighted((x - (total / count)[0]).square(), weights)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument(
        "--checkpoint", action="append", required=True, metavar="LABEL=PATH"
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--noise-scale", type=Path, required=True, help="increment_rms .npz"
    )
    parser.add_argument(
        "--noise", type=float, default=1.0, help="Noise RMS in units of q"
    )
    parser.add_argument("--days", type=int, default=30)
    parser.add_argument("--obs-origins", type=int, default=60)
    parser.add_argument("--llc-origins", type=int, default=24)
    parser.add_argument("--save-origins", type=int, default=2)
    parser.add_argument("--shard", default="0/1")
    args = parser.parse_args()
    rank, size = map(int, args.shard.split("/"))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = ObservationTrainConfig.model_validate(yaml.safe_load(args.config.read_text()))
    sources = SnapshotSources(cfg, device)
    preparation = digest(sources.root / "COMPLETE.json")
    models, identities = {}, {}
    for item in args.checkpoint:
        label, path = item.split("=", 1)
        if label in models:
            raise ValueError(f"Checkpoint label {label!r} is repeated")
        models[label], identities[label] = averaged_model(
            cfg, Path(path), preparation, sources.obs.increment_scale
        )
        models[label].to(device)
    q = sources.obs.load_increment_scale(args.noise_scale).to(device)
    window = Window(args.days * STEPS_PER_DAY)
    daily = list(range(STEPS_PER_DAY, window.forecast_steps + 1, STEPS_PER_DAY))
    count = {"obs": args.obs_origins, "llc": args.llc_origins}
    chosen = {s: origins(sources, s, window, count[s]) for s in ("obs", "llc")}
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "fields").mkdir(exist_ok=True)
    part = f"part-{rank:02d}-of-{size:02d}"
    std = torch.as_tensor(sources.obs.grid["std"], device=device, dtype=torch.float32)
    mask = sources.obs.mask.to(device)
    weights = sources.obs.area.to(device) * mask
    surface = list(SURFACE)
    rows = []
    maps = {}
    started = time.perf_counter()
    for source in ("obs", "llc"):
        task = "observation" if source == "obs" else "llc"
        map_days = [d for d in MAP_DAYS[source] if d <= args.days]
        # LLC truth is read only at the map leads; observations come whole.
        scored = [STEPS_PER_DAY * d for d in map_days] if source == "llc" else []
        for position in range(rank, len(chosen[source]), size):
            origin = int(chosen[source][position])
            t0 = time.perf_counter()
            stamp = sources.times[origin]
            label_time = str(pd.Timestamp(stamp))
            sample = load(sources, source, origin, window, scored)
            sample = {
                k: (v.to(device) if isinstance(v, torch.Tensor) else v)
                for k, v in sample.items()
            }
            generator = torch.Generator(device="cpu").manual_seed(1009 + origin)
            noise = (
                torch.randn((1, 1, *mask.shape), generator=generator).to(device)
                * args.noise
                * q[None, None, :, None, None]
            )
            noise_rms = weighted((noise[0, 0] * mask).square(), weights).sqrt()
            save = position < args.save_origins
            truth_days = {}
            for label, model in models.items():
                surface_days, state_days = [], {}
                # One rollout at a time: each holds its own autocast context.
                clean_days = {
                    step: prediction
                    for step, prediction in rollout(
                        model, sample, task, window.forecast_steps, device
                    )
                    if step in daily
                }
                other_days = {
                    step: prediction
                    for step, prediction in rollout(
                        model, sample, task, window.forecast_steps, device, noise
                    )
                    if step in daily
                }
                for step in daily:
                    clean, other = clean_days[step], other_days[step]
                    day = step // STEPS_PER_DAY
                    x = torch.where(mask, clean, 0)
                    mean = weighted(x, weights)
                    rms = weighted(x.square(), weights).sqrt()
                    largest = x.abs().amax((-2, -1))
                    rough = roughness(x, mask, weights)
                    gap = weighted(
                        torch.where(mask, other - clean, 0).square(), weights
                    ).sqrt()
                    growth = gap / noise_rms
                    stacked = (
                        torch.stack((mean, rms, largest, rough, growth))
                        .double()
                        .cpu()
                        .numpy()
                    )
                    for j, name in enumerate(LLC_STATE_NAMES):
                        rows.append(
                            (source, label, label_time, day, name, *stacked[:, j])
                        )
                    if day in map_days:
                        key = (label, source, day)
                        if source == "obs":
                            target = sample["surface"][0, HISTORY - 1 + step]
                            valid = (
                                sample["validity"][0, HISTORY - 1 + step].bool()
                                & sample["validity"][0, HISTORY - 1].bool()
                            )
                            error = torch.where(
                                valid,
                                (x[surface] - target) * std[surface, None, None],
                                0,
                            )
                            hits = valid.float()
                        else:
                            target = sample["truth"][step][LLC_MAP_CHANNELS]
                            error = torch.where(
                                mask[LLC_MAP_CHANNELS],
                                (x[LLC_MAP_CHANNELS] - target)
                                * std[LLC_MAP_CHANNELS, None, None],
                                0,
                            )
                            hits = mask[LLC_MAP_CHANNELS].float()
                            truth_days[day] = sample["truth"][step]
                        if key not in maps:
                            maps[key] = [
                                torch.zeros_like(error),
                                torch.zeros_like(hits),
                            ]
                        maps[key][0] += error.square()
                        maps[key][1] += hits
                        if save:
                            state_days[day] = x.half().cpu().numpy()
                    if save:
                        surface_days.append(
                            (
                                x[surface] * std[surface, None, None]
                                + torch.as_tensor(
                                    sources.obs.grid["mean"][surface], device=device
                                )[:, None, None]
                            )
                            .cpu()
                            .numpy()
                        )
                if save:
                    np.savez_compressed(
                        args.output
                        / "fields"
                        / f"{source}-{label_time[:10]}-{label}.npz",
                        surface_physical=np.stack(surface_days),
                        state_days=np.array(sorted(state_days)),
                        state_normalized=np.stack(
                            [state_days[d] for d in sorted(state_days)]
                        ),
                    )
            if save:
                truth = {}
                if source == "obs":
                    truth["surface_normalized"] = (
                        sample["surface"][0, HISTORY - 1 :].cpu().numpy()
                    )
                    truth["validity"] = (
                        sample["validity"][0, HISTORY - 1 :].cpu().numpy()
                    )
                else:
                    truth["state_days"] = np.array(sorted(truth_days))
                    truth["state_normalized"] = np.stack(
                        [truth_days[d].half().cpu().numpy() for d in sorted(truth_days)]
                    )
                np.savez_compressed(
                    args.output / "fields" / f"{source}-{label_time[:10]}-truth.npz",
                    **truth,
                )
            print(
                f"{source} {label_time}: {time.perf_counter() - t0:.1f} s", flush=True
            )
    columns = [
        "source",
        "estimate",
        "origin",
        "day",
        "channel",
        "mean",
        "rms",
        "max_abs",
        "roughness",
        "noise_growth",
    ]
    pd.DataFrame(rows, columns=columns).to_parquet(
        args.output / f"daily-{part}.parquet"
    )
    np.savez_compressed(
        args.output / f"maps-{part}.npz",
        **{
            f"{label}|{source}|{day}|{kind}": value.cpu().numpy()
            for (label, source, day), pair in maps.items()
            for kind, value in zip(("sq_error_sum", "count"), pair)
        },
        llc_map_channels=np.array([LLC_STATE_NAMES[c] for c in LLC_MAP_CHANNELS]),
    )
    identity = dict(
        config=str(args.config),
        preparation_sha256=preparation,
        checkpoints=identities,
        noise=dict(
            scale=str(args.noise_scale),
            sha256=digest(args.noise_scale),
            q_units=args.noise,
        ),
        origins={
            s: [str(pd.Timestamp(sources.times[int(o)])) for o in chosen[s]]
            for s in chosen
        },
        shard=args.shard,
        seconds=time.perf_counter() - started,
        code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    )
    (args.output / f"manifest-{part}.json").write_text(json.dumps(identity, indent=1))


if __name__ == "__main__":
    main()
