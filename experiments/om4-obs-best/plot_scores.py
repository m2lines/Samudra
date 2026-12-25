# SPDX-FileCopyrightText: 2026 Samudra Authors
# SPDX-License-Identifier: Apache-2.0
"""Figures and a JSON summary from score_obs.py outputs.

Usage: python plot_scores.py <score_dir[,score_dir...]> <figure_dir> <label=display name>...
Score directories (e.g. one scoring job per model, all over the same origins)
are merged; their identical baseline rows are kept once. The listed labels, in
order, are the models drawn; baselines are added.
"""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BASELINES = {
    "persistence": "Persistence",
    "anomaly_persistence": "Anomaly persistence",
    "climatology": "Climatology",
}
COLORS = ["#2a6fdb", "#e07b39", "#3aa17e", "#9c5bd1", "#c43c5c", "#6b7a8f"]
LEADS = [30, 90, 180, 365]
LEVEL_DEPTHS = [2.5, 10, 22.5, 40, 65, 105, 165, 250, 375, 550, 775, 1050, 1400, 1850]
UNITS = {"sst": ("SST", "°C", 1.0), "ssh": ("SSH", "cm", 100.0)}


def per_origin_rmse(surface: pd.DataFrame) -> pd.DataFrame:
    frame = surface.assign(rmse=np.sqrt(surface.sse / surface.weight))
    frame["day"] = 5 * (frame.step + 1)
    return frame


def merged(directories: list[Path]):
    surface = pd.concat([pd.read_parquet(d / "surface.parquet") for d in directories])
    interior = pd.concat([pd.read_parquet(d / "interior.parquet") for d in directories])
    keys = ["model", "origin", "step", "channel"]
    surface = surface.drop_duplicates(keys)
    if surface.groupby(["model", "channel"]).size().nunique() != 1:
        raise ValueError("Score directories cover different origins")
    maps: dict[str, np.ndarray] = {}
    for directory in directories:
        with np.load(directory / "maps.npz") as part:
            for key in part.files:
                maps.setdefault(key, part[key])
    return surface, interior, maps


def main() -> None:
    directories = [Path(d) for d in sys.argv[1].split(",")]
    figures = Path(sys.argv[2])
    figures.mkdir(parents=True, exist_ok=True)
    models = dict(arg.split("=", 1) for arg in sys.argv[3:])
    surface, interior, maps = merged(directories)
    surface = per_origin_rmse(surface)
    summary: dict = {"origins": int(surface.origin.nunique())}

    # Skill curves: mean over origins of each origin's area-weighted RMSE.
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6), constrained_layout=True)
    for ax, (channel, (title, unit, scale)) in zip(axes, UNITS.items(), strict=True):
        curves = (
            surface[surface.channel == channel]
            .groupby(["model", "day"])
            .rmse.mean()
            .mul(scale)
            .unstack(0)
        )
        for color, (label, name) in zip(COLORS, models.items(), strict=False):
            ax.plot(curves.index, curves[label], color=color, lw=2, label=name)
        for style, (label, name) in zip(
            ["--", "-.", ":"], BASELINES.items(), strict=True
        ):
            ax.plot(
                curves.index, curves[label], color="0.35", ls=style, lw=1.4, label=name
            )
        ax.set(
            title=f"{title} error on held-out start dates",
            xlabel="Lead (days)",
            ylabel=f"RMSE ({unit})",
            xlim=(0, 365),
        )
        ax.grid(alpha=0.3)
        summary[channel] = {
            label: {str(d): round(float(curves.loc[d, label]), 3) for d in LEADS}
            for label in [*models, *BASELINES]
        }
    axes[0].legend(frameon=False, fontsize=9)
    fig.savefig(figures / "skill-curves.png", dpi=160)
    plt.close(fig)

    # Paired win shares at fixed leads.
    wins = {}
    labels = list(models)
    for channel in UNITS:
        table = surface[surface.channel == channel].pivot_table(
            index=["origin", "day"], columns="model", values="rmse"
        )
        rows = {}
        pairs = [(a, b) for a in labels for b in [*labels, *BASELINES] if a != b]
        for a, b in pairs:
            rows[f"{a} beats {b}"] = {
                str(d): round(
                    float(
                        (
                            table.xs(d, level="day")[a] < table.xs(d, level="day")[b]
                        ).mean()
                    ),
                    2,
                )
                for d in LEADS
            }
        wins[channel] = rows
    summary["win_share"] = wins

    # Interior against IAP: depth-mean RMSE by forecast month, and by depth.
    interior = interior.assign(rmse=np.sqrt(interior.sse / interior.weight))
    fig, axes = plt.subplots(1, 4, figsize=(15, 4.4), constrained_layout=True)
    summary["interior"] = {}
    for i, (variable, unit) in enumerate([("T", "°C"), ("S", "psu")]):
        part = interior[interior.variable == variable]
        by_month = part.groupby(["model", "month"]).rmse.mean().unstack(0)
        by_depth = part.groupby(["model", "depth"]).rmse.mean().unstack(0)
        for color, (label, name) in zip(COLORS, models.items(), strict=False):
            axes[2 * i].plot(
                by_month.index + 1, by_month[label], color=color, lw=2, label=name
            )
            depths = [LEVEL_DEPTHS[d] for d in by_depth.index]
            axes[2 * i + 1].plot(by_depth[label], depths, color=color, lw=2, label=name)
        axes[2 * i].set(
            title=f"{variable} vs IAP, mean over depths",
            xlabel="Forecast month",
            ylabel=f"RMSE ({unit})",
        )
        axes[2 * i + 1].set(
            title=f"{variable} vs IAP, mean over months",
            xlabel=f"RMSE ({unit})",
            ylabel="Depth (m)",
        )
        axes[2 * i + 1].invert_yaxis()
        axes[2 * i + 1].set_yscale("symlog", linthresh=50)
        summary["interior"][variable] = {
            label: {
                "month1": round(float(by_month[label].iloc[0]), 3),
                "month12": round(float(by_month[label].iloc[-1]), 3),
            }
            for label in models
        }
        for ax in axes[2 * i : 2 * i + 2]:
            ax.grid(alpha=0.3)
    axes[0].legend(frameon=False, fontsize=9)
    fig.savefig(figures / "interior-iap.png", dpi=160)
    plt.close(fig)

    # Error maps at days 30 and 365.
    lon, lat = maps["lon"], maps["lat"]
    for channel, (title, unit, scale) in UNITS.items():
        fig, axes = plt.subplots(
            2,
            len(models),
            figsize=(5.2 * len(models), 5.6),
            constrained_layout=True,
            squeeze=False,
        )
        vmax = 2.0 if channel == "sst" else 15.0
        for col, (label, name) in enumerate(models.items()):
            for row, day in enumerate((30, 365)):
                ax = axes[row, col]
                image = ax.pcolormesh(
                    lon,
                    lat,
                    maps[f"{label}|{channel}|day{day}"] * scale,
                    cmap="magma",
                    vmin=0,
                    vmax=vmax,
                    shading="auto",
                )
                ax.set_title(f"{name}, day {day}", fontsize=10)
                ax.set_xticks([]), ax.set_yticks([])
        fig.colorbar(image, ax=axes, shrink=0.8, label=f"{title} RMSE ({unit})")
        fig.savefig(figures / f"error-maps-{channel}.png", dpi=150)
        plt.close(fig)

    # Interior fields for the first origin: monthly T at model levels vs IAP.
    keys = [k for k in maps if k.startswith("field|")]
    if keys:
        origin = str(maps["field|origin"])
        levels = [5, 9, 12]  # Profile indices: 105, 550, 1400 m.
        for month_key, month_name in (
            ("monthly1", "month 2"),
            ("monthly11", "month 12"),
        ):
            rows = ["truth", *models]
            fig, axes = plt.subplots(
                len(rows),
                len(levels),
                figsize=(4.6 * len(levels), 2.6 * len(rows)),
                constrained_layout=True,
                squeeze=False,
            )
            truth = maps[f"field|truth|{month_key}"]
            for c, level in enumerate(levels):
                values = truth[level]
                lo, hi = np.nanpercentile(values, [2, 98])
                for r, label in enumerate(rows):
                    field = maps[f"field|{label}|{month_key}"][level]
                    if label != "truth":
                        field = np.where(np.isfinite(values), field, np.nan)
                    ax = axes[r, c]
                    image = ax.pcolormesh(
                        lon,
                        lat,
                        field,
                        cmap="RdYlBu_r",
                        vmin=lo,
                        vmax=hi,
                        shading="auto",
                    )
                    name = "IAP" if label == "truth" else models[label]
                    ax.set_title(f"{name}: T at {LEVEL_DEPTHS[level]:g} m", fontsize=9)
                    ax.set_xticks([]), ax.set_yticks([])
                fig.colorbar(image, ax=axes[:, c], shrink=0.6, label="°C")
            fig.suptitle(
                f"Monthly-mean temperature, forecast from {origin}, {month_name}"
            )
            fig.savefig(figures / f"interior-maps-{month_key}.png", dpi=140)
            plt.close(fig)
    (figures / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps({k: summary[k] for k in ("origins", "sst", "ssh")}, indent=1))


if __name__ == "__main__":
    main()
