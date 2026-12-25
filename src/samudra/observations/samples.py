# SPDX-FileCopyrightText: 2026 Samudra Authors
#
# SPDX-License-Identifier: Apache-2.0

"""Observation-fitted state scales, bounded CPU samples, and explicit replay windows."""

import json
from collections.abc import Callable
from copy import copy
from functools import cached_property, lru_cache
from pathlib import Path
from typing import cast

import numpy as np
import torch
import xarray as xr
from numpy.typing import ArrayLike

from samudra.observations.archive import (
    ObservationArchive,
    context_planes,
    validate_normalization_policy,
)
from samudra.observations.constants import (
    HISTORY_STEPS,
    OBSERVED_DEPTHS,
    PROFILE_NAMES,
    STATE_NAMES,
    SURFACE_NAMES,
)
from samudra.observations.sample_types import ObservationSample, RawSample


class Samples:
    def __init__(
        self,
        root: str | Path,
        device: torch.device,
        *,
        daily: str | Path | None = None,
        normalization: str | Path | None = None,
        native_archive: ObservationArchive | None = None,
        increment_rms: str | Path | None = None,
    ) -> None:
        self.root = Path(root)
        self.device = device
        self.native_archive = native_archive
        self.daily = Path(daily) if daily is not None else self.root / "daily"
        self.normalization = (
            Path(normalization) if normalization is not None else self.root
        )
        validate_normalization_policy(
            json.loads((self.normalization / "normalization.json").read_text())
        )
        self.grid = dict(np.load(self.root / "grid.npz"))
        self.stats = dict(np.load(self.normalization / "statistics.npz"))
        self.mask = self.tensor(self.grid["mask"])
        self.area = self.tensor(np.cos(np.deg2rad(self.grid["lat"]))[:, None])
        self.names = self.grid["names"].tolist()
        if self.names != list(STATE_NAMES):
            raise ValueError(
                "Prepared grid must use the canonical observation state layout"
            )
        self.ts_indices = [self.names.index(name) for name in PROFILE_NAMES]
        self.surface_indices = [self.names.index(name) for name in SURFACE_NAMES]
        self.ts_mask = self.mask[self.ts_indices].clone()
        self.ts_mask[0] = 0  # Supplied surface temperature is not interior supervision.
        self.ts_scale = self.tensor(self.stats["interior_std"])[None, :, None, None]
        self.surface_scale = self.tensor(self.stats["surface_std"])[
            None, None, :, None, None
        ]
        for suffix, key in (("means", "mean"), ("stds", "std")):
            with xr.open_zarr(
                self.normalization / f"observation_{suffix}.zarr", chunks=None
            ) as normalization_store:
                self.grid[key] = np.array(
                    [normalization_store[name].item() for name in self.names],
                    dtype=np.float32,
                )
        if (
            self.grid["mean"].shape != (len(STATE_NAMES),)
            or self.grid["std"].shape != (len(STATE_NAMES),)
            or not np.isfinite(self.grid["mean"]).all()
            or not np.isfinite(self.grid["std"]).all()
            or not (self.grid["std"] > 0).all()
        ):
            raise ValueError("Invalid observation normalization artifact")
        self.mean = self.tensor(self.grid["mean"])[None, None, :, None, None]
        self.std = self.tensor(self.grid["std"])[None, None, :, None, None]
        self.increment_scale = (
            None if increment_rms is None else self.load_increment_scale(increment_rms)
        )

    def load_increment_scale(self, path: str | Path) -> torch.Tensor:
        """Each state channel's typical one-step change in normalized units.

        q = tau / sigma: tau from an increment RMS store over wet cells (OM4's,
        from ``make_norm_datasets``), sigma this run's normalization std. OM4
        covers every state channel at the five-day step; observations can't
        measure the five-day change of monthly profiles or velocities.
        """
        with xr.open_zarr(path, chunks=None) as store:
            if store.attrs.get("over") != "wet":
                raise ValueError(
                    f"{path} has over={store.attrs.get('over')!r}; the increment RMS "
                    "must be over wet cells (over='wet')"
                )
            missing = [name for name in self.names if name not in store]
            if missing:
                raise ValueError(f"{path} lacks state channels {missing}")
            tau = np.array([store[name].item() for name in self.names])
        scale = tau / self.grid["std"]
        if not np.isfinite(scale).all() or not (scale > 0).all():
            raise ValueError(f"{path} has a nonpositive or nonfinite increment RMS")
        # On the CPU: the model's buffer follows the model to its device.
        return torch.as_tensor(scale, dtype=torch.float32)

    def tensor(self, array: ArrayLike) -> torch.Tensor:
        return torch.as_tensor(array, dtype=torch.float32, device=self.device)

    def paths(self, split: str) -> list[Path]:
        return sorted((self.root / split).glob("*.npz"))

    @cached_property
    def read_sample(self) -> Callable[[Path], RawSample]:
        # Keep only four CPU months; the full archive never resides on GPU.
        @lru_cache(maxsize=4)
        def read(path: Path) -> RawSample:
            with np.load(path) as saved:
                return cast(RawSample, {k: saved[k] for k in saved.files})

        return read

    def load(self, path: str | Path) -> ObservationSample:
        sample = (
            self.native_archive.sample(Path(path).stem)
            if self.native_archive is not None
            else self.read_sample(Path(path))
        )
        return self.normalize(sample, Path(path).stem)

    def to(self, device: torch.device) -> "Samples":
        """Share immutable metadata, with loss constants on the compute device."""
        result = copy(self)
        result.device = device
        for name in (
            "mask",
            "area",
            "ts_mask",
            "ts_scale",
            "surface_scale",
            "mean",
            "std",
        ):
            setattr(result, name, getattr(self, name).to(device))
        return result

    def normalize(self, sample: RawSample, name: str) -> ObservationSample:
        raw = sample["surface"]
        validity = np.isfinite(raw) & self.grid["mask"][self.surface_indices]
        filled = np.where(validity, raw, 0)
        normalized = (
            filled - self.grid["mean"][self.surface_indices, None, None]
        ) / self.grid["std"][self.surface_indices, None, None]
        normalized = np.where(validity, normalized, 0)
        normalized *= self.grid["mask"][self.surface_indices]
        forcing = (
            sample["atmosphere"] - self.stats["atmosphere_mean"][None, :, None, None]
        ) / self.stats["atmosphere_std"][None, :, None, None]
        if not np.isfinite(normalized).all() or not np.isfinite(forcing).all():
            raise ValueError(f"Nonfinite inputs: {name}")
        interior = sample["interior"].reshape(len(PROFILE_NAMES), *raw.shape[-2:])
        return ObservationSample(
            surface=self.tensor(normalized)[None],
            forcing=self.tensor(forcing)[None],
            contexts=self.tensor(
                context_planes(self.grid["lat"], self.grid["lon"], sample["midpoints"])
            )[None],
            validity=self.tensor(validity)[None],
            month_weights=self.tensor(sample["month_weights"]),
            interior=self.tensor(interior)[None],
            raw_surface=self.tensor(raw[HISTORY_STEPS:])[None],
            raw=sample,
            name=name,
        )

    def trajectory(
        self,
        origin: str,
        *,
        target_month: str | None = None,
        steps: int | None = None,
        split: str = "train",
    ) -> ObservationSample:
        from samudra.observations.archive import ObservationArchive, trajectory

        raw = trajectory(
            self.native_archive or ObservationArchive(self.daily),
            origin,
            target_month=target_month,
            steps=steps,
            split=split,
        )
        result = self.normalize(raw, str(target_month or origin)[:7])
        result.update(
            ObservationSample(
                monthly_targets=self.tensor(
                    raw["monthly_targets"].reshape(
                        len(raw["months"]),
                        len(PROFILE_NAMES),
                        *self.grid["mask"].shape[-2:],
                    )
                )[None],
                month_matrix=self.tensor(raw["month_matrix"]),
                months=raw["months"].tolist(),
                interval_starts=raw["interval_starts"],
                interval_ends=raw["interval_ends"],
                start_lead=raw["start_lead"],
                end_lead=raw["end_lead"],
                next_start_lead=raw["next_start_lead"],
            )
        )
        return result

    def physical(self, normalized: torch.Tensor) -> torch.Tensor:
        return normalized.float() * self.std + self.mean

    def masked_channel_mse(
        self,
        prediction: torch.Tensor,
        target: torch.Tensor,
        mask: torch.Tensor,
        scale: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        valid = torch.isfinite(target) & mask.bool()
        weight = valid * self.area
        safe_target = torch.where(valid, target, 0)
        safe_prediction = torch.where(valid, prediction.float(), 0)
        denominator = weight.sum((-2, -1))
        error = ((safe_prediction - safe_target) / scale).square()
        reduced = (error * weight).sum((-2, -1)) / denominator.clamp_min(1e-12)
        present = denominator > 0
        if not present.any():
            raise ValueError("Empty loss support")
        return reduced, present

    def interior_loss(
        self,
        monthly_normalized: torch.Tensor,
        sample: ObservationSample,
        units: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Monthly T/S error; ``units`` divides it per channel (forecasts only)."""
        physical = self.physical(monthly_normalized[:, None])[:, 0, self.ts_indices]
        scale = self.ts_scale
        if units is not None:
            scale = scale * units[self.ts_indices].view(1, -1, 1, 1)
        channel, present = self.masked_channel_mse(
            physical, sample["interior"], self.ts_mask, scale
        )
        groups = []
        for region in (
            slice(0, OBSERVED_DEPTHS),
            slice(OBSERVED_DEPTHS, len(PROFILE_NAMES)),
        ):
            values, valid = channel[:, region], present[:, region]
            if not valid.any():
                raise ValueError("Missing thermohaline group")
            groups.append(values[valid].mean())
        return (groups[0] + groups[1]) / 2

    def forecast_losses(
        self,
        prediction: torch.Tensor,
        sample: ObservationSample,
        units: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Monthly T/S and five-day SST/SSH errors, divided per channel by ``units``.

        ``units`` is the residual head's loss scale, or None for whole states.
        """
        weights = sample["month_weights"]
        monthly = (prediction * weights[None, :, None, None, None]).sum(1)
        interior = self.interior_loss(monthly, sample, units)
        surface = self.physical(prediction)[:, :, self.surface_indices]
        surface_scale = self.surface_scale
        if units is not None:
            surface_scale = surface_scale * units[self.surface_indices].view(
                1, 1, -1, 1, 1
            )
        errors, present = self.masked_channel_mse(
            surface,
            sample["raw_surface"],
            self.mask[self.surface_indices],
            surface_scale,
        )
        groups = []
        for channel in range(len(SURFACE_NAMES)):
            values, valid = errors[:, :, channel], present[:, :, channel]
            if not valid.any():
                raise ValueError("Missing forecast surface group")
            groups.append(values[valid].mean())
        return {"monthly_ts": interior, "sst": groups[0], "ssh": groups[1]}
