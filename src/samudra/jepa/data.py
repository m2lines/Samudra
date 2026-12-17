# SPDX-FileCopyrightText: 2026 Samudra Authors
#
# SPDX-License-Identifier: Apache-2.0

"""Prepared 1-degree anomaly cache and training windows for the pure JEPA.

The pure JEPA trains on anomalies from a seasonal climatology rather than on
the normalized fields the other emulators use, so it prepares its own cache
from the OM4 store once. The cache holds, for every 5-day frame from
``train_start`` on:

* ``anchors.npy`` (T, 77, H, W) float16: per-cell anomalies from a smoothed
  73-pentad training climatology, divided by each channel's training std
  (uo, vo, thetao, so at 19 levels, then zos); land is 0.
* ``forcing.npy`` (T, 3, H, W) float32: tauuo, tauvo, hfds anomalies / std.
* ``climatology.npy`` (77, 73, H, W) and ``{tauuo,tauvo,hfds}_climatology.npy``.
* ``geometry.npz``: masks, cos-latitude weights, lat, lon, level thicknesses,
  pentad phase and the source time index of every frame.
* ``prepared.json``: variable names, dates, split indices and statistics.

Every statistic uses training frames only; statistics that pair consecutive
frames use only pairs that are consecutive inside training. The released
``OM4_means.zarr`` / ``OM4_stds.zarr`` are not used, because they are fitted on
a period that overlaps the 1990s holdout.

The grid must be rectilinear (the 1-degree Gaussian grid): cell areas are
derived from the 1-D latitude axis.
"""

import concurrent.futures
import json
import logging
import time

import numpy as np
import torch
import xarray as xr
from torch.utils.data import Dataset

from samudra.constants import build_om4_layout, is_rectilinear
from samudra.jepa.config import JEPADataConfig
from samudra.metrics.kernels import CP, EARTH_RADIUS_M, coerce_datetime_values
from samudra.utils.atomic import atomic_path
from samudra.utils.data import (
    expand_compact_levels,
    extract_wet_mask,
    flatten_masks,
    with_lat_lon_coords,
    with_level_index_vars,
)

logger = logging.getLogger(__name__)

LAYOUT = build_om4_layout("thermo_dynamic_all", "tau_hfds")
VARIABLES: tuple[str, ...] = tuple(LAYOUT.prognostic_var_names)
FORCING: tuple[str, ...] = tuple(LAYOUT.boundary_var_names)
LEVELS = len(LAYOUT.depth_levels)
N_FIELDS = len(VARIABLES)  # 77


def _levels_of(name: str) -> slice:
    start = VARIABLES.index(f"{name}_0")
    return slice(start, start + LEVELS)


THETAO = _levels_of("thetao")
SO = _levels_of("so")
SST = THETAO.start
HFDS = FORCING.index("hfds")
PENTADS = 73
STEP_SECONDS = 5 * 86400.0
# Reference density of the heat diagnostics. The campaign used 1025 kg m^-3
# (`samudra.metrics` uses 1035); it is kept so the heat numbers recorded in
# configs/pure_jepa_om4/EXPERIMENTS.md stay reproducible.
RHO = 1025.0


def split_indices(
    times: np.ndarray, cfg: JEPADataConfig
) -> tuple[np.ndarray, np.ndarray]:
    """Training and selection frame indices of ISO date strings ``times``."""
    excluded = (times >= cfg.excluded[0]) & (times <= cfg.excluded[1])
    train = np.flatnonzero(
        (times >= cfg.train_start) & (times <= cfg.train_end) & ~excluded
    )
    selection = np.flatnonzero((times > cfg.train_end) & (times <= cfg.selection_end))
    return train, selection


def contiguous_starts(indices: np.ndarray, before: int, after: int) -> np.ndarray:
    """Indices t in ``indices`` with every frame t-before .. t+after also in ``indices``."""
    indices = np.asarray(indices, dtype=np.int64)
    member = np.zeros(int(indices.max()) + after + 2, dtype=bool)
    member[indices] = True
    return np.asarray(
        [
            t
            for t in indices
            if t - before >= 0 and member[t - before : t + after + 1].all()
        ],
        dtype=np.int64,
    )


def open_om4(cfg: JEPADataConfig) -> xr.Dataset:
    """Open the OM4 store with canonical names: ``lat``/``lon`` dims, ``thetao_0`` .. and ``mask_0`` .. variables."""
    location = cfg.resolved_data_location()
    data = location.open(chunks=None)
    # Stores written before `grid_type` was recorded are all on the Gaussian grid.
    grid_type = data.attrs.get("grid_type", "gaussian")
    if not is_rectilinear(grid_type):
        raise ValueError(
            f"{location} is on the {grid_type} grid; the pure JEPA needs a rectilinear one"
        )
    data = with_lat_lon_coords(data)
    data = with_level_index_vars(data, depth_levels=LAYOUT.depth_levels)
    return expand_compact_levels(flatten_masks(data))


def seasonal_cycle(raw: np.ndarray, train: np.ndarray, phase: np.ndarray) -> np.ndarray:
    """(73, H, W) mean of the training frames of each pentad, with circular 5-pentad smoothing."""
    by_pentad = np.stack(
        [raw[train[phase[train] == p]].mean(axis=0) for p in range(PENTADS)]
    )
    smoothed = np.zeros_like(by_pentad)
    for shift in range(-2, 3):
        smoothed += np.roll(by_pentad, shift, axis=0)
    return smoothed / 5


def prepare_field(
    raw: np.ndarray,
    mask: np.ndarray,
    area: np.ndarray,
    train: np.ndarray,
    pairs: np.ndarray,
    phase: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    """Anomalies of one prognostic channel.

    Args:
        raw: (T, H, W) float32 field; land may be NaN.
        mask: (H, W) wet mask of the channel's level.
        area: (H, W) cos-latitude weights.
        train: Training frame indices.
        pairs: Indices t with t and t + 1 both in training.
        phase: (T,) pentad of the year of every frame.

    Returns:
        The (T, H, W) float32 anomaly from the seasonal cycle in units of the
        channel's training std (land 0), the (73, H, W) seasonal cycle, and the
        channel's mean, std and typical one-step anomaly change (``delta_std``).
    """
    wet_cells = mask > 0
    wet = mask * area
    if not np.isfinite(raw[:, wet_cells]).all():
        raise ValueError("nonfinite ocean cells")
    raw = np.where(wet_cells[None], raw, 0)
    mean = float((raw[train].mean(axis=0, dtype=np.float64) * wet).sum() / wet.sum())
    second = float(
        ((raw[train].astype(np.float64) ** 2).mean(axis=0) * wet).sum() / wet.sum()
    )
    std = max(float(np.sqrt(max(second - mean * mean, 0))), 1e-5)
    seasonal = seasonal_cycle(raw, train, phase)
    anomaly = np.where(wet_cells[None], (raw - seasonal[phase]) / std, 0).astype(
        np.float32
    )
    squared_change, count = np.zeros(mask.shape), 0
    for chunk in np.array_split(pairs, 16):
        squared_change += (
            (anomaly[chunk + 1] - anomaly[chunk]).astype(np.float64) ** 2
        ).sum(0)
        count += len(chunk)
    delta_std = float(np.sqrt((squared_change / count * wet).sum() / wet.sum()))
    return anomaly, seasonal, dict(mean=mean, std=std, delta_std=max(delta_std, 1e-4))


def prepare_forcing(
    raw: np.ndarray,
    ocean: np.ndarray,
    area: np.ndarray,
    train: np.ndarray,
    phase: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Anomalies of one forcing field over the surface ``ocean`` mask.

    Returns:
        The (T, H, W) anomaly from the seasonal cycle in units of its training
        std (land 0), the (73, H, W) seasonal cycle, and that std.
    """
    seasonal = seasonal_cycle(raw, train, phase)
    anomaly = np.where(ocean[None] > 0, raw - seasonal[phase], 0)
    wet = area * ocean
    std = max(
        float(np.sqrt((np.mean(anomaly[train] ** 2, axis=0) * wet).sum() / wet.sum())),
        1e-5,
    )
    return anomaly / std, seasonal, std


def prepare_cache(cfg: JEPADataConfig) -> None:
    """Build the anomaly cache in ``cfg.cache_dir`` from the OM4 store at ``cfg.data_location``."""
    dest = cfg.cache_dir
    if (dest / "prepared.json").exists():
        logger.info("Cache already complete: %s", dest)
        return
    dest.mkdir(parents=True, exist_ok=True)
    location = cfg.resolved_data_location()
    ds = open_om4(cfg)
    dates = coerce_datetime_values(ds.time.values)
    all_times = np.asarray(dates.strftime("%Y-%m-%d"))
    source = np.flatnonzero(all_times >= cfg.train_start)
    if not len(source) or np.any(np.diff(source) != 1):
        raise ValueError(f"{location} has no contiguous frames from {cfg.train_start}")
    times = all_times[source]
    train, selection = split_indices(times, cfg)
    if not len(train) or not len(selection):
        raise ValueError("The date split leaves no training or no selection frames")
    pairs = train[:-1][np.diff(train) == 1]
    phase = ((dates.dayofyear.to_numpy()[source] - 1) // 5) % PENTADS
    if len(np.unique(phase[train])) < PENTADS:
        raise ValueError("Some pentad of the year has no training frame")
    lat, lon = ds.lat.values, ds.lon.values
    area = np.cos(np.deg2rad(lat))[:, None] * np.ones((1, len(lon)))
    masks = (
        extract_wet_mask(ds, list(VARIABLES), list(FORCING))
        .prognostic.numpy()
        .astype(np.float32)
    )
    n_times, height, width = len(times), len(lat), len(lon)

    def read(name: str) -> np.ndarray:
        return np.asarray(
            ds[name].isel(time=slice(source[0], None)).values, dtype=np.float32
        )

    anchors = np.lib.format.open_memmap(
        dest / "anchors.npy",
        mode="w+",
        dtype=np.float16,
        shape=(n_times, N_FIELDS, height, width),
    )
    climatology = np.lib.format.open_memmap(
        dest / "climatology.npy",
        mode="w+",
        dtype=np.float16,
        shape=(N_FIELDS, PENTADS, height, width),
    )
    forcing = np.lib.format.open_memmap(
        dest / "forcing.npy",
        mode="w+",
        dtype=np.float32,
        shape=(n_times, len(FORCING), height, width),
    )

    def field(i: int) -> dict[str, float]:
        name, started = VARIABLES[i], time.monotonic()
        try:
            anchors[:, i], climatology[i], stats = prepare_field(
                read(name), masks[i], area, train, pairs, phase
            )
        except ValueError as error:
            raise ValueError(f"{name}: {error}") from error
        logger.info(
            "prepared %s in %.1fs std=%.4g delta_std=%.4g",
            name,
            time.monotonic() - started,
            stats["std"],
            stats["delta_std"],
        )
        return stats

    stats: dict[str, dict[str, float]] = {}
    with concurrent.futures.ThreadPoolExecutor(4) as pool:
        for name, field_stats in zip(VARIABLES, pool.map(field, range(N_FIELDS))):
            stats[name] = field_stats
    for i, name in enumerate(FORCING):
        forcing[:, i], seasonal, std = prepare_forcing(
            read(name), masks[0], area, train, phase
        )
        stats[name] = dict(std=std)
        np.save(dest / f"{name}_climatology.npy", seasonal)
    anchors.flush()
    climatology.flush()
    forcing.flush()
    np.savez(
        dest / "geometry.npz",
        mask=masks,
        area=area.astype(np.float32),
        lat=lat,
        lon=lon,
        dz=np.array(LAYOUT.depth_thickness),
        phase=phase,
        source_indices=source,
    )
    meta = dict(
        config=cfg.model_dump(mode="json"),
        variables=list(VARIABLES),
        times=times.tolist(),
        train_indices=train.tolist(),
        selection_indices=selection.tolist(),
        stats=stats,
        shape=[n_times, N_FIELDS, height, width],
        source=str(location),
        source_attrs={str(k): str(v) for k, v in ds.attrs.items()},
        fitted_period=[times[train[0]], times[train[-1]]],
        all_statistics_training_only=True,
    )
    # prepared.json marks the cache complete, so it is written last and atomically.
    with atomic_path(dest / "prepared.json") as temporary:
        temporary.write_text(json.dumps(meta, indent=2))
    logger.info(
        "cache complete: %s frames, %s train, %s selection",
        n_times,
        len(train),
        len(selection),
    )


class Cache:
    """Read-only view of a prepared cache (memory-mapped arrays)."""

    def __init__(self, cfg: JEPADataConfig):
        root = cfg.cache_dir
        if not (root / "prepared.json").exists():
            raise FileNotFoundError(
                f"No prepared cache in {root}; run `samudra jepa prepare` first"
            )
        self.cfg = cfg
        self.root = root
        self.meta = json.loads((root / "prepared.json").read_text())
        if self.meta["variables"] != list(VARIABLES):
            raise ValueError("Cache variables do not match samudra.jepa.data.VARIABLES")
        self.anchors = np.load(root / "anchors.npy", mmap_mode="r")
        self.forcing = np.load(root / "forcing.npy", mmap_mode="r")
        self.geometry = dict(np.load(root / "geometry.npz"))
        self.phase = self.geometry["phase"]
        self.times = np.array(self.meta["times"])
        train, selection = split_indices(self.times, cfg)
        if (
            train.tolist() != self.meta["train_indices"]
            or selection.tolist() != self.meta["selection_indices"]
        ):
            raise ValueError(
                f"The date split of the config differs from the one {root} was prepared "
                "with; statistics would not match. Prepare a cache for this split."
            )
        self.std = np.array(
            [self.meta["stats"][n]["std"] for n in VARIABLES], dtype=np.float32
        )
        self.delta_std = np.array(
            [self.meta["stats"][n]["delta_std"] for n in VARIABLES], dtype=np.float32
        )
        self.hfds_std = float(self.meta["stats"]["hfds"]["std"])

    @property
    def train_indices(self) -> np.ndarray:
        train = np.asarray(self.meta["train_indices"])
        if self.cfg.train_past_selection:
            after = np.arange(max(self.meta["selection_indices"]) + 1, len(self.times))
            train = np.concatenate((train, after))
        return train

    @property
    def selection_indices(self) -> np.ndarray:
        return np.asarray(self.meta["selection_indices"])

    def index(self, date: str) -> int:
        """Frame index of an ISO date."""
        hits = np.flatnonzero(self.times == date)
        if len(hits) != 1:
            raise KeyError(f"{date} is not a frame of the cache")
        return int(hits[0])

    def cell_area_m2(self) -> np.ndarray:
        """(H, W) spherical cell area, R^2 dlon^2 cos(lat)."""
        dlon = np.deg2rad(360.0 / len(self.geometry["lon"]))
        return (EARTH_RADIUS_M**2 * dlon**2) * self.geometry["area"].astype(np.float64)

    def cell_volume_m3(self) -> np.ndarray:
        """(19, H, W) wet cell volumes of the thetao levels (so shares the masks)."""
        mask = self.geometry["mask"][THETAO].astype(np.float64)
        return (
            self.cell_area_m2()[None]
            * mask
            * np.asarray(self.geometry["dz"], dtype=np.float64)[:, None, None]
        )

    def heat_coefficients(self) -> np.ndarray:
        """(19, H, W) float64 heat content [ZJ] per unit thetao anomaly of each cell."""
        return RHO * CP * self.cell_volume_m3() * self.std[THETAO, None, None] * 1e-21

    def salt_coefficients(self) -> np.ndarray:
        """(19, H, W) float64 salt content [psu 1e15 m3] per unit so anomaly of each cell."""
        return self.cell_volume_m3() * self.std[SO, None, None] * 1e-15

    def window(
        self, start: int, steps: int
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Frames start-1 .. start+steps: (anchors, forcing, phase) as float32 arrays."""
        frames = slice(start - 1, start + steps + 1)
        return (
            self.anchors[frames].astype(np.float32),
            self.forcing[frames].astype(np.float32),
            self.phase[frames].astype(np.float32),
        )

    def tensor(self, array, device: torch.device) -> torch.Tensor:
        """``array`` as a float32 tensor on ``device``."""
        return torch.tensor(np.asarray(array, dtype=np.float32), device=device)


class Windows(Dataset):
    """Training windows of ``steps`` targets after two initial frames, inside ``indices``."""

    def __init__(self, cache: Cache, indices: np.ndarray, steps: int):
        self.cache = cache
        self.steps = steps
        self.starts = contiguous_starts(indices, 1, steps)

    def __len__(self) -> int:
        return len(self.starts)

    def __getitem__(self, i: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        return self.cache.window(int(self.starts[i]), self.steps)
