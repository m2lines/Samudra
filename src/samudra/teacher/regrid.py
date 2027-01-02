# SPDX-FileCopyrightText: 2026 Samudra Authors
#
# SPDX-License-Identifier: Apache-2.0

"""Column and latitude regridding between an emulator grid and a solver grid.

These are the pieces a solver adapter composes. They assume the two grids share
longitudes and differ in latitude rows, depth levels, and land masks, which is
the case for regular latitude-longitude solvers next to Samudra's Gaussian
grids. Each function is plain NumPy so it can be tested without a solver.
"""

from __future__ import annotations

import numpy as np
from scipy.spatial import KDTree


def interpolate_columns(
    values: np.ndarray,
    src_depth: np.ndarray,
    src_valid: np.ndarray,
    dst_depth: np.ndarray,
) -> np.ndarray:
    """Interpolate every column from source depths to destination depths.

    Linear in depth between a column's valid source levels, and the nearest
    valid level beyond them (no extrapolated gradients). Valid levels must
    form a prefix of each column, as wet masks do, and their depths must
    increase; depths of invalid levels are ignored. A column with no valid
    level gives NaN.

    `values` and `src_valid` are `(n_src, y, x)`. `src_depth` is `(n_src,)` or
    `(n_src, y, x)` and must increase with level. `dst_depth` is `(n_dst,)` or
    `(n_dst, y, x)`. Returns `(n_dst, y, x)`.
    """
    if values.ndim != 3 or src_valid.shape != values.shape:
        raise ValueError(
            f"values {values.shape} and src_valid {src_valid.shape} must be the "
            "same (level, y, x) shape"
        )
    if src_valid.dtype != bool:
        raise TypeError("src_valid must be boolean")
    if np.any(src_valid[1:] & ~src_valid[:-1]):
        raise ValueError("Valid source levels must form a prefix of each column")
    n_src, ny, nx = values.shape
    src_z = _as_columns(src_depth, n_src, ny, nx, "src_depth")
    both_valid = src_valid[1:] & src_valid[:-1]
    if np.any(np.diff(src_z, axis=0)[both_valid] <= 0):
        raise ValueError("src_depth must increase strictly between valid levels")
    n_dst = dst_depth.shape[0]
    dst_z = _as_columns(dst_depth, n_dst, ny, nx, "dst_depth")

    n_valid = src_valid.sum(axis=0)
    has_data = n_valid > 0
    top = np.maximum(n_valid - 1, 0)[None]  # deepest valid index per column
    # The number of valid source levels above each destination depth picks
    # the interval [i0, i1] that brackets it.
    above = np.stack(
        [((src_z < z[None]) & src_valid).sum(axis=0) for z in dst_z]
    )  # (n_dst, y, x)
    i1 = np.minimum(np.maximum(above, 1), top)
    i0 = np.maximum(i1 - 1, 0)
    z0 = np.take_along_axis(src_z, i0, axis=0)
    z1 = np.take_along_axis(src_z, i1, axis=0)
    # Dry columns (all depths equal) are NaN below; keep their spans nonzero.
    span = np.where((i1 > i0) & (z1 > z0), z1 - z0, 1.0)
    w = np.where(i1 > i0, np.clip((dst_z - z0) / span, 0.0, 1.0), 0.0)
    v0 = np.take_along_axis(values, i0, axis=0)
    v1 = np.take_along_axis(values, i1, axis=0)
    out = v0 * (1.0 - w) + v1 * w
    return np.where(has_data[None], out, np.nan)


def _as_columns(depth: np.ndarray, n: int, ny: int, nx: int, name: str) -> np.ndarray:
    depth = np.asarray(depth, dtype=np.float64)
    if depth.shape == (n,):
        return np.broadcast_to(depth[:, None, None], (n, ny, nx))
    if depth.shape == (n, ny, nx):
        return depth
    raise ValueError(
        f"{name} has shape {depth.shape}; expected ({n},) or {(n, ny, nx)}"
    )


def latitude_interpolation_matrix(
    src_lat: np.ndarray, dst_lat: np.ndarray
) -> np.ndarray:
    """Weights `(n_dst, n_src)` that interpolate rows linearly in latitude.

    Rows beyond the source range take the nearest source row. Each row of the
    matrix sums to one.
    """
    src_lat = np.asarray(src_lat, dtype=np.float64)
    dst_lat = np.asarray(dst_lat, dtype=np.float64)
    if src_lat.ndim != 1 or dst_lat.ndim != 1:
        raise ValueError("Latitude axes must be 1-D")
    if src_lat.size < 2:
        raise ValueError("Interpolating needs at least two source rows")
    if np.any(np.diff(src_lat) <= 0):
        raise ValueError("src_lat must increase strictly")
    n_src = src_lat.size
    matrix = np.zeros((dst_lat.size, n_src))
    i1 = np.clip(np.searchsorted(src_lat, dst_lat), 1, n_src - 1)
    i0 = i1 - 1
    w = np.clip((dst_lat - src_lat[i0]) / (src_lat[i1] - src_lat[i0]), 0.0, 1.0)
    rows = np.arange(dst_lat.size)
    np.add.at(matrix, (rows, i0), 1.0 - w)
    np.add.at(matrix, (rows, i1), w)
    return matrix


def masked_row_interpolation(
    matrix: np.ndarray, values: np.ndarray, valid: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Apply a row-interpolation matrix using only valid source cells.

    `values` and `valid` are `(..., n_src, x)`. Each destination cell is the
    weighted mean of its valid sources. Returns the values, NaN where no
    source is valid, and the coverage: the share of the cell's interpolation
    weight that came from valid sources (1 means every source was valid).
    """
    if values.shape != valid.shape:
        raise ValueError(f"values {values.shape} and valid {valid.shape} differ")
    weights = valid.astype(np.float64)
    numerator = np.einsum("ds,...sx->...dx", matrix, np.where(valid, values, 0.0))
    coverage = np.einsum("ds,...sx->...dx", matrix, weights)
    with np.errstate(invalid="ignore", divide="ignore"):
        out = np.where(coverage > 0, numerator / coverage, np.nan)
    return out, coverage


def fill_nearest(values: np.ndarray, valid: np.ndarray, need: np.ndarray) -> np.ndarray:
    """Give each `need & ~valid` cell the value of its nearest valid cell.

    Distance is measured in grid indices, periodic in the last (longitude)
    axis. It ignores land, so a fill can cross a narrow isthmus. Solver
    adapters exclude such cells from comparisons through their valid masks.
    Cells that are neither valid nor needed are NaN. Raises if a needed cell
    has no valid cell to copy from.
    """
    if values.shape != valid.shape or valid.shape != need.shape or values.ndim != 2:
        raise ValueError("values, valid and need must share one (y, x) shape")
    out = np.where(valid, values, np.nan)
    missing = need & ~valid
    if not missing.any():
        return out
    if not valid.any():
        raise ValueError("Cannot fill: no valid cell to copy from")
    ny, nx = values.shape
    iy, ix = np.nonzero(valid)
    # Longitude is periodic; latitude is not, so its period is longer than
    # any distance on the grid.
    tree = KDTree(np.column_stack([iy, ix]), boxsize=[2.0 * ny + 1.0, float(nx)])
    _, nearest = tree.query(np.column_stack(np.nonzero(missing)))
    out[missing] = values[iy[nearest], ix[nearest]]
    return out
