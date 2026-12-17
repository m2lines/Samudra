# SPDX-FileCopyrightText: 2026 Samudra Authors
#
# SPDX-License-Identifier: Apache-2.0

"""Step 0c: true 1-degree cell volumes from OM4's native bathymetry (issue #973).

    python partial_volumes.py OUT.npz

Every native 1/4-degree wet cell is assigned to the 1-degree cell containing its centre, and contributes
area x clip(deptho - top_k, 0, dz_k) to level k. The global volume is then exactly the native one. The
store's own volume, areacello x ocean_fraction x dz, is saved alongside for comparison.
"""

import sys

import numpy as np
import xarray as xr

nat = xr.open_zarr(
    "https://nyu1.osn.mghpcc.org/m2lines-pubs/Samudra/raw/ocean_static_no_mask_table.zarr"
)
one = xr.open_zarr(
    "https://nyu1.osn.mghpcc.org/m2lines-pubs/Samudra/v2026-09/om4_onedeg/OM4.zarr"
)

dz = one.dz.values.astype("f8")
top = np.concatenate([[0.0], np.cumsum(dz)[:-1]])
lat_e = one.lat_b.values[:, 0].astype("f8")
lon_e = one.lon_b.values[0, :].astype("f8")
assert np.all(np.diff(lat_e) > 0) and np.all(np.diff(lon_e) > 0), (lat_e[:3], lon_e[:3])
ny, nx = one.areacello.shape

area_n = nat.areacello.values.astype("f8")
wet_n = nat.wet.values.astype("f8")
dep_n = np.nan_to_num(nat.deptho.values.astype("f8"))
glat = nat.geolat.values.astype("f8")
glon = np.mod(nat.geolon.values.astype("f8") - lon_e[0], 360.0) + lon_e[0]
ok = (wet_n > 0) & (dep_n > 0) & np.isfinite(glat) & np.isfinite(area_n)
iy = np.clip(np.searchsorted(lat_e, glat[ok], side="right") - 1, 0, ny - 1)
ix = np.clip(np.searchsorted(lon_e, glon[ok], side="right") - 1, 0, nx - 1)
a, d = (area_n * wet_n)[ok], dep_n[ok]

vol_true = np.zeros((len(dz), ny, nx))
for k in range(len(dz)):
    th = np.clip(d - top[k], 0.0, dz[k])
    np.add.at(vol_true[k], (iy, ix), a * th)

frac = one.ocean_fraction.values.astype("f8")
area1 = one.areacello.values.astype("f8")
mask = np.stack([one[f"mask_{k}"].values.astype(bool) for k in range(len(dz))])
vol_store = np.where(mask, area1[None] * np.nan_to_num(frac) * dz[:, None, None], 0.0)
lost = vol_true[~mask].sum()
print(
    f"native volume   {a.dot(np.clip(d, 0, dz.sum())):.4e} m3 (depth clipped at {dz.sum():.0f} m)"
)
print(
    f"true 1-deg vol  {vol_true.sum():.4e} m3, of which in store-dry cells {lost:.3e}"
)
print(
    f"store volume    {vol_store.sum():.4e} m3, ratio store/true {vol_store.sum() / vol_true[mask].sum():.4f}"
)
for k in range(len(dz)):
    print(
        k,
        f"{top[k]:6.0f}-{top[k] + dz[k]:5.0f} m  store/true {vol_store[k].sum() / max(vol_true[k][mask[k]].sum(), 1):.4f}",
    )
np.savez_compressed(
    sys.argv[1],
    vol_true=np.where(mask, vol_true, 0.0),
    vol_store=vol_store,
    dz=dz,
    top=top,
    hfgeou_global_W=float(np.nansum(nat.hfgeou.values.astype("f8") * area_n * wet_n)),
)
print("geothermal W", float(np.nansum(nat.hfgeou.values.astype("f8") * area_n * wet_n)))
