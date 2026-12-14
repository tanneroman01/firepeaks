"""input step `flowdist`: flow distance to the basin outlet, averaged within each AORC cell, for the storm-geometry
feature D1 (Zoccatelli et al. 2011: distances are FLOW distances). Definitions and reasons:
lab/experiments/feature-redefinitions/README.md.

Per AORC cell set (inputs/aorc.py; the folder is keyed on the polygon's cell set and weights, so on its geometry):
    3DEP DEM at 30 m over the polygon + 300 m (lab/shared/features_basin_dem.fetch_dem), conditioned with pysheds (fill
    pits, fill depressions, resolve flats), D8 directions. Outlet = the highest-accumulation pixel inside the polygon.
    Every pixel inside the polygon whose D8 path reaches the outlet gets its path length (diagonal steps x sqrt 2).
    A cell's distance is the mean over its in-basin pixels: the cell's rain enters the network at all of them.
    -> {aorc_cells}/<cellset>/flowdist.parquet   col -> d_km, n_px
       reached_frac (share of in-basin pixels whose path reaches the outlet; QC) in flowdist.json

30 m, not 10 m: the distances are averaged over ~0.6 km2 AORC cells, where 30 m path lengths differ from 10 m by far
less than the cell size; and the 3DEP export service refuses 10 m windows larger than 16 M pixels (~40 x 40 km), which
the largest basins exceed. Plan: python -m firepeaks.inputs.flowdist
"""
from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd

RES_M = 30.0
BUF_M = 300.0
EQUAL_AREA = 5070
D8 = {64: (-1, 0), 128: (-1, 1), 1: (0, 1), 2: (1, 1), 4: (1, 0), 8: (1, -1), 16: (0, -1), 32: (-1, -1)}


def flow_distance(basin_5070) -> tuple[np.ndarray, np.ndarray, object, float]:
    """(dist_m: flow distance to the outlet, NaN off the basin or not reaching it; inside mask; transform; reached)"""
    import rasterio
    from rasterio.features import rasterize
    sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "lab" / "shared"))
    from features_basin_dem import fetch_dem, DIRMAP
    if not hasattr(np, "in1d"):
        np.in1d = np.isin
    from pysheds.grid import Grid
    x0, y0, x1, y1 = basin_5070.buffer(BUF_M).bounds
    path = fetch_dem(x0, y0, x1, y1, res_m=RES_M)
    grid = Grid.from_raster(str(path))
    dem = grid.read_raster(str(path))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        cond = grid.resolve_flats(grid.fill_depressions(grid.fill_pits(dem)))
        fdir = grid.flowdir(cond, dirmap=DIRMAP)
        acc = np.asarray(grid.accumulation(fdir, dirmap=DIRMAP))
    fdir = np.asarray(fdir)
    with rasterio.open(path) as src:
        res, tr = src.res[0], src.transform
        inside = rasterize([basin_5070], out_shape=fdir.shape, transform=tr).astype(bool)
    nr, nc = fdir.shape
    n = nr * nc
    outlet = int(np.argmax(np.where(inside, acc, -1).ravel()))
    # receiver of every pixel; a pixel leaving the polygon or the grid, or with no direction, is its own receiver
    rr, cc = np.divmod(np.arange(n), nc)
    f = fdir.ravel()
    recv = np.arange(n)
    step = np.zeros(n)
    for code, (dr, dc) in D8.items():
        k = f == code
        r2, c2 = rr[k] + dr, cc[k] + dc
        ok = (r2 >= 0) & (r2 < nr) & (c2 >= 0) & (c2 < nc)
        idx = np.flatnonzero(k)[ok]
        tgt = r2[ok] * nc + c2[ok]
        keep = inside.ravel()[tgt] & inside.ravel()[idx]
        recv[idx[keep]] = tgt[keep]
        step[idx[keep]] = res * (2 ** 0.5 if dr and dc else 1.0)
    recv[outlet], step[outlet] = outlet, 0.0
    # pointer doubling. Invariant: dist[i] = path length from i to r[i]. Each round jumps twice as far
    # (dist[i] += dist[r[i]], r[i] = r[r[i]]); terminals point to themselves with 0, so they absorb.
    # Converges in ~log2(longest path in pixels) rounds; r ends as each pixel's terminal
    dist, r = step.copy(), recv.copy()
    while True:
        r2 = r[r]
        if np.array_equal(r2, r):
            break
        dist = dist + dist[r]
        r = r2
    reach = (r == outlet) & inside.ravel()
    d = np.where(reach, dist, np.nan).reshape(nr, nc)
    return d, inside, tr, float(reach.sum() / inside.sum())


def cell_means(d: np.ndarray, inside: np.ndarray, tr, cells: pd.DataFrame) -> pd.DataFrame:
    """mean flow distance (km) of each AORC cell's in-basin pixels; pixels are assigned to the nearest cell centre"""
    from pyproj import Transformer
    from scipy.spatial import cKDTree
    r, c = np.nonzero(inside & np.isfinite(d))
    x, y = tr * (c + 0.5, r + 0.5)
    lon, lat = Transformer.from_crs(EQUAL_AREA, 4326, always_xy=True).transform(x, y)
    k = np.cos(np.radians(cells.lat.mean()))
    _, j = cKDTree(np.column_stack([cells.lon * k, cells.lat])).query(np.column_stack([np.asarray(lon) * k, lat]))
    s = pd.DataFrame({"col": cells.index.to_numpy()[j], "d": d[r, c] / 1000.0})
    g = s.groupby("col").d
    return pd.DataFrame({"d_km": g.mean(), "n_px": g.size()}).reindex(cells.index)


def run(cfg: dict, P: dict, dry: bool = False) -> None:
    from firepeaks.inputs import aorc
    from firepeaks.inputs.common import all_polygons
    store = Path(P["aorc_cells"])
    idx = pd.read_csv(store / "basins.csv", dtype=str)
    b = all_polygons(P).to_crs(EQUAL_AREA).drop_duplicates("gage_id", keep="last").set_index("gage_id")
    idx = idx[idx.name.isin(b.index)].drop_duplicates("cellset", keep="last")
    todo = [r for r in idx.itertuples() if not (store / r.cellset / "flowdist.parquet").exists()]
    print(f"   flowdist: {len(idx)} cell sets, {len(todo)} to compute (3DEP 30 m download + pysheds, ~10-60 s each)")
    if dry:
        return
    for k, r in enumerate(todo, 1):
        folder = store / r.cellset
        try:
            d, inside, tr, reached = flow_distance(b.geometry[r.name])
            out = cell_means(d, inside, tr, aorc.read_cells(folder))
        except Exception as ex:                                  # network / DEM: skip, a rerun retries
            print(f"   [{k}/{len(todo)}] {r.name} failed, not cached: {str(ex)[:160]}", flush=True)
            continue
        out.to_parquet(folder / "flowdist.parquet")
        (folder / "flowdist.json").write_text(json.dumps(dict(gage_id=r.name, reached_frac=reached, res_m=RES_M)))
        print(f"   [{k}/{len(todo)}] {r.name}: {out.d_km.notna().sum()} cells, reached {reached:.3f}", flush=True)


def load(folder: Path) -> pd.Series | None:
    """col -> d_km for a cell-set folder, None if not computed"""
    f = Path(folder) / "flowdist.parquet"
    return pd.read_parquet(f).d_km if f.exists() else None


if __name__ == "__main__":
    from firepeaks.config import load as load_cfg
    cfg, P = load_cfg(None)
    run(cfg, P, dry=True)
