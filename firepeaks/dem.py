"""Fetch a DEM from USGS 3DEP"""
from __future__ import annotations
import hashlib
import urllib.parse
import urllib.request
from pathlib import Path

from firepeaks.config import REPO

EQUAL_AREA = 5070
RES_M = 10.0
CACHE = REPO / "cache" / "dem3dep"            # GeoTIFFs keyed on the requested box (was lab/cache/dem3dep)
SVC = ("https://elevation.nationalmap.gov/arcgis/rest/services/3DEPElevation/ImageServer/"
       "exportImage")
DIRMAP = (64, 128, 1, 2, 4, 8, 16, 32)          # pysheds D8 codes: N, NE, E, SE, S, SW, W, NW
D8 = {64: (-1, 0), 128: (-1, 1), 1: (0, 1), 2: (1, 1), 4: (1, 0), 8: (1, -1), 16: (0, -1), 32: (-1, -1)}
def _fetch_tile(x0, y0, x1, y1, w, h, timeout):
    import time
    q = dict(bbox=f"{x0},{y0},{x1},{y1}", bboxSR=EQUAL_AREA, imageSR=EQUAL_AREA,
             size=f"{w},{h}", format="tiff", pixelType="F32",
             noDataInterpretation="esriNoDataMatchAny",
             interpolation="RSP_BilinearInterpolation", f="image")
    req = urllib.request.Request(SVC + "?" + urllib.parse.urlencode(q),
                                 headers={"User-Agent": "Mozilla/5.0"})
    last = None
    for k in range(4):                       # the ImageServer 504s intermittently under load
        try:
            data = urllib.request.urlopen(req, timeout=timeout).read()
            if data[:2] in (b"II", b"MM"):
                return data
            last = RuntimeError(f"3DEP returned non-TIFF: {data[:200]!r}")
        except Exception as e:
            last = e
        time.sleep(5 * (k + 1))
    raise last


def fetch_dem(x0, y0, x1, y1, res_m: float = RES_M, timeout: int = 180, tile_px: int = 800) -> Path:
    """3DEP elevation for an EPSG:5070 box, as a GeoTIFF on disk (cached by box).

    Requested in tiles of at most `tile_px` square and mosaicked: single large exportImage requests
    time out at the gateway (HTTP 504) well before the server's own size limit.
    """
    import rasterio
    from rasterio.merge import merge
    CACHE.mkdir(parents=True, exist_ok=True)
    box = f"{x0:.0f},{y0:.0f},{x1:.0f},{y1:.0f},{res_m:g}"
    path = CACHE / f"dem_{hashlib.sha1(box.encode()).hexdigest()[:12]}.tif"
    if path.exists() and path.stat().st_size > 1000:
        return path
    W = int(round((x1 - x0) / res_m)); H = int(round((y1 - y0) / res_m))
    if W * H > 16_000_000:
        raise ValueError(f"DEM window too large ({W}x{H})")
    srcs, mems = [], []      # keep the MemoryFiles referenced: if one is garbage-collected while its
                             # dataset is open, rasterio.merge reads freed memory and segfaults
    for j in range(0, H, tile_px):
        for i in range(0, W, tile_px):
            w = min(tile_px, W - i); h = min(tile_px, H - j)
            tx0 = x0 + i * res_m; tx1 = tx0 + w * res_m
            ty1 = y1 - j * res_m; ty0 = ty1 - h * res_m
            mf = rasterio.MemoryFile(_fetch_tile(tx0, ty0, tx1, ty1, w, h, timeout))
            mems.append(mf)
            srcs.append(mf.open())
    mosaic, tr = merge(srcs)
    prof = srcs[0].profile.copy()
    prof.update(height=mosaic.shape[1], width=mosaic.shape[2], transform=tr, driver="GTiff",
                count=1, compress="deflate")
    with rasterio.open(path, "w", **prof) as dst:
        dst.write(mosaic[0], 1)
    for s in srcs:
        s.close()
    for mf in mems:
        mf.close()
    return path

def condition(path):
    import warnings
    import numpy as np
    if not hasattr(np, "in1d"):          # pysheds 0.3/0.4 still calls np.in1d, removed in numpy 2.x
        np.in1d = np.isin
    from pysheds.grid import Grid
    grid = Grid.from_raster(str(path))
    dem = grid.read_raster(str(path))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        cond = grid.resolve_flats(grid.fill_depressions(grid.fill_pits(dem)))
        fdir = grid.flowdir(cond, dirmap=DIRMAP)
        acc = grid.accumulation(fdir, dirmap=DIRMAP)
    return grid, cond, fdir, acc


def basin_grid(basin_5070, res_m: float = RES_M, buf_m: float = 300.0) -> dict:
    import numpy as np
    import rasterio
    from rasterio.features import rasterize
    x0, y0, x1, y1 = basin_5070.buffer(buf_m).bounds
    path = fetch_dem(x0, y0, x1, y1, res_m=res_m)
    grid, cond, fdir, acc = condition(path)
    with rasterio.open(path) as src:
        res, tr = src.res[0], src.transform
        inside = rasterize([basin_5070], out_shape=np.asarray(fdir).shape, transform=tr).astype(bool)
    acc = np.asarray(acc)
    outlet = int(np.argmax(np.where(inside, acc, -1).ravel()))
    return dict(path=path, z=np.asarray(cond, dtype=float), fdir=np.asarray(fdir), acc=acc, inside=inside, res=res,
                transform=tr, outlet=outlet)


def flow_distance(fdir, inside, outlet: int, res: float):
    import numpy as np
    nr, nc = fdir.shape
    n = nr * nc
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
    return np.where(reach, dist, np.nan).reshape(nr, nc), float(reach.sum() / inside.sum())
