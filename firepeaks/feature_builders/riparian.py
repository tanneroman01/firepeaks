"""riparian_area_per: % of the basin within 100 m of a stream (decided 2026-12-09: the lab's buffer + DEM fill).

    channels   NHDPlus V2 flowlines, network + non-network (feature_builders/hydrography.flowlines, NHGF service),
               unioned BEFORE buffering so confluences are not double-counted; buffer 100 m in EPSG:5070
    DEM fill   where NHDPlus maps no channel inside the basin (small basins: its medium-resolution network misses them),
               channels = 3DEP 10 m cells draining >= DEM_CHANNEL_KM2 (pysheds), the same 100 m buffer. The threshold
               reproduces the NHDPlus value on 7 Los Alamos basins where NHDPlus does map the channels (MAE 2.2 pp;
               lab/experiments/literature-sites/riparian_dem_gapfill.py)
    riparian_src  'nhdplus' | 'dem' (QC)
"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np

BUFFER_M = 100.0
DEM_CHANNEL_KM2 = 1.0
PAD_M = 1500.0
EQUAL_AREA = 5070


def nhdplus_riparian(basin_5070, lines_5070) -> float:
    from shapely.ops import unary_union
    buf = unary_union(list(lines_5070.geometry)).buffer(BUFFER_M)
    return 100.0 * buf.intersection(basin_5070).area / basin_5070.area


def dem_riparian(basin_5070) -> float:
    from rasterio.features import rasterize
    from scipy.ndimage import distance_transform_edt
    sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "lab" / "shared"))
    import features_basin_dem as fd
    x0, y0, x1, y1 = basin_5070.bounds
    path = fd.fetch_dem(x0 - PAD_M, y0 - PAD_M, x1 + PAD_M, y1 + PAD_M)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        grid, fdir, acc = fd._grid(path)
    a_km2 = np.asarray(acc) * (fd.RES_M / 1000) ** 2
    basin = rasterize([(basin_5070, 1)], out_shape=a_km2.shape, transform=grid.affine, fill=0).astype(bool)
    dist = distance_transform_edt(a_km2 < DEM_CHANNEL_KM2, sampling=fd.RES_M)
    return float(100 * (basin & (dist <= BUFFER_M)).sum() / basin.sum())


def riparian_stats(basin_5070) -> dict:
    from firepeaks.feature_builders.hydrography import flowlines
    f = flowlines(basin_5070)
    if len(f):
        return dict(riparian_area_per=nhdplus_riparian(basin_5070, f), riparian_src="nhdplus")
    return dict(riparian_area_per=dem_riparian(basin_5070), riparian_src="dem")
