"""Basin shape and terrain. Definitions and reasons: lab/experiments/feature-redefinitions/README.md

Every function takes a basin polygon in EPSG:5070 (equal area, metres) and returns plain numbers.

BAS_ELONGATION      Schumm (1956) elongation ratio: diameter of the circle with the basin's area / basin length,
                    basin length = straight distance from the outlet to the farthest point of the divide.
                    1 = round, smaller = elongated. Replaces BAS_COMPACTNESS (area / perimeter^2), whose perimeter
                    depends on how finely the outline was drawn: for the same basin, NLDI and GAGES-II outlines give
                    compactness differing by a factor 1.71, elongation by 1.00 (146 gages)

terrain (3DEP 1/3 arc-second, ~10 m, in its own geographic grid: no resampling, no reprojection)
ELEV_MEAN_M_BASIN   mean elevation, m
ELEV_MAX_M_BASIN    highest elevation, m
ELEV_SITE_M         outlet elevation: lowest DEM value within OUTLET_BUF_M of the outlet, inside the basin (one cell
                    at the gage coordinate can sit on a bank or a bridge deck)
RRMEAN              relief ratio (mean - min) / (max - min)
SLOPE_PCT           mean of per-pixel slope, percent (100 tan(slope))
ASPECT_NORTHNESS,   cos / sin of the circular mean aspect (atan2 of the mean sin, mean cos). Aspect is computed in the
ASPECT_EASTNESS     DEM's geographic grid, so it is measured from true north and needs no grid-convergence correction
"""
from __future__ import annotations

import math

import numpy as np

EQUAL_AREA = 5070
DEM_ASSET = "USGS/3DEP/10m_collection"
OUTLET_BUF_M = 100.0


def elongation(basin_5070, outlet_5070) -> float:
    """Schumm elongation ratio. outlet_5070: the outlet ON the polygon boundary (common.outlet_on_basin). The farthest
    boundary point from a point is always a vertex, so the max over exterior vertices is exact"""
    polys = basin_5070.geoms if basin_5070.geom_type == "MultiPolygon" else [basin_5070]
    xy = np.vstack([np.asarray(p.exterior.coords) for p in polys])
    length = float(np.hypot(xy[:, 0] - outlet_5070.x, xy[:, 1] - outlet_5070.y).max())
    return 2.0 * math.sqrt(basin_5070.area / math.pi) / length if length > 0 else float("nan")


def dem():
    """3DEP 10 m mosaic kept in the tiles' own grid (EPSG:4269, 1/3 arc-second). A mosaic loses its projection, so
    the first tile's is set back; all tiles share the 1/3 arc-second lattice"""
    import ee
    col = ee.ImageCollection(DEM_ASSET).select("elevation")
    return col.mosaic().setDefaultProjection(col.first().projection())


def terrain_stats(basin_5070, outlet_5070) -> dict:
    """the terrain statistics for one basin; needs ee.Initialize(). outlet_5070 from common.outlet_on_basin"""
    import ee
    import geopandas as gpd
    from firepeaks.ee_utils import get
    to4326 = lambda g: gpd.GeoSeries([g], crs=EQUAL_AREA).to_crs(4326).iloc[0]
    region = ee.Geometry(to4326(basin_5070).__geo_interface__)
    near = basin_5070.intersection(outlet_5070.buffer(OUTLET_BUF_M))
    near = ee.Geometry(to4326(near if not near.is_empty else outlet_5070.buffer(OUTLET_BUF_M)).__geo_interface__)
    z = dem()
    proj = z.projection()
    slope = ee.Terrain.slope(z)
    asp = ee.Terrain.aspect(z).multiply(math.pi / 180)
    img = ee.Image.cat([z.rename("elev"), slope.multiply(math.pi / 180).tan().multiply(100).rename("slope"),
                        asp.sin().rename("s"), asp.cos().rename("c")])
    red = ee.Reducer.mean().combine(ee.Reducer.min(), sharedInputs=True).combine(ee.Reducer.max(), sharedInputs=True)
    r = get(img.reduceRegion(red, region, crs=proj, maxPixels=1e10, tileScale=4))
    site = get(z.reduceRegion(ee.Reducer.min(), near, crs=proj, maxPixels=1e8)).get("elevation")
    ang = math.atan2(r["s_mean"], r["c_mean"])
    lo, hi, mu = r["elev_min"], r["elev_max"], r["elev_mean"]
    return dict(ELEV_MEAN_M_BASIN=mu, ELEV_MAX_M_BASIN=hi, ELEV_SITE_M=site,
                RRMEAN=(mu - lo) / (hi - lo) if hi > lo else float("nan"),
                SLOPE_PCT=r["slope_mean"], ASPECT_NORTHNESS=math.cos(ang), ASPECT_EASTNESS=math.sin(ang))
