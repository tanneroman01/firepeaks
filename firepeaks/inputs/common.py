"""boiler plate functions used in inputs/ """
from __future__ import annotations 
import hashlib
from pathlib import Path
import numpy as np 
import geopandas as gpd 
import pandas as pd 
from shapely import set_precision

EQUAL_AREA = 5070 

def normalize_gage_id(g) -> str | None:
    """takes gage ids and converts to strings, removes decimals, etc. pandas will read in gage id's as float"""
    if g is None or (isinstance(g, float) and np.isnan(g)):  #dont pass nans
        return None
    s = str(g).strip().split(".")[0] # converts to string and splits, then indexes to the first item (removing decimals)
    return s.zfill(8) if len(s) < 8 else s


def exists(*files, overwrite: bool = False) -> bool: 
    """True when every file exists and overwrite is off, the caller skips its step if True"""
    if not overwrite and all(Path(f).exists() for f in files): 
        return True
    return False 

def geom_hash(geom_4326, precision: float = 1e-6) -> str: 
    """stable hash of the polygon. Key every downstream cache on this, so that a re-delineated bsin 
    keeps its id"""
    return hashlib.sha1(set_precision(geom_4326, precision).normalize().wkb).hexdigest()[:12]



def screened_basins(P: dict, gages=None) -> gpd.GeoDataFrame:
    """the vetted polygons of the given gages (geometry step), EPSG:4326, with geom_hash and area: the same polygons
    and hash the study_set step writes to {s01}, so this step does not depend on study_set having run"""
    b = gpd.read_file(Path(P["flow_screen"]) / "basins_checked.gpkg")
    if gages is not None:
        b = b[b.site_no.isin(set(gages))]
    b = b.rename(columns={"site_no": "gage_id"})[["gage_id", "geometry"]].to_crs(4326).reset_index(drop=True)
    b["geom_hash"] = b.geometry.map(geom_hash)
    b["area_km2"] = b.to_crs(EQUAL_AREA).area / 1e6
    return b


def all_polygons(P: dict) -> gpd.GeoDataFrame:
    """every polygon features are built for: gages with a ready pair (the geometry step's vetted polygons, as the snow /
    tc / study_set steps use them) + the literature polygons. gage_id, geom_hash, source ('gaged' | 'literature'),
    outlet_lon, outlet_lat (NWIS gage location; the literature site's reported location), geometry (EPSG:4326).
    The literature step's stored geom_hash is kept (it is the literature id)."""
    from firepeaks.inputs.snow import ready_gages
    b = screened_basins(P, ready_gages(P))[["gage_id", "geom_hash", "geometry"]].assign(source="gaged")
    site = pd.read_csv(Path(P["flow_screen"]) / "nwis_site_info.csv", dtype={"site_no": str}).set_index("site_no")
    b["outlet_lon"] = b.gage_id.map(site.dec_long_va)
    b["outlet_lat"] = b.gage_id.map(site.dec_lat_va)
    lit = Path(P["literature"])
    if (lit / "basins.gpkg").exists():
        lb = gpd.read_file(lit / "basins.gpkg").to_crs(4326)
        pk = pd.read_csv(lit / "peaks.csv").drop_duplicates("gage_id").set_index("gage_id")
        lb = lb[["gage_id", "geom_hash", "geometry"]].assign(source="literature",
                                                              outlet_lon=lb.gage_id.map(pk.lon),
                                                              outlet_lat=lb.gage_id.map(pk.lat))
        b = pd.concat([b, lb], ignore_index=True)
    return gpd.GeoDataFrame(b, geometry="geometry", crs=4326).drop_duplicates(["gage_id", "geom_hash"], keep="last")


def outlet_on_basin(basin_5070, outlet_lonlat):
    """the outlet in EPSG:5070: the gage point itself when it lies inside the polygon (NLDI polygons are not split at
    the gage, so it usually does: 243 of 267, 2026-12-14), else the nearest point of the polygon (gage coordinates
    just off the outline; median 0 m, 99th percentile 373 m; worst a literature site at 1.5 km)"""
    from shapely.geometry import Point
    from shapely.ops import nearest_points
    o = gpd.GeoSeries([Point(outlet_lonlat)], crs=4326).to_crs(EQUAL_AREA).iloc[0]
    return o if basin_5070.contains(o) else nearest_points(basin_5070, o)[0]
