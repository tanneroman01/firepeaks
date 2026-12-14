"""boiler plate functions used in inputs/ """
from __future__ import annotations 
from pathlib import Path
import numpy as np 
import geopandas as gpd 
import pandas as pd 

EQUAL_AREA = 5070 

def normalize_gage_id(g) -> str | None:
    """takes gage ids and converts to strings, removes decimals, etc. pandas will read in gage id's as float"""
    if g is None or (isinstance(g, float) and np.isnan(g)):  #dont pass nans
        return None
    s = str(g).strip().split(".")[0] # converts to string and splits, then indexes to the first item (removing decimals)
    return s.zfill(8) if len(s) < 8 else s

def study_basins(P: dict[str, Path]) -> gpd.GeoDataFrame: 
    """polygons of every site in paths.sites from paths.basins, EPSG 5070, one row per gage_id"""
    sites = pd.read_csv(P["sites"], dtype= str)
    b = gpd.read_file(P["basins"])
    b["gage_id"] = b["GAGE_ID"].map(normalize_gage_id)
    b = b[b.gage_id.isin(sites.gage_id)].to_crs(EQUAL_AREA)
    b["geometry"] = b.geometry.make_valid()
    b = b.dissolve("gage_id").reset_index()["gage_id", "geometry"]
    missing = set(sites.gage_id) - set(b.gage_id)
    if missing: 
        print(f"{len(missing)} gaged sites dont have a polygon, uh oh!")
    return b 


def exists(*files, overwrite: bool = False) -> bool: 
    """True when every file exists and overwrite is off, the caller skips its step if True"""
    if not overwrite and all(Path(f).exists() for f in files): 
        return True
    return False 



def all_polygons(P: dict) -> gpd.GeoDataFrame:
    """every polygon features are built for: gages with a ready pair (the geometry step's vetted polygons, as the snow /
    tc / study_set steps use them) + the literature polygons. gage_id, geom_hash, source ('gaged' | 'literature'),
    outlet_lon, outlet_lat (NWIS gage location; the literature site's reported location), geometry (EPSG:4326).
    The literature step's stored geom_hash is kept (it is the literature id)."""
    from firepeaks.inputs.snow import basins, years_needed
    b = basins(P, years_needed(P))[["gage_id", "geom_hash", "geometry"]].assign(source="gaged")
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
