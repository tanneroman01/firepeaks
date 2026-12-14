"""
Stream network statistics, functions for three features: 
    STREAMS_KM_SQ_KM     stream density, km of NATURAL channel per km2 of basin: network and non-network flowlines of
                         FTYPE StreamRiver, ArtificialPath (flow paths through lakes and double-banked rivers) and
                         Connector; canals/ditches, pipelines, underground conduits and coastline are left out
                         (user, 2026-12-14). streams_all_km_sq_km = every flowline (the GAGES-II definition), QC
    STRAHLER_MAX         highest Strahler order in the basin 
    MAINSTEM_SINUOSITY

Source: NHDPlus V2 
    """


from __future__  import annotations 
import os 
from pathlib import Path 


import geopandas as gpd
import pandas as pd 
from shapely.geometry import Point

EQUAL_AREA = 5070 
LAYERS = {"nhdflowline_network": True, "nhdflowline_nonnetwork": False}

NET_FIELDS = ["comid", "ftype", "fcode", "lengthkm", "streamorde", "hydroseq", "levelpathi", "totdasqkm"]
NONNET_FIELDS = ["comid", "ftype", "fcode", "lengthkm"]
NATURAL_FTYPES = {"StreamRiver", "ArtificialPath", "Connector"}


def flowlines(basin_5070) -> gpd.GeoDataFrame:
    """Network + non-network NHDPlus V2 flowlines clipped to the basin (EPSG:5070), with attributes (NHGF service)"""
    from firepeaks import nhgf
    bb = tuple(gpd.GeoSeries([basin_5070], crs = EQUAL_AREA).to_crs(4326).total_bounds)
    parts = []
    for layer, is_net in LAYERS.items():
        g = nhgf.features(layer, bb, NET_FIELDS if is_net else NONNET_FIELDS)
        if len(g):
            parts.append(g.assign(network = is_net))
    if not parts:
        return gpd.GeoDataFrame(columns=["network", "len_km", "geometry"], geometry="geometry", crs = EQUAL_AREA)
    g = gpd.GeoDataFrame(pd.concat(parts, ignore_index= True), crs =parts[0].crs).to_crs(EQUAL_AREA)
    g["geometry"] = g.geometry.intersection(basin_5070)
    g = g[~g.geometry.is_empty].copy()
    g["len_km"] = g.length / 1000
    return g


def mainstem(net: gpd.GeoDataFrame) -> gpd.GeoDataFrame:  
    """the outlets level path (the network flowline with the largest drainage area). Flowlines with less than half
    their NHDPlus length inside the basin are not candidates: a polygon that overlaps the reach below the gage
    clips a sliver of it, which always drains more than the basin (5 of 239 tc basins, 2026-12-04)"""
    if net.empty or "levelpathi" not in net:
        return None
    keep = net[net.len_km >= 0.5 * net.lengthkm] if "lengthkm" in net else net
    keep = keep if len(keep) else net
    return net[net.levelpathi == keep.loc[keep.totdasqkm.idxmax(), "levelpathi"]]

def sinuosity(main: gpd.GeoDataFrame) -> float: 
    """Mainstem channel length over the straight distance between head and outlet"""
    if main is None or main.empty: 
        return float("nan")
    m = main.sort_values(by="hydroseq") # hydroseq increases upstream 
    d = _end(m.geometry.iloc[0], last = True).distance(_end(m.geometry.iloc[-1], last = False)) 
    return float(m.length.sum() / d ) if d > 0 else float("nan")

def _end(geom, last: bool) -> dict: 
    """Get the end and start point of a NHD line, helper function for getting sinuosity"""
    if geom.geom_type == "MultiLineString": 
        geom = geom.geoms[-1] if last else geom.geoms[0]
    return Point(geom.coords[-1] if last else geom.coords[0])

def hydro_stats(basin_5070) -> dict: 
    f = flowlines(basin_5070)
    net = f[f.network] if len(f) else f 
    km2 = basin_5070.area / 1e6
    nat = f[f.ftype.isin(NATURAL_FTYPES)] if len(f) else f
    return dict (STREAMS_KM_SQ_KM=nat.len_km.sum() / km2 if len(nat) else 0.0,
                streams_all_km_sq_km=f.len_km.sum() / km2 if len(f) else 0.0,
                STRAHLER_MAX=float(net.streamorde.max()) if len(net) else float("nan"),
                MAINSTEM_SINUOUSITY=sinuosity(mainstem(net)))