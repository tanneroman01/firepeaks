"""NHDPlus V2 features from the USGS National Hydrologic Geospatial Fabric (NHGF) Feature Data Service, an OGC API -
Features server (pygeoapi). It replaced the USGS WMA GeoServer (api.water.usgs.gov/geoserver/wmadata), which answers
HTTP 410 "permanently removed" since 2026-12 (found 2026-12-14); pynhd 0.19.4's WaterData still points there.

features(collection, bbox_4326, properties) -> GeoDataFrame (EPSG:4326), all pages. Collections used here:
nhdflowline_network, nhdflowline_nonnetwork, catchmentsp (same names and lower-case fields as the old service).
"""
from __future__ import annotations

import time

import geopandas as gpd
import requests

BASE = "https://api.water.usgs.gov/fabric/pygeoapi/collections/{}/items"
PAGE = 1000
_SESSION = requests.Session()


def features(collection: str, bbox_4326, properties: list[str] | None = None, timeout: int = 180,
             tries: int = 5) -> gpd.GeoDataFrame:
    """every feature of `collection` intersecting the box (minx, miny, maxx, maxy in lon/lat)"""
    params = {"f": "json", "limit": PAGE, "bbox": ",".join(f"{v:.6f}" for v in bbox_4326)}
    if properties:
        params["properties"] = ",".join(properties)
    url, feats = BASE.format(collection), []
    while url:
        for k in range(tries):
            try:
                r = _SESSION.get(url, params=params, timeout=timeout)
                r.raise_for_status()
                d = r.json()
                break
            except (requests.RequestException, ValueError):
                if k == tries - 1:
                    raise
                time.sleep(3 * 2 ** k)
        feats += d.get("features", [])
        url = next((l["href"] for l in d.get("links", []) if l.get("rel") == "next"), None)
        params = None                                   # the next link carries the query
    if not feats:
        return gpd.GeoDataFrame(columns=["geometry"], geometry="geometry", crs=4326)
    g = gpd.GeoDataFrame.from_features(feats, crs=4326)
    g.columns = [c.lower() if c != "geometry" else c for c in g.columns]
    return g
