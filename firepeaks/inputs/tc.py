from __future__ import annotations
import json
import sys
import time
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
from shapely.geometry import Point
from shapely.ops import linemerge, unary_union

from firepeaks.ee_utils import get
from firepeaks.inputs.common import EQUAL_AREA, screened_basins

CHANNEL_BUF_M = 60
DEM_SCALE_M = 10
DEM_BUF_M = 300
S_MIN = 1e-4
MAIN_MIN_RATIO = 0.5    # flag Tc when mainstem km < this x sqrt(basin km2); median of the 239 tc basins is 2.2


def kirpich_h(main_km: float, s_1085: float) -> float:
    return 0.0667 * main_km ** 0.77 * max(s_1085, S_MIN) ** -0.385


def mainstem_line(main: gpd.GeoDataFrame, outlet):
    """the mainstem as one line oriented outlet -> head (the longest part if it does not merge)"""
    geom = unary_union(list(main.geometry))
    if geom.geom_type != "LineString":                       # linemerge refuses a single LineString
        geom = linemerge(geom)
    if geom.geom_type == "MultiLineString":
        geom = max(geom.geoms, key=lambda g: g.length)
    a, b = Point(geom.coords[0]), Point(geom.coords[-1])     # first and last point in the line
    if b.distance(outlet) < a.distance(outlet):               # reversed: flip so it starts at the outlet
        geom = type(geom)(list(geom.coords)[::-1])
    return geom


def channel_z(points_5070: dict) -> dict:
    """3DEP 10 m minimum within CHANNEL_BUF_M of each point (one Earth Engine call). Needs ee initialised"""
    import ee
    from firepeaks.feature_builders.terrain import dem
    g = gpd.GeoSeries([p.buffer(CHANNEL_BUF_M) for p in points_5070.values()], crs=EQUAL_AREA).to_crs(4326)
    fc = ee.FeatureCollection([ee.Feature(ee.Geometry(x.__geo_interface__), {"k": k})
                               for k, x in zip(points_5070, g)])
    got = get(dem().reduceRegions(collection=fc, reducer=ee.Reducer.min(), scale=DEM_SCALE_M,
                                  crs=f"EPSG:{EQUAL_AREA}"))["features"]
    return {f["properties"]["k"]: f["properties"].get("min") for f in got}


def basin_tc(basin_5070, outlet_lonlat) -> dict:
    """mainstem length, channel elevations, s_1085 and Tc_Kirpich for one polygon (network)"""
    from firepeaks.feature_builders import hydrography as hydro
    fl = hydro.flowlines(basin_5070)
    net = fl[fl.network] if len(fl) else fl
    main = hydro.mainstem(net)
    if main is None or main.empty:
        return dict(main_km=np.nan, s_1085=np.nan, tc_kirpich_h=np.nan, tc_note="no NHDPlus mainstem in the basin")
    outlet = gpd.GeoSeries([Point(outlet_lonlat)], crs=4326).to_crs(EQUAL_AREA).iloc[0]
    line = mainstem_line(main, outlet)
    L = line.length
    pts = {k: line.interpolate(f * L) for k, f in (("out", 0.0), ("10", 0.10), ("85", 0.85), ("head", 1.0))}
    z = channel_z(pts)
    s = (z["85"] - z["10"]) / (0.75 * L) if None not in (z["85"], z["10"]) else np.nan
    note = []
    if L / 1000 < MAIN_MIN_RATIO * (basin_5070.area / 1e6) ** 0.5:
        note.append(f"mainstem short for the basin (< {MAIN_MIN_RATIO} x sqrt(area))")
    if np.isfinite(s) and s <= 0:
        note.append(f"s_1085 <= 0, floored at {S_MIN}")
    return dict(main_km=L / 1000, z_out=z["out"], z_10=z["10"], z_85=z["85"], z_head=z["head"],
                s_1085=s, tc_kirpich_h=kirpich_h(L / 1000, s) if np.isfinite(s) else np.nan,
                outlet_to_gage_m=float(Point(line.coords[0]).distance(outlet)), tc_note="; ".join(note))


def basin_tc_dem(basin_5070) -> dict:
    """DEM fallback for basins whose NHDPlus mainstem is missing or doubtful (tc_note): the longest D8 flowpath on
    3DEP 10 m (lab/shared/features_basin_dem.fetch_dem, pysheds conditioning) from the basin's highest-accumulation
    cell inside the polygon. L = flowpath length (to the DIVIDE, not to a channel head as NHDPlus is, so L runs longer);
    s_1085 from the conditioned DEM along that path at 10 % / 85 % from the outlet; same Kirpich and floor"""
    from firepeaks import dem
    g = dem.basin_grid(basin_5070, res_m=dem.RES_M, buf_m=DEM_BUF_M)
    z, fdir, acc, inside, res = g["z"], g["fdir"], g["acc"], g["inside"], g["res"]
    o = np.unravel_index(g["outlet"], z.shape)                  # outlet: max accumulation in the polygon
    dist, _ = dem.flow_distance(fdir, inside, g["outlet"], res)
    head = np.unravel_index(np.nanargmax(dist), z.shape)
    pz, pd_ = [z[head]], [dist[head]]
    r, c = head
    while (r, c) != o:
        dr, dc = dem.D8[int(fdir[r, c])]
        r, c = r + dr, c + dc
        pz.append(z[r, c]); pd_.append(dist[r, c])
    pz, pd_ = np.array(pz), np.array(pd_)                    # head -> outlet; pd_ = distance from the outlet
    L = float(pd_[0])
    z10, z85 = (float(np.interp(f * L, pd_[::-1], pz[::-1])) for f in (0.10, 0.85))
    s = (z85 - z10) / (0.75 * L)
    note = [f"DEM longest flowpath (3DEP 10 m); drains {np.nanmax(acc[inside]) * res**2 / 1e6:.1f} of "
            f"{basin_5070.area / 1e6:.1f} km2 polygon"]
    if s <= 0:
        note.append(f"s_1085 <= 0, floored at {S_MIN}")
    return dict(main_km=L / 1000, z_out=float(z[o]), z_10=z10, z_85=z85, z_head=float(z[head]), s_1085=s,
                tc_kirpich_h=kirpich_h(L / 1000, s), tc_method="dem_longest_flowpath", tc_note="; ".join(note),
                dem=str(g["path"]))


def run_tc_dem(cfg: dict, P: dict, dry: bool = False, gages=None) -> None:
    """input step `tc_dem`: recompute Tc from the DEM for every cached basin whose NHDPlus Tc is missing or carries a
    tc_note (or for `gages`). The NHDPlus json is moved to {tc_cache}/_superseded_<date>/, never deleted"""
    from firepeaks.inputs.snow import years_needed
    cache = Path(P["tc_cache"])
    reg = pd.read_csv(cache / "basins.csv", dtype=str).drop_duplicates("gage_id", keep="last")
    todo = []
    for g, h in zip(reg.gage_id, reg.geom_hash):
        f = cache / f"{h}.json"
        if not f.exists():
            continue
        d = json.loads(f.read_text())
        if d.get("tc_method") == "dem_longest_flowpath":
            continue
        if (gages is not None and g in gages) or (gages is None and (d.get("tc_note") or
                                                                       not np.isfinite(d.get("tc_kirpich_h") or np.nan))):
            todo.append((g, h, d))
    print(f"   tc_dem: {len(todo)} basins: {[g for g, _, _ in todo]}")
    if dry or not todo:
        return
    polys = screened_basins(P, years_needed(cfg, P))[["gage_id", "geometry"]]
    lit = Path(P["literature"]) / "basins.gpkg"
    if lit.exists():
        polys = pd.concat([polys, gpd.read_file(lit)[["gage_id", "geometry"]].to_crs(polys.crs)])
    polys = gpd.GeoDataFrame(polys, crs=4326).drop_duplicates("gage_id", keep="last").set_index("gage_id")
    old = cache / f"_superseded_{pd.Timestamp.now():%Y-%m-%d}"
    old.mkdir(exist_ok=True)
    for g, h, d in todo:
        t0 = time.time()
        try:
            out = basin_tc_dem(polys.to_crs(EQUAL_AREA).geometry[g])
        except Exception as ex:
            print(f"   {g} failed, NHDPlus Tc kept: {str(ex)[:150]}", flush=True)
            continue
        (cache / f"{h}.json").replace(old / f"{h}.json")
        out.update(gage_id=g, geom_hash=h, nhd_main_km=d.get("main_km"), nhd_tc_h=d.get("tc_kirpich_h"),
                   nhd_tc_note=d.get("tc_note", ""))
        (cache / f"{h}.json").write_text(json.dumps(out, indent=1, default=float))
        print(f"   {g}: NHDPlus L {d.get('main_km') or float('nan'):.1f} km Tc {d.get('tc_kirpich_h') or float('nan'):.2f} h"
              f" -> DEM L {out['main_km']:.1f} km, S {out['s_1085']:.4f}, Tc {out['tc_kirpich_h']:.2f} h "
              f"({out['tc_note']}; {time.time() - t0:.0f}s)", flush=True)


        

def run_tc(cfg: dict, P: dict, dry: bool = False, b=None, outlets=None) -> None:
    """input step `tc`: Tc_Kirpich for every basin with a ready pair (the snow step's basins). Resumes.
    b / outlets: basins (gage_id, geometry, geom_hash) and gage -> (lon, lat) instead of the study set's"""
    from firepeaks.ee_utils import ee_init
    from firepeaks.inputs.snow import years_needed
    cache = Path(P["tc_cache"])
    if b is None:
        b = screened_basins(P, years_needed(cfg, P))
        site = pd.read_csv(P["flow_screen"] / "nwis_site_info.csv", dtype={"site_no": str}).set_index("site_no")
        outlets = {g: (site.dec_long_va[g], site.dec_lat_va[g]) for g in b.gage_id}
    todo = [r for r in b.itertuples() if not (cache / f"{r.geom_hash}.json").exists()]
    print(f"   tc: {len(b)} basins, {len(todo)} to compute (NHDPlus + Earth Engine, ~10-30 s each)")
    if dry:
        return
    cache.mkdir(parents=True, exist_ok=True)
    reg = b[["gage_id", "geom_hash"]]
    if (cache / "basins.csv").exists():
        reg = pd.concat([pd.read_csv(cache / "basins.csv", dtype=str), reg])
    reg.drop_duplicates(["gage_id", "geom_hash"], keep="last").to_csv(cache / "basins.csv", index=False)
    if not todo:
        return
    ee_init()
    b5 = b.to_crs(EQUAL_AREA).set_index("gage_id").geometry
    for k, r in enumerate(todo, 1):
        t0 = time.time()
        try:
            out = basin_tc(b5[r.gage_id], outlets[r.gage_id])
        except Exception as ex:                                   # network: skip, a rerun retries
            print(f"   [{k}/{len(todo)}] {r.gage_id} failed, not cached: {str(ex)[:120]}", flush=True)
            continue
        out.update(gage_id=r.gage_id, geom_hash=r.geom_hash)
        (cache / f"{r.geom_hash}.json").write_text(json.dumps(out, indent=1, default=float))
        print(f"   [{k}/{len(todo)}] {r.gage_id}: L {out['main_km']:.1f} km, S {out['s_1085']:.4f}, "
              f"Tc {out['tc_kirpich_h']:.2f} h ({time.time() - t0:.0f}s)", flush=True)


def load_tc(P: dict) -> pd.DataFrame:
    """gage_id -> the cached Tc row (last registered polygon)"""
    cache = Path(P["tc_cache"])
    reg = pd.read_csv(cache / "basins.csv", dtype=str).drop_duplicates("gage_id", keep="last")
    rows = [json.loads((cache / f"{h}.json").read_text()) | {"gage_id": g}
            for g, h in zip(reg.gage_id, reg.geom_hash) if (cache / f"{h}.json").exists()]
    return pd.DataFrame(rows).set_index("gage_id") if rows else pd.DataFrame(columns=["tc_kirpich_h"])


if __name__ == "__main__":                                   # python -m firepeaks.inputs.tc -> the tc plan, no fetch
    from firepeaks.config import load
    cfg, P = load(sys.argv[1] if len(sys.argv) > 1 else None)
    run_tc(cfg, P, dry=True)
