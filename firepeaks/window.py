"""storm windows (04_windows): where to look for the rain that made each peak.

Method decided in lab/experiments/storm-window (README, 2026-11-17): peak first, then
    window   [R - tc_mult x Tc_Kirpich - search_back_h, P]   physical time (UTC)
             R = flow rise onset (post_fire_peaks.rise_start, hourly-max flow), P = the peak
             (rain starts about one Kirpich Tc before the flow rises: fitted multiplier 1.02 on 90 labelled bursts)
    burst    the window trimmed to its first and last WET hour: basin mean (or wettest cell, `wet_stat`) >= wet_mm.
             wet_mm is a constant (user, 2026-11-16: never basin- or storm-scaled) above RREDI's 0.1 mm in any cell.
             Settled in Stage D (lab/experiments/storm-window/stage_d.py, 2026-11-30): basin Mean >= 0.25 mm/h with
             search_back_h = 2 (R - Tc runs a median 1.1 h late, and trimming only moves the start later). On 90
             labelled bursts: start |error| mean 4.3 h, 53% within 1 h, bias 0 (Max >= 0.25, no search-back: 4.9 h,
             41%); chosen leave-one-gage-out at every gage. Basin mean >= 1 or wettest cell >= 2 cuts real rain.
AORC stamps are hour-ending: stamp t holds rain in [t - 1 h, t]. Window -> stamps: every stamp t with S < t <= P (an
hour that ends after the window start, and ends by the peak; rain in the hour straddling the peak is left out, as in
the pass 2 labels). burst_start / burst_end are STAMPS (first / last wet hour); physical burst = [start - 1 h, end].

Tc_Kirpich = 0.0667 L^0.77 S^-0.385 h  (L km, S m/m; Michailidi et al. 2018, Table 2)
    L      NHDPlus V2 mainstem: the outlet's level path clipped to the basin (feature_builders/hydrography)
    S      s_1085 = (z_85 - z_10) / (0.75 L): channel elevations at 10 % and 85 % of the mainstem from the outlet, each
           the MINIMUM of 3DEP 10 m within 60 m of the point (reads the channel, not the bank). Floor 1e-4.
    Same definitions as lab/experiments/storm-window/basin_attrs.py (which used 3DEP 30 m from the National Map).
    Network (NHDPlus WaterData + Earth Engine), so it is an input step: `python scripts/001_build_inputs.py tc`.
    Cache {tc_cache}/<geom_hash>.json per polygon, {tc_cache}/basins.csv gage -> geom_hash.
"""
from __future__ import annotations
import json, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
import geopandas as gpd
from shapely.geometry import Point
from shapely.ops import linemerge, unary_union

H = pd.Timedelta(hours=1)
EQUAL_AREA = 5070
CHANNEL_BUF_M = 60
DEM_SCALE_M = 10
S_MIN = 1e-4
MAIN_MIN_RATIO = 0.5    # flag Tc when mainstem km < this x sqrt(basin km2); median of the 239 tc basins is 2.2


# ------------------------------------------------------------------------------------------------ Tc (input step)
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
    got = dem().reduceRegions(collection=fc, reducer=ee.Reducer.min(), scale=DEM_SCALE_M,
                              crs=f"EPSG:{EQUAL_AREA}").getInfo()["features"]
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


D8 = {64: (-1, 0), 128: (-1, 1), 1: (0, 1), 2: (1, 1), 4: (1, 0), 8: (1, -1), 16: (0, -1), 32: (-1, -1)}
DEM_BUF_M = 300


def basin_tc_dem(basin_5070) -> dict:
    """DEM fallback for basins whose NHDPlus mainstem is missing or doubtful (tc_note): the longest D8 flowpath on
    3DEP 10 m (lab/shared/features_basin_dem.fetch_dem, pysheds conditioning) from the basin's highest-accumulation
    cell inside the polygon. L = flowpath length (to the DIVIDE, not to a channel head as NHDPlus is, so L runs longer);
    s_1085 from the conditioned DEM along that path at 10 % / 85 % from the outlet; same Kirpich and floor"""
    import warnings
    import rasterio
    from rasterio.features import rasterize
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "lab" / "shared"))
    from features_basin_dem import fetch_dem, DIRMAP
    if not hasattr(np, "in1d"):
        np.in1d = np.isin
    from pysheds.grid import Grid
    x0, y0, x1, y1 = basin_5070.buffer(DEM_BUF_M).bounds
    path = fetch_dem(x0, y0, x1, y1)
    grid = Grid.from_raster(str(path))
    dem = grid.read_raster(str(path))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        cond = grid.resolve_flats(grid.fill_depressions(grid.fill_pits(dem)))
        fdir = np.asarray(grid.flowdir(cond, dirmap=DIRMAP))
        acc = np.asarray(grid.accumulation(grid.flowdir(cond, dirmap=DIRMAP), dirmap=DIRMAP))
    z = np.asarray(cond, dtype=float)
    with rasterio.open(path) as src:
        res = src.res[0]
        inside = rasterize([basin_5070], out_shape=z.shape, transform=src.transform).astype(bool)
    o = np.unravel_index(np.argmax(np.where(inside, acc, -1)), z.shape)      # outlet: max accumulation in the polygon
    nr, nc = z.shape
    # distance to the outlet over the upstream tree, walking up from the outlet (BFS: each cell has one downstream)
    dist = np.full(z.shape, np.nan)
    dist[o] = 0.0
    stack = [o]
    while stack:
        r, c = stack.pop()
        for code, (dr, dc) in D8.items():
            rr, cc = r - dr, c - dc                          # neighbour that would flow into (r, c)
            if 0 <= rr < nr and 0 <= cc < nc and inside[rr, cc] and fdir[rr, cc] == code and np.isnan(dist[rr, cc]):
                dist[rr, cc] = dist[r, c] + res * (2 ** 0.5 if dr and dc else 1.0)
                stack.append((rr, cc))
    head = np.unravel_index(np.nanargmax(dist), z.shape)
    pr, pz, pd_ = [head], [z[head]], [dist[head]]
    r, c = head
    while (r, c) != o:
        dr, dc = D8[int(fdir[r, c])]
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
                dem=str(path))


def run_tc_dem(cfg: dict, P: dict, dry: bool = False, gages=None) -> None:
    """input step `tc_dem`: recompute Tc from the DEM for every cached basin whose NHDPlus Tc is missing or carries a
    tc_note (or for `gages`). The NHDPlus json is moved to {tc_cache}/_superseded_<date>/, never deleted"""
    from firepeaks.inputs.snow import basins, years_needed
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
    polys = basins(P, years_needed(P))[["gage_id", "geometry"]]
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
    from firepeaks.config import ee_init
    from firepeaks.inputs.snow import basins, years_needed
    cache = Path(P["tc_cache"])
    if b is None:
        b = basins(P, years_needed(P))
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


# ------------------------------------------------------------------------------------------------ the window
def _naive(t) -> pd.Timestamp:
    t = pd.Timestamp(t)
    return t.tz_convert(None) if t.tzinfo else t


def _longest_run(b: np.ndarray) -> int:
    best = cur = 0
    for x in b:
        cur = cur + 1 if x else 0
        best = max(best, cur)
    return best


def storm_window(hourly: pd.DataFrame, peak_time, rise_time, tc_h: float, wet_stat: str = "Mean",
                 wet_mm: float = 0.25, tc_mult: float = 1.0, search_back_h: float = 2.0) -> dict:
    """one event's window and burst. hourly: the basin's 03_precip summary (stamp-time index, columns Max / Mean ...).
    Returns physical window bounds, burst stamps and diagnostics; `flag` is "" or the reason there is no usable burst"""
    P, R = _naive(peak_time), _naive(rise_time)
    out = dict(win_start=pd.NaT, win_end=P, burst_start=pd.NaT, burst_end=pd.NaT, duration_h=np.nan,
               wet_hours=np.nan, max_dry_run_h=np.nan, win_hours=0, win_missing_h=0, rain_out_share=np.nan, flag="")
    if pd.isna(R):
        return out | dict(flag="no_rise")
    if not np.isfinite(tc_h):
        return out | dict(flag="no_tc")
    S = R - pd.Timedelta(hours=tc_mult * tc_h + search_back_h)
    out["win_start"] = S
    first = S.floor("h") + H                                      # first stamp ending after S
    want = pd.date_range(first, P.floor("h"), freq="h")           # stamps t with S < t <= P
    out["win_hours"] = len(want)
    if not len(want):
        return out | dict(flag="empty_window")
    h = hourly.reindex(want)
    stat = h[wet_stat]
    out["win_missing_h"] = int(stat.isna().sum())
    if stat.isna().all():
        return out | dict(flag="no_aorc")
    wet = (stat >= wet_mm).to_numpy()
    if not wet.any():
        return out | dict(flag="no_burst")
    i0, i1 = np.flatnonzero(wet)[[0, -1]]
    inner = wet[i0:i1 + 1]
    out.update(burst_start=want[i0], burst_end=want[i1], duration_h=float(i1 - i0 + 1), wet_hours=float(inner.sum()),
               max_dry_run_h=float(_longest_run(~inner)))
    # diagnostic: share of basin-mean rain over [S - 2 (P - S), P] that fell before the window
    span = P - S
    m = hourly["Mean"]
    before = m[(m.index > S - 2 * span) & (m.index <= S)].sum()
    inside = m.reindex(want).sum()
    out["rain_out_share"] = float(before / (before + inside)) if before + inside > 0 else np.nan
    if out["win_missing_h"]:
        out["flag"] = "aorc_gap"
    return out


def date_window(hourly: pd.DataFrame, peak_time, utc_offset_h: float, time_known: bool, tc_h: float,
                wet_stat: str = "Mean", wet_mm: float = 0.25, tc_mult: float = 1.0, search_back_h: float = 2.0,
                rise_lead_h: float = 24.0, gap_h: float = 6.0) -> dict:
    """storm window for a peak with no hydrograph (NWIS peak file, literature): no rise onset R, often no time.
    The peak lies in its local day [D0, D1) (UTC via utc_offset_h), or at peak_time when NWIS gives the time (D1 = P).
    Search [D0 - rise_lead_h - tc_mult x Tc - search_back_h, D1]; wet hours (wet_stat >= wet_mm) split into bursts at
    dry runs >= gap_h; the burst with the most rain (Mean) is the storm. Same output fields as storm_window, plus
    n_bursts and burst_mm. Rain after the peak on its own day cannot be told apart when the time is unknown"""
    P = _naive(peak_time)
    if time_known:
        D0 = D1 = P
    else:
        loc = P + pd.Timedelta(hours=utc_offset_h)                          # local clock
        D0 = loc.normalize() - pd.Timedelta(hours=utc_offset_h)              # local midnight, in UTC
        D1 = D0 + pd.Timedelta(days=1)
    tc = tc_h if np.isfinite(tc_h) else 0.0
    S = D0 - pd.Timedelta(hours=rise_lead_h + tc_mult * tc + search_back_h)
    out = dict(win_start=S, win_end=D1, burst_start=pd.NaT, burst_end=pd.NaT, duration_h=np.nan, wet_hours=np.nan,
               max_dry_run_h=np.nan, win_hours=0, win_missing_h=0, rain_out_share=np.nan, n_bursts=0, burst_mm=np.nan,
               flag="" if np.isfinite(tc_h) else "no_tc")
    want = pd.date_range(S.floor("h") + H, D1.floor("h"), freq="h")
    out["win_hours"] = len(want)
    h = hourly.reindex(want)
    stat = h[wet_stat]
    out["win_missing_h"] = int(stat.isna().sum())
    if stat.isna().all():
        return out | dict(flag="no_aorc")
    wet = np.flatnonzero((stat >= wet_mm).to_numpy())
    if not len(wet):
        return out | dict(flag="no_burst")
    cut = np.flatnonzero(np.diff(wet) > gap_h) + 1                          # dry run >= gap_h between wet hours
    groups = np.split(wet, cut)
    depth = [float(h["Mean"].iloc[g[0]:g[-1] + 1].sum()) for g in groups]
    g = groups[int(np.argmax(depth))]
    inner = np.zeros(g[-1] - g[0] + 1, bool); inner[g - g[0]] = True
    out.update(burst_start=want[g[0]], burst_end=want[g[-1]], duration_h=float(len(inner)), wet_hours=float(len(g)),
               max_dry_run_h=float(_longest_run(~inner)), n_bursts=len(groups), burst_mm=max(depth))
    if out["win_missing_h"] and not out["flag"]:
        out["flag"] = "aorc_gap"
    return out


if __name__ == "__main__":                                   # python -m firepeaks.window -> the tc plan, no fetch
    from firepeaks.config import load
    cfg, P = load(sys.argv[1] if len(sys.argv) > 1 else None)
    run_tc(cfg, P, dry=True)
