"""Vegetation state at the storm, relative to before the fire, per event (Earth Engine; cached per (polygon, fire)).
Definitions and reasons: lab/experiments/feature-redefinitions/README.md (vegetation rows).

Region: basin x the fire's perimeter (inputs/burn.pairs). Event time e = the burst's UTC calendar day.

    ratio_LAI_near   MODIS MCD15A3H LAI (500 m) median over the event window / mean of the same calendar window in up
                     to 5 pre-fire years. QC: FparLai_QC bit 0 = 0 (main algorithm), bit 2 = 0 (no dead detector),
                     bits 3-4 = 00 (clear). (The published `& 3` mask tested bit 1, the Terra/Aqua SENSOR flag, and so
                     dropped every Aqua retrieval.) MODIS starts 2002-07: earlier fires have no baseline
    ratio_NDVI_near  Landsat 5/7/8/9 C2 L2 NDVI (30 m), same windows; a pixel with no clear scene in the window falls
    delta_NDVI_near  back to [max(e - 180 d, ignition + 15 d), e). ratio = event / baseline mean, delta = difference
    n_base_lai, n_base_ndvi   baselines with data (0-5): explicit availability, so trees do not learn NaN as an era
    rf_nbr_near      Landsat NBR recovery fraction over the SEVERELY burned pixels: per pixel (event - post) /
    rf_nbr_gs          (pre - post), median over pixels with RBR >= the low/moderate breakpoint (inputs/burn.THRESH)
    no_gs              and pre - post >= 0.1 (a stable ratio). pre = two Jun-Sep seasons before ignition, post =
                     ignition + 30 .. 121 d. near: event = clear scenes in the 90 (per pixel 180) days before e, never
                     before ignition + 30 d. gs: event = the last Jun-Sep season wholly after ignition and before e;
                     none yet -> 0 with no_gs = 1 (no growing season has passed: nothing has regrown)

    windows   event W = [max(e - 90 d, ignition + 15 d), e); baselines W - k yr, k = k0 .. k0 + 4, k0 the smallest
              k >= 1 putting the window end on or before ignition (season-matched, all pre-fire)
    MIN_BASE  a baseline mean below 0.1 (LAI m2/m2 or NDVI) gives NaN: bare ground, the ratio is noise
"""
from __future__ import annotations

import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

NEAR_DAYS, WIDE_DAYS, FLOOR_DAYS, N_BASE = 90, 180, 15, 5
MIN_BASE = 0.1
LAI_COL = "MODIS/061/MCD15A3H"
LAI_QC_BAD = (1 << 0) | (1 << 2) | (1 << 3) | (1 << 4)
LANDSAT_NDVI = {"LANDSAT/LT05/C02/T1_L2": ("SR_B4", "SR_B3"), "LANDSAT/LE07/C02/T1_L2": ("SR_B4", "SR_B3"),
                "LANDSAT/LC08/C02/T1_L2": ("SR_B5", "SR_B4"), "LANDSAT/LC09/C02/T1_L2": ("SR_B5", "SR_B4")}
QA_BAD = 0b10111111            # QA_PIXEL fill, dilated cloud, cirrus, cloud, shadow, snow, water
SCALE = {"lai": 500, "ndvi": 30}
CHUNK = {"lai": 80, "ndvi": 20}
MIN_DNBR = 0.1
COLS = ["ratio_LAI_near", "n_base_lai", "ratio_NDVI_near", "delta_NDVI_near", "n_base_ndvi",
        "rf_nbr_near", "rf_nbr_gs", "no_gs"]


def _d(t):
    return t.strftime("%Y-%m-%d")


def windows(ig: pd.Timestamp, ev: pd.Timestamp):
    """(start, end_exclusive, wide_start) of the event window and its pre-fire baselines; (None, []) if the event is
    within FLOOR_DAYS of ignition"""
    floor = ig + pd.Timedelta(days=FLOOR_DAYS)
    lo = max(ev - pd.Timedelta(days=NEAR_DAYS), floor)
    if lo >= ev:
        return None, []
    wide = max(ev - pd.Timedelta(days=WIDE_DAYS), floor)
    k0 = next(k for k in range(1, 100) if ev - pd.DateOffset(years=k) <= ig)
    yrs = [pd.DateOffset(years=k) for k in range(k0, k0 + N_BASE)]
    return (lo, ev, wide), [(lo - y, ev - y, wide - y) for y in yrs]


def wkey(sensor: str, w) -> str:
    s, e, sw = w
    return f"{s:%Y%m%d}_{e:%Y%m%d}" if sensor == "lai" else f"{sw:%Y%m%d}_{s:%Y%m%d}_{e:%Y%m%d}"


def _median(col):
    import ee
    empty = ee.Image.constant(0).toFloat().rename("v").updateMask(0)
    return col.merge(ee.ImageCollection([empty])).median()


def _lai(geom, w):
    import ee
    s, e, _ = w

    def f(img):
        ok = img.select("FparLai_QC").bitwiseAnd(LAI_QC_BAD).eq(0)
        return img.select("Lai").multiply(0.1).toFloat().updateMask(ok).rename("v")
    return _median(ee.ImageCollection(LAI_COL).filterBounds(geom).filterDate(_d(s), _d(e)).map(f))


def _ndvi_col(geom, s, e):
    import ee

    def prep(nir, red):
        def f(img):
            sr = img.select([nir, red], ["nir", "red"]).multiply(0.0000275).add(-0.2)
            ok = img.select("QA_PIXEL").bitwiseAnd(QA_BAD).eq(0)
            return sr.normalizedDifference(["nir", "red"]).rename("v").toFloat().updateMask(ok)
        return f
    out = None
    for c, b in LANDSAT_NDVI.items():
        col = ee.ImageCollection(c).filterBounds(geom).filterDate(_d(s), _d(e)).map(prep(*b))
        out = col if out is None else out.merge(col)
    return out


def _ndvi(geom, w):
    s, e, sw = w
    near = _median(_ndvi_col(geom, s, e))
    return near.unmask(_median(_ndvi_col(geom, sw, e))) if sw < s else near


IMG = {"lai": _lai, "ndvi": _ndvi}


def _get(obj, tries: int = 6):
    for k in range(tries):
        try:
            return obj.getInfo()
        except Exception as ex:                                   # EE rate limits: back off
            if k == tries - 1 or not any(t in str(ex) for t in ("concurrent", "Too many", "rate", "timed out")):
                raise
            time.sleep(5 * 2 ** k)


def _reduce(geom, sensor: str, wins) -> dict:
    import ee
    out = {}
    for i in range(0, len(wins), CHUNK[sensor]):
        part = wins[i:i + CHUNK[sensor]]
        names = ["w" + wkey(sensor, w) for w in part]
        img = ee.Image.cat([IMG[sensor](geom, w).rename(n) for w, n in zip(part, names)])
        res = _get(img.reduceRegion(ee.Reducer.mean(), geom, scale=SCALE[sensor], bestEffort=True,
                                    maxPixels=1e9, tileScale=4))
        out.update({n[1:]: res.get(n) for n in names})
    return out


def growing_seasons(ig: pd.Timestamp, ev: pd.Timestamp) -> list[int]:
    """Jun-Sep seasons wholly after ignition and ending before the event"""
    return [y for y in range(ig.year, ev.year + 1)
            if pd.Timestamp(y, 6, 1) > ig and pd.Timestamp(y, 9, 30) < ev - pd.Timedelta(days=1)]


def _nbr_recovery(geom, ig: pd.Timestamp, evs: list[pd.Timestamp], need_gs: set[int]) -> dict:
    """{'near': {event day: rf}, 'gs': {year: rf}} over severe pixels"""
    import ee
    from firepeaks.inputs import burn
    pre_y, ext_y = burn.windows(ig)
    nbr = lambda s, e: burn.comp(burn.landsat(geom, s, e)).select("nbr")
    pre = burn.comp(burn.landsat(geom, f"{pre_y - 1}-06-01", f"{pre_y - 1}-10-01")
                    .merge(burn.landsat(geom, f"{pre_y}-06-01", f"{pre_y}-10-01"))).select("nbr")
    post = nbr(_d(ig + pd.Timedelta(days=30)), _d(ig + pd.Timedelta(days=121)))
    post_filled = post.unmask(nbr(f"{ext_y}-06-01", f"{ext_y}-10-01"))
    dn = pre.subtract(post)
    rbr = pre.subtract(post_filled).divide(pre.add(1.001))
    severe = rbr.gte(burn.THRESH["rbr"][1]).And(dn.gte(MIN_DNBR))
    red = ee.Reducer.median().combine(ee.Reducer.count(), sharedInputs=True)

    def rf(event_img):
        r = event_img.subtract(post).divide(dn).rename("rf").updateMask(severe)
        return _get(r.reduceRegion(red, geom, scale=30, maxPixels=1e10, tileScale=4))

    out = {"near": {}, "gs": {}}
    for y in sorted(need_gs):
        out["gs"][str(y)] = rf(nbr(f"{y}-06-01", f"{y}-10-01"))
    for e in sorted(set(evs)):
        lo90 = max(e - pd.Timedelta(days=90), ig + pd.Timedelta(days=30))
        lo180 = max(e - pd.Timedelta(days=180), ig + pd.Timedelta(days=30))
        if lo180 >= e:
            continue
        wide = nbr(_d(lo180), _d(e))
        out["near"][_d(e)] = rf(nbr(_d(lo90), _d(e)).unmask(wide) if lo90 < e else wide)
    return out


def pair_values(key: tuple, region_4326, ig: pd.Timestamp, evs: list[pd.Timestamp], cache_dir: Path) -> dict:
    """fetch (or read) every window value this pair's events need"""
    import ee
    path = cache_dir / f"{key[0]}_{key[1]}.json"            # (geom_hash, fire_id): keyed on geometry
    c = json.loads(path.read_text()) if path.exists() else {"lai": {}, "ndvi": {}, "nbr": {"near": {}, "gs": {}}}
    need = {"lai": set(), "ndvi": set()}
    for ev in evs:
        flood, base = windows(ig, ev)
        for w in ([flood] if flood else []) + base:
            for s in need:
                if wkey(s, w) not in c[s]:
                    need[s].add(w)
    need_near = [e for e in evs if _d(e) not in c["nbr"]["near"]]
    gs = {max(growing_seasons(ig, e)) for e in evs if growing_seasons(ig, e)}
    need_gs = {y for y in gs if str(y) not in c["nbr"]["gs"]}
    if any(need.values()) or need_near or need_gs:
        geom = ee.Geometry(region_4326.__geo_interface__)
        for s, wins in need.items():
            if wins:
                c[s].update(_reduce(geom, s, sorted(wins)))
        if need_near or need_gs:
            r = _nbr_recovery(geom, ig, need_near, need_gs)
            c["nbr"]["near"].update(r["near"])
            c["nbr"]["gs"].update(r["gs"])
        path.write_text(json.dumps(c))
    return c


def _ratio(c: dict, flood: str, base: list[str]):
    f = c.get(flood)
    b = [v for v in (c.get(k) for k in base) if v is not None]
    if f is None or not b or abs(np.mean(b)) < MIN_BASE:
        return np.nan, np.nan, len(b)
    return f / np.mean(b), f - np.mean(b), len(b)


def build(events: pd.DataFrame, P: dict, workers: int = 4) -> pd.DataFrame:
    """events (event_id, gage_id, fire_id, burst_start) -> event_id + COLS. Needs ee_init(); cache {veg}/"""
    from firepeaks.inputs import burn
    cache_dir = Path(P["veg"])
    cache_dir.mkdir(parents=True, exist_ok=True)
    ev = events[["event_id", "gage_id", "fire_id", "burst_start"]].copy()
    ev["fire_id"] = ev.fire_id.astype(str)
    ev["e"] = pd.to_datetime(ev.burst_start, utc=True).dt.tz_localize(None).dt.normalize()
    pr = burn.pairs(P).set_index(["gage_id", "fire_id"])
    import geopandas as gpd
    groups = {}
    for (g, f), sub in ev.groupby(["gage_id", "fire_id"]):
        if (g, f) not in pr.index:
            continue
        r = pr.loc[(g, f)]
        reg = gpd.GeoSeries([r.region], crs=burn.EQUAL_AREA).simplify(15).to_crs(4326).iloc[0]
        groups[(g, f)] = ((r.geom_hash, f), reg, pd.Timestamp(r.ig_date), list(sub.e))
    print(f"veg: {len(ev)} events, {len(groups)} (gage, fire) pairs", flush=True)

    def run(k):
        try:
            return k, pair_values(groups[k][0], groups[k][1], groups[k][2], groups[k][3], cache_dir)
        except Exception as ex:                                    # report and continue; a rerun fills gaps
            print("veg FAIL", *k, str(ex)[:200], flush=True)
            return k, None

    with ThreadPoolExecutor(workers) as ex:
        caches = dict(ex.map(run, groups))

    rows = []
    for r in ev.itertuples():
        o = dict.fromkeys(COLS, np.nan)
        c = caches.get((r.gage_id, r.fire_id))
        ig = groups[(r.gage_id, r.fire_id)][2] if (r.gage_id, r.fire_id) in groups else None
        flood, base = windows(ig, r.e) if ig is not None else (None, [])
        if c is not None and flood is not None:
            o["ratio_LAI_near"], _, o["n_base_lai"] = _ratio(c["lai"], wkey("lai", flood), [wkey("lai", w) for w in base])
            o["ratio_NDVI_near"], o["delta_NDVI_near"], o["n_base_ndvi"] = _ratio(
                c["ndvi"], wkey("ndvi", flood), [wkey("ndvi", w) for w in base])
        if c is not None and ig is not None:
            o["rf_nbr_near"] = (c["nbr"]["near"].get(_d(r.e)) or {}).get("rf_median", np.nan)
            gs = growing_seasons(ig, r.e)
            o["no_gs"] = float(not gs)
            o["rf_nbr_gs"] = 0.0 if not gs else (c["nbr"]["gs"].get(str(max(gs))) or {}).get("rf_median", np.nan)
        rows.append(dict(event_id=r.event_id, **o))
    out = pd.DataFrame(rows)
    print("veg coverage:", out[COLS].notna().sum().to_dict(), flush=True)
    return out
