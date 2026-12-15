"""input step `burn`: per (basin polygon, fire) burn severity from Landsat and the date the basin burned, from Earth
Engine. 

Pairs: every searched (gage, fire) of {s01}/fires.parquet (repeat-fires within +- repeat_fire_years 
(in the default.yaml) are tested, smaller burn area is dropped) + the literature (gage, fire) combos.
Region: basin polygon x the fire's perimeter (MTBS or NIFC: {candidates}/wildfires_5pct.gpkg, else the MTBS file).

severity (Landsat 5/7/8/9 C2 L2, 30 m, clear pixels; EPSG:5070 30 m grid)
    pre     median NBR of the two June-September seasons before ignition
    init    median NBR of clear scenes ignition + 30 .. + 121 d, filled per pixel from `ext` where empty
    ext     median NBR of the first June-September season starting after ignition 
    dNBR = pre - post;  RdNBR = dNBR / sqrt(|pre|) (pre floored at 0.001, to not inflate the ratio);  RBR = dNBR / (pre + 1.001)
    class breakpoints: Parks, Dillon & Miller (2014), pooled over all plots,
    no dNBR offset, CBI 0.1 / 1.25 / 2.25 -> unburned/low, low/moderate, moderate/high (values / 1000)
burn date (FIRMS MODIS active fire, ~1 km, Nov 2000 on): each pixel's first detection (confidence >= FIRMS_CONF)
    between ignition - 2 d and ignition + FIRMS_DAYS, as days after ignition; 10th / 50th / 90th percentile over the
    region's pixels, and the number of detected pixels
MTBS (variant, MTBS fires in the annual mosaics): pixel counts of thematic classes 1-6 in the region

Cache: {burn}/<geom_hash>_<fire_id>.json, and {burn}/pairs.csv (gage_id, fire_id, geom_hash, ig_date). Resumes.
Run: python -m firepeaks.inputs.burn
"""
from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import geopandas as gpd
import pandas as pd

EQUAL_AREA = 5070
PX_M2 = 900.0
THRESH = {"dnbr": (0.037, 0.188, 0.430), "rdnbr": (0.090, 0.336, 0.722), "rbr": (0.032, 0.135, 0.304)}
SENSORS = {"LANDSAT/LT05/C02/T1_L2": ("SR_B4", "SR_B5", "SR_B7"),
           "LANDSAT/LE07/C02/T1_L2": ("SR_B4", "SR_B5", "SR_B7"),
           "LANDSAT/LC08/C02/T1_L2": ("SR_B5", "SR_B6", "SR_B7"),
           "LANDSAT/LC09/C02/T1_L2": ("SR_B5", "SR_B6", "SR_B7")}
QA_BAD = (1 << 0) | (1 << 1) | (1 << 2) | (1 << 3) | (1 << 4) | (1 << 5) | (1 << 7)   # fill, cloud, shadow, snow, water
MTBS = "USFS/GTAC/MTBS/annual_burn_severity_mosaics/v1"
FIRMS_CONF = 30
FIRMS_DAYS = 150
SIMPLIFY_M = 15.0


# ------------------------------------------------------------------------------------------------ pairs
def pairs(P: dict) -> pd.DataFrame:
    """gage_id, fire_id, ig_date, geom_hash, region (EPSG:5070 basin x perimeter), basin_km2, burned_km2.
    Which fires: with config events.scope whole_record, EVERY fire >= fires.mask_min_percent at a study gage, because
    any of them can be the fire a post-fire event follows (events.attribute; fires the repeat-fire rule
    flagged included); with post_fire, the searched pairs only"""
    from firepeaks.config import load
    from firepeaks.inputs.common import all_polygons
    cfg = load()[0]
    b = all_polygons(P).to_crs(EQUAL_AREA).drop_duplicates("gage_id", keep="last").set_index("gage_id")
    f = pd.read_parquet(Path(P["s01"]) / "fires.parquet")
    if cfg.get("events", {}).get("scope") == "whole_record":
        f = f[f.burned_pct >= cfg["fires"]["mask_min_percent"]][["gage_id", "fire_id", "ig_date"]]
    else:
        f = f[f.searched][["gage_id", "fire_id", "ig_date"]]
    lit = Path(P["literature"]) / "peaks.csv"
    if lit.exists():
        lp = pd.read_csv(lit)[["gage_id", "fire_id", "ig_date"]].dropna().drop_duplicates(["gage_id", "fire_id"])
        f = pd.concat([f, lp], ignore_index=True)
    f["ig_date"] = pd.to_datetime(f.ig_date, utc=True, format="mixed").dt.tz_localize(None).dt.normalize()
    f["fire_id"] = f.fire_id.astype(str)
    f = f[f.gage_id.isin(b.index)].drop_duplicates(["gage_id", "fire_id"]).reset_index(drop=True)

    perim = gpd.read_file(Path(P["candidates"]) / "wildfires_5pct.gpkg", columns=["fire_id"]).to_crs(EQUAL_AREA)
    perim = perim.dissolve("fire_id").geometry
    need = sorted(set(f.fire_id) - set(perim.index))
    if need:
        m = gpd.read_file(P["mtbs"], columns=["Event_ID"]).rename(columns={"Event_ID": "fire_id"})
        m = m[m.fire_id.isin(need)].to_crs(EQUAL_AREA).dissolve("fire_id").geometry
        perim = pd.concat([perim, m])
    f = f[f.fire_id.isin(perim.index)].reset_index(drop=True)
    f["geom_hash"] = f.gage_id.map(b.geom_hash)
    basin = f.gage_id.map(b.geometry)
    f["region"] = [g.intersection(perim[k].buffer(0)) for g, k in zip(basin, f.fire_id)]
    f["basin_km2"] = [g.area / 1e6 for g in basin]
    f["burned_km2"] = [g.area / 1e6 for g in f.region]
    return f


# ------------------------------------------------------------------------------------------------ Earth Engine
def landsat(geom, start: str, end: str):
    import ee

    def prep(bands):
        def f(img):
            sr = img.select(list(bands), ["nir", "sw1", "sw2"]).multiply(0.0000275).add(-0.2)
            ok = img.select("QA_PIXEL").bitwiseAnd(QA_BAD).eq(0)
            return sr.normalizedDifference(["nir", "sw2"]).rename("nbr").toFloat().updateMask(ok)
        return f

    out = None
    for c, b in SENSORS.items():
        col = ee.ImageCollection(c).filterBounds(geom).filterDate(start, end).map(prep(b))
        out = col if out is None else out.merge(col)
    return out


def comp(col):
    """median, or a fully masked image when the window has no clear scene (merged in: see ../CLAUDE.md EE notes)"""
    import ee
    empty = ee.Image.constant(0).rename("nbr").toFloat().updateMask(0)
    return col.merge(ee.ImageCollection([empty])).median()


def windows(ig: pd.Timestamp) -> tuple[int, int]:
    pre_y = ig.year - 1 if ig.month < 10 else ig.year           # a fire after September: that summer was pre-fire
    ext_y = ig.year if ig < pd.Timestamp(ig.year, 6, 1) else ig.year + 1
    return pre_y, ext_y


def sev_stats(geom, pre, post) -> dict:
    import ee
    from firepeaks.config import get
    nb = pre.select("nbr")
    dn = nb.subtract(post.select("nbr"))
    idx = {"dnbr": dn, "rdnbr": dn.divide(nb.abs().max(0.001).sqrt()), "rbr": dn.divide(nb.add(1.001))}
    bands = [ee.Image.constant(1).rename("n_region"), dn.mask().rename("n_valid")]
    for k, im in idx.items():
        bands.append(im.rename(f"{k}_sum"))
        bands += [im.gte(t).rename(f"{k}_ge{i}") for i, t in enumerate(THRESH[k], 1)]
    img = ee.Image.cat([x.unmask(0) for x in bands]).toFloat()
    return get(img.reduceRegion(ee.Reducer.sum(), geom, crs=f"EPSG:{EQUAL_AREA}", scale=30, maxPixels=1e10, tileScale=4))


def burn_date(geom, ig: pd.Timestamp) -> dict:
    import ee
    from firepeaks.config import get
    t0 = ee.Date(ig.strftime("%Y-%m-%d"))

    def first(img):
        day = ee.Date(img.get("system:time_start")).difference(t0, "day")
        return ee.Image.constant(day).toFloat().rename("day").updateMask(img.select("confidence").gte(FIRMS_CONF))

    col = ee.ImageCollection("FIRMS").filterDate(t0.advance(-2, "day"), t0.advance(FIRMS_DAYS, "day")).map(first)
    img = col.merge(ee.ImageCollection([ee.Image.constant(0).toFloat().rename("day").updateMask(0)])).min()
    red = ee.Reducer.percentile([10, 50, 90]).combine(ee.Reducer.count(), sharedInputs=True)
    return get(img.reduceRegion(red, geom, scale=1000, maxPixels=1e9))


def mtbs_counts(geom, year: int) -> dict | None:
    import ee
    from firepeaks.config import get
    col = ee.ImageCollection(MTBS).filter(ee.Filter.eq("system:index", f"mtbs_CONUS_{year}"))
    if not get(col.size()):
        return None                                        # year not (yet) in the MTBS mosaics
    s = ee.Image(col.first()).select("Severity")
    img = ee.Image.cat([s.eq(c).unmask(0).rename(f"mtbs_{c}") for c in range(1, 7)]).toFloat()
    return get(img.reduceRegion(ee.Reducer.sum(), geom, crs=f"EPSG:{EQUAL_AREA}", scale=30, maxPixels=1e10, tileScale=4))


def pair_burn(r) -> dict:
    import ee
    g = gpd.GeoSeries([r.region], crs=EQUAL_AREA).simplify(SIMPLIFY_M).to_crs(4326).iloc[0]
    geom = ee.Geometry(g.__geo_interface__)
    ig = pd.Timestamp(r.ig_date)
    pre_y, ext_y = windows(ig)
    d = lambda t: t.strftime("%Y-%m-%d")
    pre = comp(landsat(geom, f"{pre_y - 1}-06-01", f"{pre_y - 1}-10-01").merge(
        landsat(geom, f"{pre_y}-06-01", f"{pre_y}-10-01")))
    ext = comp(landsat(geom, f"{ext_y}-06-01", f"{ext_y}-10-01"))
    early = comp(landsat(geom, d(ig + pd.Timedelta(days=30)), d(ig + pd.Timedelta(days=121))))
    out = dict(gage_id=r.gage_id, fire_id=r.fire_id, ig_date=d(ig), basin_km2=r.basin_km2, burned_km2=r.burned_km2,
               pre_y=pre_y, ext_y=ext_y, init=sev_stats(geom, pre, early.unmask(ext)), ext=sev_stats(geom, pre, ext),
               firms=burn_date(geom, ig) if ig >= pd.Timestamp("2000-11-01") else None,
               mtbs=mtbs_counts(geom, ig.year) if not r.fire_id.isdigit() else None)
    return out


# ------------------------------------------------------------------------------------------------ step
def run(cfg: dict, P: dict, dry: bool = False) -> None:
    from firepeaks.config import ee_init
    c = cfg["inputs"].get("burn", {})
    cache = Path(P["burn"])
    f = pairs(P)
    f = f[f.burned_km2 > 0]
    key = lambda r: cache / f"{r.geom_hash}_{r.fire_id}.json"
    todo = [r for r in f.itertuples() if c.get("overwrite") or not key(r).exists()]
    print(f"   burn: {len(f)} (polygon, fire) pairs, {len(todo)} to compute (Earth Engine, ~4 reductions each)")
    if dry:
        return
    ee_init()
    cache.mkdir(parents=True, exist_ok=True)
    f[["gage_id", "fire_id", "geom_hash", "ig_date"]].to_csv(cache / "pairs.csv", index=False)

    def one(r):
        try:
            key(r).write_text(json.dumps(pair_burn(r), default=float))
            return True
        except Exception as ex:                                  # report and continue; a rerun fills gaps
            print(f"   {r.gage_id} {r.fire_id} failed, not cached: {str(ex)[:160]}", flush=True)
            return False

    with ThreadPoolExecutor(c.get("workers", 4)) as ex:
        ok = list(ex.map(one, todo))
    print(f"   burn: {sum(ok)}/{len(todo)} pairs computed", flush=True)


def load(P: dict) -> pd.DataFrame:
    """one row per (gage_id, fire_id): the flattened cache json"""
    cache = Path(P["burn"])
    reg = pd.read_csv(cache / "pairs.csv", dtype=str)
    rows = []
    for r in reg.itertuples():
        f = cache / f"{r.geom_hash}_{r.fire_id}.json"
        if not f.exists():
            continue
        j = json.loads(f.read_text())
        row = {k: j[k] for k in ("ig_date", "basin_km2", "burned_km2", "pre_y", "ext_y")}
        # Was: gage_id and fire_id read from the json. Now: from pairs.csv. Why (2026-12-14 run): the cache is keyed on
        # geometry, so gages sharing a polygon (09183500 / 09183600) share one json that records only the gage that
        # computed it first; the second gage's row came back under the first one's id, duplicating that (gage, fire)
        # and multiplying its events 4,096-fold through the per-event merges in 06
        row |= dict(gage_id=r.gage_id, fire_id=r.fire_id, geom_hash=r.geom_hash)
        for w in ("init", "ext"):
            row |= {f"{w}_{k}": v for k, v in (j.get(w) or {}).items()}
        row |= {f"firms_{k}": v for k, v in (j.get("firms") or {}).items()}
        row |= {k: v for k, v in (j.get("mtbs") or {}).items()}
        rows.append(row)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    from firepeaks.config import load as load_cfg
    cfg, P = load_cfg(None)
    run(cfg, P, dry=True)
