"""one time pull of daily basin snow cover for every study basin, cached on disk. Nothing downstream calls the network;
thresholds, cloud handling and gap filling are applied later from the cache (firepeaks/snow_cover.py).

sources (both through Earth Engine, so one auth and one code path)
    modis    MODIS/061/MOD10A1 (Terra daily 500 m snow, C6.1), 2000-02-24 -> present. Observation.
             per day: n_px (all pixels), n_clear (NDSI_Snow_Cover unmasked = clear land retrieval; cloud, night, water
             are masked), n_snow (clear AND NDSI x100 >= NDSI_MIN), n_snow40 (clear AND >= 40, the C5 binary cut)
    daymet   NASA/ORNL/DAYMET_V4 swe (1 km daily, model), 1980 -> last Daymet year. Covers the pre-2000 record.
             per day: n_px, n_snow (swe >= SWE_MIN_MM), n_snow10 (swe >= 10 mm), swe_sum (sum of swe over pixels, mm)
Reductions are pixel sums inside the basin in the source's NATIVE projection (the native ee.Projection passed explicitly,
so no band of ee.Image.cat can push the reduction into WGS84; see ../CLAUDE.md Earth Engine notes).

basins  every gage with >= 1 ready pair: its vetted polygon ({flow_screen}/basins_checked.gpkg), keyed on geom_hash
        (the same polygons and hash study_set writes to {s01})
years   per gage, the union of its ready pairs' windows (pre_start -> post_end, flow_screen/pairs_ready.csv): the only
        years a peak can be searched in. Years outside a source's record are skipped.
cache   {snow_cache}/<source>/<geom_hash>/<year>.csv   date + the counts above. A year on disk is never fetched again,
        except the current year (incomplete). Re-running resumes.
        {snow_cache}/basins.csv   gage_id -> geom_hash, area_km2, so readers find the cache without the polygons
calls   one getInfo per (source, year, chunk of <= CHUNK basins); `python -m firepeaks.inputs.snow` prints the plan only

prerequisite: earthengine authenticate; EE_PROJECT in .env
"""

from __future__ import annotations
import sys
import time
from pathlib import Path
import pandas as pd
import geopandas as gpd
from firepeaks.sites import EQUAL_AREA, geom_hash

NDSI_MIN = 10          # MOD10A1 C6+ reports NDSI x 100 where snow is possible; n_snow40 keeps the C5 cut (0.40) too
SWE_MIN_MM = 1.0       # Daymet: a pixel "has snow" at >= 1 mm SWE; n_snow10 (>= 10 mm) is pulled too
SIMPLIFY_M = 100       # polygon simplification before upload (metres); the reduction is at 500 m / 1 km
CHUNK = 12             # basins per call: 366 days x 12 = 4392 features, under the 5000-element getInfo limit
RETRIES = 4
BAND = {"modis": "NDSI_Snow_Cover", "daymet": "swe"}   # the native grid each reduction runs on

SOURCES = {
    "modis": dict(col="MODIS/061/MOD10A1", first=pd.Timestamp("2000-02-24")),
    "daymet": dict(col="NASA/ORNL/DAYMET_V4", first=pd.Timestamp("1980-01-01")),
}


def basins(P: dict, gages) -> gpd.GeoDataFrame:
    """the vetted polygons of the given gages (geometry step), EPSG:4326, with geom_hash and area: the same polygons
    and hash the study_set step writes to {s01}, so this step does not depend on study_set having run"""
    b = gpd.read_file(P["flow_screen"] / "basins_checked.gpkg")
    b = b[b.site_no.isin(set(gages))].rename(columns={"site_no": "gage_id"})[["gage_id", "geometry"]]
    b = b.to_crs(4326).reset_index(drop=True)
    b["geom_hash"] = b.geometry.map(geom_hash)
    b["area_km2"] = b.to_crs(EQUAL_AREA).area / 1e6
    return b


def years_needed(P: dict, scope: str | None = None) -> dict[str, set[int]]:
    """gage -> calendar years its events need (capped at this year). Shared by the snow, aorc and climate steps.
    scope (default: config events.scope)
      whole_record  the gage's whole 15-min record from the NWIS catalog (begin_date -> end_date), from
                    peaks.record_start: 02_peaks searches all of it (decided 2026-12-14)
      post_fire     its ready pairs' windows (pre_start -> post_end), the original per-pair search"""
    from firepeaks.config import load
    cfg = load()[0]
    scope = scope or cfg.get("events", {}).get("scope", "post_fire")
    r = pd.read_csv(P["flow_screen"] / "pairs_ready.csv", dtype={"site_no": str})
    r = r[r.ready.astype(bool)]
    now = pd.Timestamp.now().year
    out: dict[str, set[int]] = {}
    if scope == "whole_record":
        first = pd.Timestamp(cfg["peaks"]["record_start"]).year
        for g, a, z in zip(r.site_no, pd.to_datetime(r.begin_date), pd.to_datetime(r.end_date)):
            out.setdefault(g, set()).update(range(max(a.year, first), min(z.year, now) + 1))
        return out
    for g, a, z in zip(r.site_no, pd.to_datetime(r.pre_start), pd.to_datetime(r.post_end)):
        out.setdefault(g, set()).update(range(a.year, min(z.year, now) + 1))
    return out


def ee_fc(b: gpd.GeoDataFrame):
    import ee
    s = b.to_crs(EQUAL_AREA).geometry.simplify(SIMPLIFY_M).to_crs(4326)
    return ee.FeatureCollection([ee.Feature(ee.Geometry(g.__geo_interface__), {"geom_hash": h})
                                 for g, h in zip(s, b.geom_hash)])


def daily_stack(source: str, img):
    """one image per day -> count bands, native-projection band first"""
    import ee
    if source == "modis":
        v = img.select("NDSI_Snow_Cover")
        clear = v.mask().gt(0).unmask(0)
        vv = v.unmask(0)
        return ee.Image.cat([vv.multiply(0).add(1).rename("n_px"),          # all pixels (from the native band)
                             clear.rename("n_clear"),
                             vv.gte(NDSI_MIN).And(clear).rename("n_snow"),
                             vv.gte(40).And(clear).rename("n_snow40")])
    s = img.select("swe")
    has = s.mask().gt(0).unmask(0)
    ss = s.unmask(0)
    return ee.Image.cat([has.rename("n_px"), ss.gte(SWE_MIN_MM).And(has).rename("n_snow"),
                         ss.gte(10).And(has).rename("n_snow10"), ss.multiply(has).rename("swe_sum")])


def fetch_year(source: str, fc, year: int, proj) -> pd.DataFrame:
    """one (source, year, chunk) -> rows of geom_hash, date, counts. proj: the source's native ee.Projection (Daymet's
    Lambert grid has no EPSG code, only WKT, so pass the object, which carries its own transform)"""
    import ee
    col = ee.ImageCollection(SOURCES[source]["col"]).filterDate(f"{year}-01-01", f"{year + 1}-01-01")

    def per_day(img):
        d = img.date().format("YYYY-MM-dd")
        return daily_stack(source, img).reduceRegions(collection=fc, reducer=ee.Reducer.sum(), crs=proj) \
                                       .map(lambda f: f.set("date", d).setGeometry(None))
    for k in range(RETRIES):
        try:
            got = col.map(per_day).flatten().getInfo()["features"]
            return pd.DataFrame([f["properties"] for f in got])
        except Exception as ex:                                  # transient EE errors: back off and retry
            if k == RETRIES - 1:
                raise
            print(f"      retry {source} {year}: {str(ex)[:120]}", flush=True)
            time.sleep(30 * (k + 1))


def plan(P: dict, b: gpd.GeoDataFrame, need: dict[str, set[int]], last: dict[str, int]) -> dict[str, dict[int, list[str]]]:
    """source -> year -> geom_hashes still to fetch"""
    cache, now = Path(P["snow_cache"]), pd.Timestamp.now().year
    out = {}
    for source, meta in SOURCES.items():
        todo: dict[int, list[str]] = {}
        for g, h in zip(b.gage_id, b.geom_hash):
            for y in need.get(g, ()):
                if meta["first"].year <= y <= last[source] and (y >= now or not (cache / source / h / f"{y}.csv").exists()):
                    todo.setdefault(y, [])
                    if h not in todo[y]:
                        todo[y].append(h)
        out[source] = dict(sorted(todo.items()))
    return out


def n_calls(todo: dict[int, list[str]]) -> int:
    return sum(-(-len(h) // CHUNK) for h in todo.values())


def run(cfg: dict, P: dict, dry: bool = False, b=None, need=None) -> None:
    """b / need: basins (gage_id, geometry, geom_hash, area_km2) and gage -> years instead of the study set's"""
    import ee
    from firepeaks.config import ee_init
    ee_init()
    cache = Path(P["snow_cache"])
    if b is None:
        need = years_needed(P)
        b = basins(P, need)
    print(f"   {len(b)} basins with a ready pair, {sum(map(len, need.values()))} gage-years")

    proj, last = {}, {}
    for source, meta in SOURCES.items():                     # 1 call each: last image date
        col = ee.ImageCollection(meta["col"])
        proj[source] = ee.Image(col.first()).select(BAND[source]).projection()
        last[source] = pd.Timestamp(ee.Date(col.aggregate_max("system:time_start")).format("YYYY-MM-dd").getInfo()).year
    todo = plan(P, b, need, last)
    for s, t in todo.items():
        print(f"   {s}: {SOURCES[s]['first'].year}-{last[s]}, {len(t)} years, "
              f"{sum(map(len, t.values()))} basin-years, {n_calls(t)} calls to make")
    if dry:
        return

    cache.mkdir(parents=True, exist_ok=True)
    reg = b[["gage_id", "geom_hash", "area_km2"]]
    if (cache / "basins.csv").exists():
        reg = pd.concat([pd.read_csv(cache / "basins.csv", dtype={"gage_id": str}), reg])
    reg.drop_duplicates(["gage_id", "geom_hash"], keep="last").to_csv(cache / "basins.csv", index=False)

    geo = b.drop_duplicates("geom_hash").set_index("geom_hash")
    failed = []
    for source, t in todo.items():
        done, total = 0, n_calls(t)
        for y, hs in t.items():
            for i in range(0, len(hs), CHUNK):
                part = geo.loc[hs[i:i + CHUNK]].reset_index()
                t0 = time.time()
                try:
                    df = fetch_year(source, ee_fc(part), y, proj[source])
                except Exception as ex:
                    print(f"      {source} {y} chunk {i // CHUNK} failed, skipped ({str(ex)[:120]})", flush=True)
                    failed.append((source, y, i // CHUNK))
                    continue
                for h in part.geom_hash:                     # a basin with no rows still gets a file: not asked again
                    d = df[df.geom_hash == h].drop(columns="geom_hash") if len(df) else pd.DataFrame(columns=["date"])
                    out = cache / source / h / f"{y}.csv"
                    out.parent.mkdir(parents=True, exist_ok=True)
                    d.sort_values("date").to_csv(out.with_suffix(".tmp"), index=False)
                    out.with_suffix(".tmp").replace(out)     # never leaves a half-written year
                done += 1
                print(f"   [{done}/{total}] {source} {y}: {len(part)} basins, {len(df)} basin-days "
                      f"({time.time() - t0:.0f}s)", flush=True)
    if failed:
        print(f"   {len(failed)} calls failed and were not cached; rerun snow to retry: {failed[:10]}")


if __name__ == "__main__":                                   # python -m firepeaks.inputs.snow -> the plan, no pull
    from firepeaks.config import load
    cfg, P = load(sys.argv[1] if len(sys.argv) > 1 else None)
    run(cfg, P, dry=True)
