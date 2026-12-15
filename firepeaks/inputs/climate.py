"""input step `climate`: 1991-2020 climate normals for every polygon, from Earth Engine, batched over polygons.
Definitions and reasons: lab/experiments/feature-redefinitions/README.md; features in feature_builders/climate.py.

{climate}/prism.parquet          geom_hash -> ppt_01..ppt_12 (mm), tmean_01..tmean_12 (deg C): PRISM 1991-2020 monthly
                                 normals, 800 m (OREGONSTATE/PRISM/Norm91m, the 2020MM images: dataset M4 ppt / M5
                                 temperature, the current release; the 01..12 images are the superseded 2021 release)
{climate}/daily/<year>.parquet   geom_hash -> one water-and-energy year of daily sums, basin means:
    p_mm        Daymet V4 (1 km) precipitation
    snow_mm     the part falling as snow: each day's precipitation x snow share of its mean air temperature
                ((tmax + tmin) / 2), with the rain/snow ramp of the storm features (config storm_snow: rain_t50_c,
                rain_ramp_c), so the climatology and the storm phase use one partition
    wet_days    Daymet days with >= WET_DAY_MM (ETCCDI R1mm: a wet-day threshold robust to drizzle in gridded data)
    rh_sum      gridMET (4 km) daily mean relative humidity (rmin + rmax) / 2, summed (divide by n_days)
    eto_mm      gridMET ASCE grass-reference evapotranspiration (Penman-Monteith), the denominator of PPET_90
    n_days      gridMET days in the year
{climate}/gridmet/<year>.parquet daily gridMET basin means (geom_hash, date, pr mm, eto mm) for the years a polygon's
                                 events need (ignition year - 1 .. end of its post-fire search; literature: peak year - 1
                                 .. peak year), for PPET_90 (feature_builders/season.py)
{climate}/basins.csv             gage_id -> geom_hash registry

Each year is one Earth Engine reduction per batch of polygons; a year file only gains polygons not yet in it, so a new
polygon costs 30 small calls and nothing is recomputed. Plan: python -m firepeaks.inputs.climate
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import geopandas as gpd
import pandas as pd

YEARS = range(1991, 2021)
WET_DAY_MM = 1.0
PRISM = "OREGONSTATE/PRISM/Norm91m"
DAYMET = "NASA/ORNL/DAYMET_V4"
GRIDMET = "IDAHO_EPSCOR/GRIDMET"
SIMPLIFY_M = 30.0          # polygon outline simplification before upload; far below the 800 m - 4 km grids


def _fc(b: gpd.GeoDataFrame):
    import ee
    g = b.to_crs(5070).geometry.simplify(SIMPLIFY_M).to_crs(4326)
    return ee.FeatureCollection([ee.Feature(ee.Geometry(x.__geo_interface__), {"geom_hash": h})
                                 for x, h in zip(g, b.geom_hash)])


def _rows(fc, img, **kw) -> pd.DataFrame:
    import ee
    from firepeaks.ee_utils import get
    r = get(img.reduceRegions(collection=fc, reducer=ee.Reducer.mean(), tileScale=4, **kw))
    return pd.DataFrame([f["properties"] for f in r["features"]]).set_index("geom_hash")


def prism_image():
    import ee
    col = ee.ImageCollection(PRISM)
    bands = []
    for m in range(1, 13):
        im = ee.Image(col.filter(ee.Filter.eq("system:index", f"2020{m:02d}")).first())
        bands += [im.select("ppt").rename(f"ppt_{m:02d}"), im.select("tmean").rename(f"tmean_{m:02d}")]
    return ee.Image.cat(bands), ee.Image(col.first()).projection()


def year_image(year: int, t50: float, ramp: float):
    import ee
    lo = t50 - ramp / 2.0

    def daymet(im):
        p = im.select("prcp")
        t = im.select("tmax").add(im.select("tmin")).divide(2)
        rain = t.subtract(lo).divide(ramp).clamp(0, 1)
        return ee.Image.cat([p.rename("p_mm"), p.multiply(ee.Image(1).subtract(rain)).rename("snow_mm"),
                             p.gte(WET_DAY_MM).rename("wet_days")]).toFloat()

    def gridmet(im):
        rh = im.select("rmin").add(im.select("rmax")).divide(2)
        return ee.Image.cat([rh.rename("rh_sum"), im.select("eto").rename("eto_mm"),
                             ee.Image(1).rename("n_days")]).toFloat()

    s, e = f"{year}-01-01", f"{year + 1}-01-01"
    d = ee.ImageCollection(DAYMET).filterDate(s, e).map(daymet).sum()
    g = ee.ImageCollection(GRIDMET).filterDate(s, e).map(gridmet).sum()
    return d.addBands(g), ee.ImageCollection(DAYMET).first().projection()


def years_needed(cfg: dict, P: dict) -> dict[str, set[int]]:
    """geom_hash -> years of daily gridMET its events need: every year the event search covers (inputs.snow.years_needed,
    which follows config events.scope) plus the year before each, for the 90-day PPET_90 window"""
    from firepeaks.inputs.common import all_polygons
    from firepeaks.inputs.snow import years_needed as gage_years
    h = all_polygons(P).drop_duplicates("gage_id", keep="last").set_index("gage_id").geom_hash
    out: dict[str, set[int]] = {}
    for g, ys in gage_years(cfg, P).items():
        if g in h:
            out.setdefault(h[g], set()).update(set(ys) | {y - 1 for y in ys})
    lit = Path(P["literature"]) / "peaks.csv"
    if lit.exists():
        for g, d in pd.read_csv(lit)[["gage_id", "peak_date"]].itertuples(index=False):
            if g in h:
                out.setdefault(h[g], set()).update({pd.Timestamp(d).year - 1, pd.Timestamp(d).year})
    now = pd.Timestamp.now().year
    return {k: {y for y in v if 1979 <= y <= now} for k, v in out.items()}


def gridmet_year(fc, year: int) -> pd.DataFrame:
    """daily basin-mean pr and eto for every feature, one reduction (all days as bands)"""
    import ee
    from firepeaks.ee_utils import get
    col = ee.ImageCollection(GRIDMET).select(["pr", "eto"]).filterDate(f"{year}-01-01", f"{year + 1}-01-01")
    r = get(col.toBands().reduceRegions(collection=fc, reducer=ee.Reducer.mean(), scale=4000, tileScale=4))
    rows = []
    for f in r["features"]:
        pr = f["properties"]
        h = pr.pop("geom_hash")
        s = pd.Series(pr)
        k = s.index.str.rsplit("_", n=1)
        rows.append(pd.DataFrame({"geom_hash": h, "date": [i[0] for i in k], "band": [i[1] for i in k], "v": s.values}))
    d = pd.concat(rows).pivot_table(index=["geom_hash", "date"], columns="band", values="v").reset_index()
    d["date"] = pd.to_datetime(d.date, format="%Y%m%d")
    return d


def run_gridmet(cfg: dict, P: dict, geo: gpd.GeoDataFrame, cache: Path, batch: int, workers: int, dry: bool) -> None:
    need = years_needed(cfg, P)
    by_year: dict[int, list[str]] = {}
    for h, ys in need.items():
        if h in set(geo.geom_hash):
            for y in ys:
                by_year.setdefault(y, []).append(h)
    todo = {}
    for y, hs in by_year.items():
        f = cache / "gridmet" / f"{y}.parquet"
        have = set(pd.read_parquet(f, columns=["geom_hash"]).geom_hash) if f.exists() else set()
        if [h for h in hs if h not in have]:
            todo[y] = [h for h in hs if h not in have]
    print(f"   gridMET daily: {len(need)} polygons, {len(todo)} years to fetch "
          f"(~{sum(-(-len(v) // batch) for v in todo.values())} reductions)")
    if dry or not todo:
        return
    (cache / "gridmet").mkdir(parents=True, exist_ok=True)
    sub = geo.set_index("geom_hash")

    def one(y):
        hs = todo[y]
        new = pd.concat([gridmet_year(_fc(sub.loc[hs[i:i + batch]].reset_index()), y) for i in range(0, len(hs), batch)])
        f = cache / "gridmet" / f"{y}.parquet"
        old = pd.read_parquet(f) if f.exists() else None
        (new if old is None else pd.concat([old, new], ignore_index=True)).to_parquet(f)
        return y, len(hs)

    with ThreadPoolExecutor(workers) as ex:
        for y, k in ex.map(one, sorted(todo)):
            print(f"   gridMET {y}: {k} polygons", flush=True)


def load_gridmet(P: dict, geom_hash: str) -> pd.DataFrame:
    """daily pr, eto for one polygon, index date"""
    parts = [d[d.geom_hash == geom_hash] for d in
             (pd.read_parquet(f) for f in sorted((Path(P["climate"]) / "gridmet").glob("*.parquet")))]
    parts = [x for x in parts if len(x)]
    if not parts:
        return pd.DataFrame(columns=["pr", "eto"])
    return pd.concat(parts).set_index("date").sort_index()[["pr", "eto"]]


def run(cfg: dict, P: dict, dry: bool = False, b: gpd.GeoDataFrame | None = None) -> None:
    from firepeaks.ee_utils import ee_init
    from firepeaks.inputs.common import all_polygons
    c = cfg["inputs"].get("climate", {})
    cache = Path(P["climate"])
    b = all_polygons(P) if b is None else b
    geo = b.drop_duplicates("geom_hash")
    batch, workers = c.get("batch", 40), c.get("workers", 4)
    t50, ramp = cfg["storm_snow"]["rain_t50_c"], cfg["storm_snow"]["rain_ramp_c"]

    def missing(f: Path) -> list[str]:
        have = set(pd.read_parquet(f).index) if f.exists() else set()
        return [h for h in geo.geom_hash if h not in have]

    todo_p = missing(cache / "prism.parquet")
    todo_y = {y: missing(cache / "daily" / f"{y}.parquet") for y in YEARS}
    n_calls = -(-len(todo_p) // batch) + sum(-(-len(v) // batch) for v in todo_y.values())
    print(f"   climate: {len(geo)} polygons; PRISM normals for {len(todo_p)}, daily years "
          f"{sum(bool(v) for v in todo_y.values())}/{len(YEARS)} incomplete; ~{n_calls} Earth Engine reductions")
    if dry:
        run_gridmet(cfg, P, geo, cache, batch, workers, dry=True)
        return
    ee_init()
    cache.mkdir(parents=True, exist_ok=True)
    reg = b[["gage_id", "geom_hash"]]
    if (cache / "basins.csv").exists():
        reg = pd.concat([pd.read_csv(cache / "basins.csv", dtype=str), reg])
    reg.drop_duplicates(["gage_id", "geom_hash"], keep="last").to_csv(cache / "basins.csv", index=False)
    run_gridmet(cfg, P, geo, cache, batch, workers, dry=False)
    if not n_calls:
        return
    (cache / "daily").mkdir(parents=True, exist_ok=True)
    sub = geo.set_index("geom_hash")

    def chunks(hs):
        return [hs[i:i + batch] for i in range(0, len(hs), batch)]

    def save(f: Path, new: pd.DataFrame):
        old = pd.read_parquet(f) if f.exists() else None
        out = new if old is None else pd.concat([old, new[~new.index.isin(old.index)]])
        out.to_parquet(f)

    if todo_p:
        img, proj = prism_image()
        parts = [_rows(_fc(sub.loc[hs].reset_index()), img, crs=proj) for hs in chunks(todo_p)]
        save(cache / "prism.parquet", pd.concat(parts))
        print(f"   PRISM normals: {len(todo_p)} polygons", flush=True)

    def one_year(y):
        hs = todo_y[y]
        if not hs:
            return y, 0
        img, proj = year_image(y, t50, ramp)
        parts = [_rows(_fc(sub.loc[h].reset_index()), img, crs=proj, scale=1000) for h in chunks(hs)]
        save(cache / "daily" / f"{y}.parquet", pd.concat(parts))
        return y, len(hs)

    with ThreadPoolExecutor(workers) as ex:
        for y, k in ex.map(one_year, YEARS):
            if k:
                print(f"   {y}: {k} polygons", flush=True)



def load(P: dict) -> pd.DataFrame:
    """gage_id -> geom_hash + PRISM monthly normals + 1991-2020 totals of the daily sums (p_mm, snow_mm, wet_days,
    rh_sum, eto_mm, n_days summed over the years present, and n_years)"""
    cache = Path(P["climate"])
    reg = pd.read_csv(cache / "basins.csv", dtype=str).drop_duplicates("gage_id", keep="last").set_index("gage_id")
    prism = pd.read_parquet(cache / "prism.parquet")
    yrs = [pd.read_parquet(f).assign(n_years=1) for f in sorted((cache / "daily").glob("*.parquet"))]
    daily = pd.concat(yrs).groupby(level=0).sum()
    return reg.join(prism, on="geom_hash").join(daily, on="geom_hash")


if __name__ == "__main__":
    from firepeaks.config import load as load_cfg
    cfg, P = load_cfg(None)
    run(cfg, P, dry=True)
