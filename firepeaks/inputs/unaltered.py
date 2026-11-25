"""disturbance screen: keep basin-fire pairs whose flow is close to natural, a minimal proxy for the GAGES-II reference
criteria. Every pair must pass all four (thresholds in config inputs.unaltered):

    no_dams      total NID max storage of dams completed by the end of the post-fire window, as a depth over the basin
                 (acre-ft -> ML; ML/km2 = mm) <= dam_max_stor_mm
    low_imperv   mean Annual NLCD fractional impervious cover, fire year          < imperv_max_pct
    low_dev      Annual NLCD developed share (classes 22-24), fire year           < dev_max_pct
    few_canals   NHDPlus V2 canal/ditch + pipeline length / all flowline length   < canal_max_pct

Nested basins are allowed; `contains` lists the passing basins each passing basin holds (>= nest_min_frac of the smaller
one), for grouping in cross-validation. n_dams_all and n_major are recorded but not screened.
-> {flow_screen}/pairs_unaltered.csv"""

from __future__ import annotations 
import json, os, re, time, urllib.parse, urllib.request
from pathlib import Path
import geopandas as gpd
import pandas as pd
from shapely.geometry import mapping, shape
from firepeaks.sites import geom_hash      # one hash for every cache (set_precision + normalize)

NID_URL = "https://nid.sec.usace.army.mil/api/nation/gpkg"
NID_COLS = {"nidId": "nid_id", "name": "dam_name", "latitude": "lat", "longitude": "lon", "yearCompleted": "year_completed",
            "nidStorage": "storage_acft", "normalStorage": "normal_acft", "nidHeight": "height_ft",
            "primaryPurposeId": "purpose"}
ACFT_ML = 1.233482                   # acre-ft to megalitres; 1 ML/km2 = 1 mm of water over the basin (GAGES-II STOR units)
WFS = "https://api.water.usgs.gov/geoserver/wmadata/ows"
NLCD_IMP = "projects/sat-io/open-datasets/USGS/ANNUAL_NLCD/FRACTIONAL_IMPERVIOUS_SURFACE"
NLCD_LC = "projects/sat-io/open-datasets/USGS/ANNUAL_NLCD/LANDCOVER"
CANAL_FAMILIES = (336, 428)          # CanalDitch, Pipeline
EQUAL_AREA = 5070
YEAR = pd.Timedelta(days=365.25)


def basins(P: dict, sites) -> gpd.GeoDataFrame:
    """the vetted polygons from the geometry step"""
    b = gpd.read_file(P["flow_screen"] / "basins_checked.gpkg")
    b = b[b.site_no.isin(set(sites))][["site_no", "geometry"]].to_crs(4326).reset_index(drop=True)
    b["geom_hash"] = b.geometry.map(geom_hash)
    return b


def nested(b: gpd.GeoDataFrame, min_frac: float = 0.9) -> pd.Series:
    """{outer site_no: 'inner;inner'} for every basin that holds >= min_frac of a smaller basin in b"""
    g = b.to_crs(EQUAL_AREA).reset_index(drop=True)
    i, j = g.sindex.query(g.geometry, predicate="intersects")
    out: dict[str, list[str]] = {}
    for a, k in zip(i, j):
        ga, gk = g.geometry[a], g.geometry[k]
        if a == k or gk.area >= ga.area:
            continue
        if ga.intersection(gk).area >= min_frac * gk.area:
            out.setdefault(g.site_no[a], []).append(g.site_no[k])
    return pd.Series({s: ";".join(sorted(v)) for s, v in out.items()}, dtype=str)



def nid(cache: Path) -> gpd.GeoDataFrame:
    """the national NID as points, downloaded once. Uses the GeoPackage export: on 2026-11-23 the national CSV
    export held only 62,571 of the 92,512 dams (missing e.g. Del Valle, Soldier Creek, Lemolo, Painted Rocks).
    major = NID major dam: height >= 50 ft, normal storage >= 5,000 acre-ft, or max (NID) storage >= 25,000 acre-ft"""
    f = cache / "nid.gpkg"
    if not f.exists():
        cache.mkdir(parents=True, exist_ok=True)
        print("   downloading NID (national GeoPackage, ~80 MB, one request) ...", flush=True)
        req = urllib.request.Request(NID_URL, headers={"User-Agent": "firepeaks"})
        tmp = f.with_suffix(".gpkg.tmp")
        with urllib.request.urlopen(req, timeout=900) as r, open(tmp, "wb") as o:
            while chunk := r.read(1 << 20):
                o.write(chunk)
        os.replace(tmp, f)
    d = pd.DataFrame(gpd.read_file(f, columns=list(NID_COLS), ignore_geometry=True)).rename(columns=NID_COLS)
    for c in ("lat", "lon", "year_completed", "storage_acft", "normal_acft", "height_ft"):
        d[c] = pd.to_numeric(d[c], errors="coerce")
    d.loc[d.year_completed <= 0, "year_completed"] = float("nan")
    d["major"] = (d.height_ft >= 50) | (d.normal_acft >= 5000) | (d.storage_acft >= 25000)
    d = d.dropna(subset=["lat", "lon"])
    print(f"   NID {len(d)} dams ({int(d.major.sum())} major)")
    return gpd.GeoDataFrame(d, geometry=gpd.points_from_xy(d.lon, d.lat), crs=4326)


def dams_in_basins(b: gpd.GeoDataFrame, dams: gpd.GeoDataFrame) -> pd.DataFrame:
    """one row per (basin, dam) inside it"""
    j = gpd.sjoin(dams, b[["geom_hash", "geometry"]], predicate="within")
    return pd.DataFrame(j.drop(columns=["geometry", "index_right"]))



# ------------------------------------------------------------------ land cover (Annual NLCD, Earth Engine)

def _years(ic) -> dict[int, str]:
    """{year: system:index} from 4-digit years in the image ids (band/property names are not documented)"""
    out = {}
    for idx in ic.aggregate_array("system:index").getInfo():
        m = re.findall(r"(?<!\d)(19[89]\d|20\d\d)(?!\d)", idx)
        if m:
            out[int(m[0])] = idx
    if not out:
        raise RuntimeError("no year found in Annual NLCD image ids; inspect the collection and fix _years()")
    return out


def nlcd(b: gpd.GeoDataFrame, years: pd.Series, cache: Path, batch: int = 20) -> pd.DataFrame:
    """land-cover shares per (geom_hash, year). years: per-row year aligned with b. Cached per year"""
    import ee
    from firepeaks.config import ee_init
    ee_init()
    imp_ic, lc_ic = ee.ImageCollection(NLCD_IMP), ee.ImageCollection(NLCD_LC)
    imp_y, lc_y = _years(imp_ic), _years(lc_ic)
    lo, hi = max(min(imp_y), min(lc_y)), min(max(imp_y), max(lc_y))
    b = b.assign(year=years.clip(lo, hi).astype(int).values)
    parts = []
    for y, by in b.drop_duplicates(["geom_hash", "year"]).groupby("year"):
        f = cache / f"nlcd_{y}.csv"
        have = pd.read_csv(f) if f.exists() else pd.DataFrame(columns=["geom_hash"])
        todo = by[~by.geom_hash.isin(have.geom_hash)]
        if len(todo):
            imp = ee.Image(imp_ic.filter(ee.Filter.eq("system:index", imp_y[y])).first()).select(0)
            lc = ee.Image(lc_ic.filter(ee.Filter.eq("system:index", lc_y[y])).first()).select(0)
            imp, lc = imp.updateMask(imp.lte(100)), lc.updateMask(lc.neq(250))
            img = ee.Image.cat([imp.toFloat().rename("imperv"),                      # native band first (projection)
                                lc.gte(22).And(lc.lte(24)).toFloat().rename("dev"),
                                lc.gte(21).And(lc.lte(24)).toFloat().rename("dev_all"),
                                lc.eq(81).Or(lc.eq(82)).toFloat().rename("ag")])
            simp = todo.to_crs(EQUAL_AREA).simplify(30).to_crs(4326)               # payload size; 30 m = 1 pixel
            rows = []
            for i in range(0, len(todo), batch):
                fc = ee.FeatureCollection([ee.Feature(ee.Geometry(mapping(g)), {"geom_hash": h})
                                           for g, h in zip(simp.iloc[i:i + batch], todo.geom_hash.iloc[i:i + batch])])
                res = img.reduceRegions(fc, ee.Reducer.mean(), scale=30, tileScale=4).getInfo()
                rows += [r["properties"] for r in res["features"]]
                print(f"   NLCD {y}: {min(i + batch, len(todo))}/{len(todo)} basins", flush=True)
            new = pd.DataFrame(rows)
            new = pd.DataFrame({"geom_hash": new.geom_hash, "imperv_pct": new.get("imperv"),
                                "dev_pct": new.get("dev") * 100, "dev_all_pct": new.get("dev_all") * 100,
                                "ag_pct": new.get("ag") * 100})
            have = pd.concat([have, new], ignore_index=True)
            have.to_csv(f, index=False)
        parts.append(have[have.geom_hash.isin(by.geom_hash)].assign(nlcd_year=y))
    out = pd.concat(parts, ignore_index=True)
    return b[["geom_hash", "year"]].rename(columns={"year": "nlcd_year"}).merge(out, on=["geom_hash", "nlcd_year"],
                                                                                 how="left")


# ------------------------------------------------------------------ canals (NHDPlus V2)

def _wfs(layer: str, bounds, page: int = 2000) -> list[dict]:
    out, start = [], 0
    while True:
        q = dict(service="WFS", version="2.0.0", request="GetFeature", typeNames=f"wmadata:{layer}",
                 outputFormat="application/json", count=page, startIndex=start, propertyName="fcode,the_geom",
                 bbox=",".join(f"{v:.6f}" for v in bounds) + ",urn:ogc:def:crs:OGC:1.3:CRS84")
        req = urllib.request.Request(f"{WFS}?" + urllib.parse.urlencode(q), headers={"User-Agent": "firepeaks"})
        for k in range(4):                         # the service sometimes returns an error page; transient
            try:
                feats = [f for f in json.loads(urllib.request.urlopen(req, timeout=300).read().decode())["features"]
                         if f.get("geometry")]
                break
            except (ValueError, KeyError, OSError):
                if k == 3:
                    raise
                time.sleep(5 * (k + 1))
        out += feats
        if len(feats) < page:
            return out
        start += page


def flowline_km(geom, h: str, cache: Path) -> dict[str, float]:
    """km of NHDPlus V2 flowline inside the basin per FCode family (fcode // 100), cached on geometry"""
    f = cache / "canals" / f"{h}.json"
    if f.exists():
        return json.loads(f.read_text())
    feats = _wfs("nhdflowline_network", geom.bounds) + _wfs("nhdflowline_nonnetwork", geom.bounds)
    km: dict[str, float] = {}
    if feats:
        g = gpd.GeoDataFrame({"fam": [int(x["properties"].get("fcode") or 0) // 100 for x in feats]},
                             geometry=[shape(x["geometry"]) for x in feats], crs=4326).to_crs(EQUAL_AREA)
        basin = gpd.GeoSeries([geom], crs=4326).to_crs(EQUAL_AREA).iloc[0]
        g["km"] = g.geometry.intersection(basin).length / 1000
        km = {str(k): float(v) for k, v in g.groupby("fam").km.sum().items() if v > 0}
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(km))
    return km


def canals(b: gpd.GeoDataFrame, cache: Path) -> pd.DataFrame:
    rows = []
    for i, r in enumerate(b.drop_duplicates("geom_hash").itertuples(), 1):
        km = flowline_km(r.geometry, r.geom_hash, cache)
        tot = sum(km.values())
        can = sum(km.get(str(c), 0.0) for c in CANAL_FAMILIES)
        rows.append({"geom_hash": r.geom_hash, "flowline_km": tot, "canal_km": can,
                     "canal_pct": 100 * can / tot if tot else 0.0})
        if i % 50 == 0:
            print(f"   canals {i} basins", flush=True)
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ run

def check_gagesii(m: pd.DataFrame, P: dict) -> None:
    """basin-level agreement with the GAGES-II Ref / Non-ref class, where the gage is in GAGES-II"""
    f = P["gagesii_dir"] / "conterm_bas_classif.txt"
    if not f.exists():
        return
    c = pd.read_csv(f, dtype={"STAID": str}, encoding="latin1")[["STAID", "CLASS"]]
    s = m.groupby("site_no").unaltered.all().reset_index().merge(c, left_on="site_no", right_on="STAID")
    if len(s):
        print(f"\n   vs GAGES-II class ({len(s)} basins in GAGES-II):")
        print(pd.crosstab(s.CLASS.str.strip(), s.unaltered.map({True: "unaltered", False: "altered"})).to_string())


def run(cfg: dict, P: dict) -> pd.DataFrame:
    c, fs, cache = cfg["inputs"]["unaltered"], P["flow_screen"], P["disturbance"]
    cache.mkdir(parents=True, exist_ok=True)
    pairs = pd.read_csv(fs / "pairs_flow_catalog.csv", dtype={"site_no": str, "fire_id": str},
                        parse_dates=["fire_date", "begin_date", "end_date"])
    pairs = pairs[pairs.usable_catalog.astype(bool)].reset_index(drop=True)
    b = basins(P, pairs.site_no)
    missing = set(pairs.site_no) - set(b.site_no)
    if missing:
        print(f"   {len(missing)} sites have no basin polygon and fail: {sorted(missing)[:5]} ...")
    m = pairs.merge(b[["site_no", "geom_hash"]], on="site_no", how="left")
    m["post_end"] = m.fire_date + cfg["fires"]["post_fire_yrs"] * YEAR

    # dams: every NID dam completed by the end of the post-fire window (unknown year counts)
    d = dams_in_basins(b, nid(cache))
    dm = m[["geom_hash", "post_end"]].reset_index().merge(d, on="geom_hash", how="inner")
    dm = dm[dm.year_completed.isna() | (dm.year_completed <= dm.post_end.dt.year)]
    g = dm.groupby("index")
    m["n_dams_all"] = g.size().reindex(m.index, fill_value=0)
    m["n_major"] = g.major.sum().reindex(m.index, fill_value=0)
    m["dam_storage_acft"] = g.storage_acft.sum().reindex(m.index, fill_value=0.0)
    m["dam_ids"] = g.nid_id.agg(lambda s: ";".join(s.astype(str))).reindex(m.index, fill_value="")
    area = m.site_no.map(b.set_index("site_no").to_crs(EQUAL_AREA).area / 1e6)
    m["stor_mm"] = m.dam_storage_acft * ACFT_ML / area           # ML/km2 == mm

    # land cover in the fire year
    lb = m[["geom_hash"]].dropna().merge(b[["geom_hash", "geometry"]].drop_duplicates("geom_hash"), on="geom_hash")
    lb = gpd.GeoDataFrame(lb.assign(yr=m.loc[m.geom_hash.notna(), "fire_date"].dt.year.values), crs=4326)
    lc = nlcd(lb.drop(columns="yr"), lb.yr, cache, c["nlcd_batch"]).drop_duplicates(["geom_hash", "nlcd_year"])
    m["nlcd_year"] = m.fire_date.dt.year.clip(lc.nlcd_year.min(), lc.nlcd_year.max())
    m = m.merge(lc, on=["geom_hash", "nlcd_year"], how="left")

    # canals
    m = m.merge(canals(b, cache), on="geom_hash", how="left")

    m["no_dams"] = m.stor_mm.fillna(0) <= c["dam_max_stor_mm"]
    m["low_imperv"] = m.imperv_pct < c["imperv_max_pct"]
    m["low_dev"] = m.dev_pct < c["dev_max_pct"]
    m["few_canals"] = m.canal_pct < c["canal_max_pct"]
    flags = ["no_dams", "low_imperv", "low_dev", "few_canals"]
    m[flags] = m[flags].fillna(False).astype(bool)          # missing polygon / metric = fail
    m["unaltered"] = m[flags].all(axis=1)
    inner = nested(b[b.site_no.isin(m.site_no[m.unaltered])], c["nest_min_frac"])   # recorded, not screened
    m["contains"] = m.site_no.map(inner).fillna("").where(m.unaltered, "")
    m["reason"] = m[flags].apply(lambda r: ";".join(f for f in flags if not r[f]), axis=1)
    m.drop(columns=["post_end"]).to_csv(fs / "pairs_unaltered.csv", index=False)

    keep = pd.Series(True, index=m.index)
    print(f"   {'usable_catalog':14s} {len(m):6d} pairs {m.site_no.nunique():6d} basins")
    for f in flags:
        keep &= m[f]
        print(f"   {'+ ' + f:14s} {int(keep.sum()):6d} pairs {m.site_no[keep].nunique():6d} basins   "
              f"(alone fails {int((~m[f]).sum())})")
    check_gagesii(m, P)
    return m