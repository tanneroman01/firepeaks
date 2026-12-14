"""input step `nhdplus_attrs`: Wieczorek et al. NHDPlus V2 catchment attributes, area-weighted per basin polygon.

Now only the two grids with no better national source: the Wolock base-flow index (BFI_AVE) and topographic wetness
index (TOPWET). The climate normals and soils it used to carry were replaced on 2026-12-14 by better data
(lab/experiments/feature-redefinitions/README.md). Values are cached under the files' own names; feature_builders/
catchment.py names them. Run: scripts/001_build_inputs.py nhdplus_attrs; plan: python -m firepeaks.inputs.nhdplus_attrs
"""


from __future__ import annotations 
from pathlib import Path 
import pandas as pd 
import numpy as np 
import geopandas as gpd
from firepeaks.sites import EQUAL_AREA, geom_hash 
import io 
import zipfile
import requests 
import re
import shutil
import time


SB = "https://www.sciencebase.gov/catalog/item/{}?format=json"
MON = ["JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"]
NODATA_COLS = ("NODATA", "CAT_NODATA")

SOURCES: dict[str, dict] = {
    # Only the two grids with no better source remain here (2026-12-14, lab/experiments/feature-redefinitions):
    # climate normals moved to the `climate` step (PRISM / Daymet / gridMET 1991-2020), soils to `statics` (POLARIS)
    "BFI":     dict(item="5669a8e3e4b08895842a1d4f", file="BFI_CONUS.zip", cols={"CAT_BFI": "BFI"}),        # BFI_AVE
    "TWI":     dict(item="56f97be4e4b0a6037df06b70", file="TWI_CONUS.zip", cols={"CAT_TWI": "TWI"}),        # TOPWET
}


def download(item, name, dest, session) -> None: 
    """one sciencebase file -> dest (argument should be a path), raises if server answers with anything other than the file"""
    files = session.get(SB.format(item), timeout = 60).json().get("files", [])
    f = next((x for x in files if x["name"] == name), None)
    if f is None: 
        raise FileNotFoundError(f"{name} not listed in ScienceBase {item}")
    part = dest.with_suffix(dest.suffix + ".part")
    with session.get(f["downloadUri"], stream = True, timeout = 300) as r: 
        r.raise_for_status()
        if "html" in r.headers.get("content-type", ""): 
            raise PermissionError(f"{name}: sciencebase may want you to login or sum'thin, download it by hand to {dest}")
        with open(part, "wb") as out: 
            for chunk in r.iter_content(1 << 20): 
                out.write(chunk)  # flush the stream> 
    part.replace(dest)

def make_raw(raw: Path, seed: Path | None = None, dry: bool = False) -> dict[str, bool]: 
    """key means file is present, copies for 'seed' (the cache/) before downloading anything """
    raw.mkdir(parents= True, exist_ok= True)
    have, session = {}, requests.Session()
    for key, s in SOURCES.items(): 
        dest = raw / s["file"]
        if not dest.exists() and seed is not None and (seed / s["file"]).exists() and not dry: 
            shutil.copy2(seed / s["file"], dest)
        if not dest.exists() and not s.get("manual") and not dry: 
            print(f"downloading {s['file']}", flush= True)
            download(s["item"], s["file"], dest, session)
        have[key] = dest.exists() or (dry and seed is not None and (seed / s["file"]).exists())   # dry: seedable = present
    return have 

def _read(path: Path, cols: dict[str, str]) -> pd.DataFrame: 
    """COMID + the wanted columns + the nodata column (I havent yet verified the file format, this is gonna be buggy, need to figure out
    if we need a sciencebase login? )"""
    if path.suffix.lower() == ".zip": 
        with zipfile.ZipFile(path) as z: 
            raw = z.read(next(n for n in z.namelist() if n.lower().endswith(".txt")))
    else: 
        raw = path.read_bytes()
    head = raw[:2000].split(b"\n")[0].decode()
    sep = "," if head.count(",") else r"\s+"
    header = re.split(sep if sep == "," else r"\s+", head.strip())
    want = dict(cols)
    missing = [c for c in want if c not in header]
    if missing: 
        cand = [c for c in header if c.startswith("CAT_") and c not in NODATA_COLS]
        if len(missing) == 1 and len(cand) == 1: 
            want = {cand[0]: want.pop(missing[0]), **want}
        else: 
            raise KeyError(f"{path.name}: columns {missing} not in header {header[:12]}")
    nd = next((c for c in NODATA_COLS if c in header), None)
    use = ["COMID", *want] + ([nd] if nd else [])
    d = pd.read_csv(io.BytesIO(raw), sep=sep, usecols=use, engine = "c" if sep == "," else "python")
    d = d.rename(columns=want)
    d["nodata"] = d.pop(nd) if nd else 0.0
    return d 


def build_table(raw: Path, table: Path, have: dict[str, bool]) -> pd.DataFrame: 
    """build everything into one COMID-indexed parquet"""
    out = None
    for key, s in SOURCES.items(): 
        if not have[key]: 
            continue
        d = _read(raw / s["file"], s["cols"]).rename(columns={"nodata": f"nd_{key}"})
        out = d if out is None else out.merge(d, on = "COMID", how = "outer")
    out = out.replace(-9999, np.nan).set_index("COMID")
    out.to_parquet(table)
    return out 

def load_table(raw: Path, table: Path, have: dict[str, bool]) -> pd.DataFrame: 
    """rebuild the table here to skip unecessary re-fetch"""
    if table.exists(): 
        t = pd.read_parquet(table) 
        stale = any(have[k] and (f"nd_{k}" not in t or (raw / s["file"]).stat().st_mtime > table.stat().st_mtime)
                    for k, s in SOURCES.items())
        if not stale: 
            return t 
    return build_table(raw, table, have)

def catchment_weights(basin_4326) -> pd.DataFrame: 
    from firepeaks import nhgf                                  # the WMA GeoServer is gone (HTTP 410), 2026-12
    c = nhgf.features("catchmentsp", basin_4326.bounds, ["featureid"])
    if c.empty:
        return pd.DataFrame(columns=["COMID", "w_km2"])
    c = c.to_crs(EQUAL_AREA)
    b5 = gpd.GeoSeries([basin_4326], crs = 4326).to_crs(EQUAL_AREA).make_valid().iloc[0]
    w = c.geometry.make_valid().intersection(b5).area / 1e6
    out = pd.DataFrame({"COMID": c["featureid"].astype("int64").to_numpy(), "w_km2": w.to_numpy()})
    return out[out.w_km2 > 0].groupby("COMID", as_index= False).w_km2.sum()

def basin_values(w: pd.DataFrame, t: pd.DataFrame, area_km2: pd.Series) -> pd.DataFrame:
    """w: geom_hash, COMID, w_km2 for many basins -> one row per geom_hash, every value column of t"""
    x = w.join(t, on="COMID")
    out = {}
    for key, s in SOURCES.items():
        nd = f"nd_{key}"
        if nd not in t:
            continue
        ww = x.w_km2 * (1 - x[nd].fillna(100) / 100)          # COMIDs absent from the table weigh 0
        for col in s["cols"].values():
            ok = x[col].notna() & (ww > 0)
            num = (x[col] * ww).where(ok).groupby(x.geom_hash).sum(min_count=1)
            out[col] = num / ww.where(ok).groupby(x.geom_hash).sum(min_count=1)
    v = pd.DataFrame(out)
    v["n_cat"] = w.groupby("geom_hash").size()
    v["cat_cover"] = w.groupby("geom_hash").w_km2.sum() / area_km2.reindex(v.index)
    return v


# ------------------------------------------------------------------------------------------------ basins
def study_polygons(P: dict) -> gpd.GeoDataFrame:
    """gage_id, geom_hash, geometry (EPSG:4326): ready-pair gages + literature polygons (common.all_polygons)"""
    from firepeaks.inputs.common import all_polygons
    return all_polygons(P)[["gage_id", "geom_hash", "geometry"]]


# ------------------------------------------------------------------------------------------------ step
def run(cfg: dict, P: dict, dry: bool = False, b: gpd.GeoDataFrame | None = None) -> None:
    """b: basins (gage_id, geom_hash, geometry in EPSG:4326) instead of the study set + literature"""
    c = cfg["inputs"].get("nhdplus_attrs", {})
    cache = Path(P["nhdplus_attrs"])
    raw, wdir = cache / "raw", cache / "weights"
    seed = Path(c["seed_from"]) if c.get("seed_from") else None
    if seed is not None and not seed.is_absolute():
        seed = (Path(P["s01"]).parents[1] / seed).resolve()     # relative to the repo, like the paths block

    b = study_polygons(P) if b is None else b
    geo = b.drop_duplicates("geom_hash").set_index("geom_hash")
    todo = [h for h in geo.index if c.get("overwrite") or not (wdir / f"{h}.parquet").exists()]
    have = make_raw(raw, seed, dry=True)
    print(f"   nhdplus_attrs: {len(b)} gage ids, {len(geo)} polygons, {len(todo)} to weight (~1-3 s each); "
          f"sources present {sum(have.values())}/{len(have)}, to download "
          f"{[SOURCES[k]['file'] for k, v in have.items() if not v and not SOURCES[k].get('manual')]}")
    if dry:
        return

    have = make_raw(raw, seed)
    manual = [k for k, v in have.items() if not v and SOURCES[k].get("manual")]
    if manual:
        print(f"   WARNING: manual sources missing (ScienceBase login): {[SOURCES[k]['file'] for k in manual]}")
    t = load_table(raw, cache / "cat_attrs.parquet", have)

    wdir.mkdir(parents=True, exist_ok=True)
    for k, h in enumerate(todo, 1):
        t0 = time.time()
        try:
            w = catchment_weights(geo.geometry[h])
        except Exception as ex:                                   # network: skip, a rerun retries
            print(f"   [{k}/{len(todo)}] {geo.gage_id[h]} failed, not cached: {str(ex)[:120]}", flush=True)
            continue
        w.to_parquet(wdir / f"{h}.parquet")
        print(f"   [{k}/{len(todo)}] {geo.gage_id[h]}: {len(w)} catchments ({time.time() - t0:.1f}s)", flush=True)
        time.sleep(c.get("pause_s", 0.5))

    # values for every weighted polygon (cheap: recomputed in full each run, so a new source reaches every basin)
    files = {p.stem: p for p in wdir.glob("*.parquet")}
    w = pd.concat([pd.read_parquet(p).assign(geom_hash=h) for h, p in files.items()], ignore_index=True)
    area = gpd.GeoSeries(geo.geometry, crs=4326).to_crs(EQUAL_AREA).area / 1e6
    old_area = pd.Series(dtype=float)
    if (cache / "basin_values.parquet").exists():                 # keep the areas of polygons no longer in b
        old = pd.read_parquet(cache / "basin_values.parquet")
        old_area = (old.n_cat * 0 + old.get("area_km2", np.nan)).dropna()
    area = pd.concat([old_area, area])
    area = area[~area.index.duplicated(keep="last")]
    v = basin_values(w, t, area)
    v["area_km2"] = area.reindex(v.index)
    v.to_parquet(cache / "basin_values.parquet")

    reg = b[["gage_id", "geom_hash"]]
    if (cache / "basins.csv").exists():
        reg = pd.concat([pd.read_csv(cache / "basins.csv", dtype=str), reg])
    reg.drop_duplicates(["gage_id", "geom_hash"], keep="last").to_csv(cache / "basins.csv", index=False)
    low = v[v.cat_cover < 0.98]
    print(f"   nhdplus_attrs: {len(v)} polygons with values; cat_cover median {v.cat_cover.median():.3f}"
          + (f"; {len(low)} below 0.98 (check): {list(low.index[:5])}" if len(low) else ""))


def load(P: dict) -> pd.DataFrame:
    """gage_id -> cached basin values (last registered polygon), for feature_builders"""
    cache = Path(P["nhdplus_attrs"])
    reg = pd.read_csv(cache / "basins.csv", dtype=str).drop_duplicates("gage_id", keep="last")
    v = pd.read_parquet(cache / "basin_values.parquet")
    return reg.join(v, on="geom_hash").set_index("gage_id")


if __name__ == "__main__":
    from firepeaks.config import load as load_cfg
    cfg, P = load_cfg(None)
    run(cfg, P, dry=True)