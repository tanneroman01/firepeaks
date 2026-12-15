"""input step `statics`: per-polygon basin statics, one JSON per polygon. Definitions and reasons:
lab/experiments/feature-redefinitions/README.md.

    DRAIN_SQKM                    polygon area, EPSG:5070
    BAS_ELONGATION                feature_builders/terrain.elongation (outlet: common.outlet_on_basin)
    ELEV_*, RRMEAN, SLOPE_PCT,    feature_builders/terrain.terrain_stats (3DEP 10 m, native grid; Earth Engine)
    ASPECT_*
    STREAMS_KM_SQ_KM, STRAHLER_MAX, MAINSTEM_SINUOUSITY   feature_builders/hydrography.hydro_stats (NHDPlus V2)
    riparian_area_per, riparian_src                      feature_builders/riparian.riparian_stats (NHDPlus, DEM fill)
    SAND/SILT/CLAY_PCT_0_30, KSAT_MMH_0_30, soil_cover   feature_builders/soils.soil_stats (POLARIS; Earth Engine)

{statics}/<geom_hash>.json, {statics}/basins.csv (gage_id -> geom_hash). A part that fails (network) is retried on the
next run; the others are kept. Plan: python -m firepeaks.inputs.statics
"""
from __future__ import annotations

import json
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import geopandas as gpd
import pandas as pd

EQUAL_AREA = 5070
PARTS = ("shape", "terrain", "hydro", "riparian", "soils")
_NHD_LOCK = threading.Lock()     # one NHDPlus (NHGF) request stream at a time: be gentle with the service


def compute(part: str, g5, outlet5, g4326):
    from firepeaks.feature_builders import hydrography, soils, terrain
    if part == "shape":
        return dict(DRAIN_SQKM=g5.area / 1e6, BAS_ELONGATION=terrain.elongation(g5, outlet5))
    if part == "terrain":
        return terrain.terrain_stats(g5, outlet5)
    if part == "hydro":
        with _NHD_LOCK:
            return hydrography.hydro_stats(g5)
    if part == "riparian":
        from firepeaks.feature_builders import riparian
        with _NHD_LOCK:
            return riparian.riparian_stats(g5)
    if part == "soils":
        return soils.soil_stats(g4326.__geo_interface__)
    raise KeyError(part)


def run(cfg: dict, P: dict, dry: bool = False, b: gpd.GeoDataFrame | None = None) -> None:
    from firepeaks.ee_utils import ee_init
    from firepeaks.inputs.common import all_polygons, outlet_on_basin
    c = cfg["inputs"].get("statics", {})
    cache = Path(P["statics"])
    b = all_polygons(P) if b is None else b
    geo = b.drop_duplicates("geom_hash").reset_index(drop=True)

    def have(h) -> dict:
        f = cache / f"{h}.json"
        return json.loads(f.read_text()) if f.exists() and not c.get("overwrite") else {}

    todo = [(r, [p for p in PARTS if p not in have(r.geom_hash)]) for r in geo.itertuples()]
    todo = [(r, ps) for r, ps in todo if ps]
    print(f"   statics: {len(geo)} polygons, {len(todo)} with parts to compute "
          f"(Earth Engine terrain + soils, NHDPlus flowlines; ~10-60 s each)")
    if dry:
        return
    ee_init()
    cache.mkdir(parents=True, exist_ok=True)

    def one(item):
        r, parts = item
        g5 = gpd.GeoSeries([r.geometry], crs=4326).to_crs(EQUAL_AREA).make_valid().iloc[0]
        o5 = outlet_on_basin(g5, (r.outlet_lon, r.outlet_lat))
        out, fails = have(r.geom_hash), []
        for p in parts:
            try:
                out[p] = compute(p, g5, o5, r.geometry)
            except Exception as ex:                              # network / EE: keep the rest, retry next run
                fails.append(f"{p}: {str(ex)[:100]}")
        (cache / f"{r.geom_hash}.json").write_text(json.dumps(out, default=float))
        return r.gage_id, fails

    with ThreadPoolExecutor(c.get("workers", 4)) as ex:
        for k, (g, fails) in enumerate(ex.map(one, todo), 1):
            print(f"   [{k}/{len(todo)}] {g}" + (f" FAILED {fails}" if fails else ""), flush=True)

    reg = b[["gage_id", "geom_hash"]]
    if (cache / "basins.csv").exists():
        reg = pd.concat([pd.read_csv(cache / "basins.csv", dtype=str), reg])
    reg.drop_duplicates(["gage_id", "geom_hash"], keep="last").to_csv(cache / "basins.csv", index=False)


def load(P: dict) -> pd.DataFrame:
    """gage_id -> geom_hash + every cached static (parts not yet computed are absent / NaN)"""
    cache = Path(P["statics"])
    reg = pd.read_csv(cache / "basins.csv", dtype=str).drop_duplicates("gage_id", keep="last")
    rows = []
    for h in reg.geom_hash.unique():
        f = cache / f"{h}.json"
        if f.exists():
            j = json.loads(f.read_text())
            rows.append({"geom_hash": h, **{k: v for part in j.values() for k, v in part.items()}})
    return reg.merge(pd.DataFrame(rows), on="geom_hash", how="left").set_index("gage_id")


if __name__ == "__main__":
    from firepeaks.config import load as load_cfg
    cfg, P = load_cfg(None)
    run(cfg, P, dry=True)
