"""study set: turn {flow_screen}/pairs_ready.csv into the {s01} files 02_peaks reads
(replaces scripts/000_sites.py for the screened pool; the geometry step's vetted polygons, NLDI unless corrected).

sites.parquet / basins.gpkg   every gage with >= 1 ready pair: NLDI polygon, area_km2, geom_hash
fires.parquet                 EVERY >= 5% fire at those gages (earlier fires are needed to mask the pre-fire record);
                              searched = burned_pct >= fires.min_burned_pct AND the pair is ready AND the fire is
                              not excluded by the repeat-fire rule (sites.overlap_exclude: excluded = 'repeat_fire',
                              excluded_by; flagged rows stay in the file, they are still masked from pre-fire records)
gages with no searched pair left after the rule are dropped from sites.parquet / basins.gpkg (listed in the printout)
"""
from __future__ import annotations
import geopandas as gpd
import numpy as np
import pandas as pd
from firepeaks import sites as S


def run(cfg: dict, P: dict) -> None:
    out = P["s01"]
    out.mkdir(parents=True, exist_ok=True)
    r = pd.read_csv(P["flow_screen"] / "pairs_ready.csv", dtype={"site_no": str, "fire_id": str})
    r = r[r.ready.astype(bool)]
    gages, ready = set(r.site_no), set(zip(r.site_no, r.fire_id))

    p = pd.read_csv(P["flow_screen"] / "pairs_checked.csv", dtype={"site_no": str, "fire_id": str})
    p = p[p.site_no.isin(gages)]
    fires = pd.DataFrame({
        "gage_id": p.site_no, "fire_id": p.fire_id, "incid_name": p.fire_name, "source": p.source,
        "ig_date": pd.to_datetime(p.fire_date, format="mixed", utc=True).dt.normalize(),
        "burned_km2": p.burned_sqkm, "burned_pct": p.pct_burned})
    fires = S.search_periods(fires, cfg["fires"]["min_burned_pct"], cfg["fires"]["post_fire_yrs"])
    fires["searched"] &= np.array([(g, f) in ready for g, f in zip(fires.gage_id, fires.fire_id)], dtype=bool)
    n0, g0 = int(fires.searched.sum()), set(fires[fires.searched].gage_id)
    fires = S.overlap_exclude(fires, cfg["fires"]["repeat_fire_yrs"], cfg["fires"]["mask_min_percent"])
    fires["searched"] &= fires.excluded.eq("")
    gages = set(fires[fires.searched].gage_id)
    print(f"   repeat-fire rule: {int((fires.excluded == 'repeat_fire').sum())} fires flagged, searched pairs "
          f"{n0} -> {int(fires.searched.sum())}, gages {len(g0)} -> {len(gages)}; dropped {sorted(g0 - gages)}")

    b = gpd.read_file(P["flow_screen"] / "basins_checked.gpkg")
    b = b[b.site_no.isin(gages)].rename(columns={"site_no": "gage_id"})[["gage_id", "geometry"]].to_crs(4326).reset_index(drop=True)
    b["area_km2"] = b.to_crs(S.EQUAL_AREA).area / 1e6
    b["geom_hash"] = b.geometry.map(S.geom_hash)

    b.to_file(out / "basins.gpkg", driver="GPKG")
    b.drop(columns="geometry").to_parquet(out / "sites.parquet")
    fires.to_parquet(out / "fires.parquet")
    print(f"   {len(b)} basins, {len(fires)} gage-fire rows, {int(fires.searched.sum())} searched")
