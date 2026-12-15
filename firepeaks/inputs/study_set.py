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
import numpy as np
import pandas as pd
from firepeaks.inputs.common import screened_basins


def search_periods(fires: pd.DataFrame, min_burned_pct: float, years: float) -> pd.DataFrame: 
    """Mark which fires get a post-fire search, and flag overlapping post-fire periods"""
    f = fires.sort_values(by = ["gage_id", "ig_date"]).reset_index(drop = True)
    f["searched"] = f["burned_pct"] >= min_burned_pct  # create a boolean col
    f["search_start"] = f["ig_date"]
    f["search_end"] = f["ig_date"] + pd.DateOffset(years = int(years))
    nxt = f[f.searched].groupby("gage_id")["ig_date"].shift(-1) # keep searched (index bool = keep true) then find the next ig date for each gage 
    f["next_fire_overlaps"] = False # create a default fist, so not Nan for unsearched
    f.loc[f.searched, "next_fire_overlaps"] = nxt < f.loc[f.searched, "search_end"]  # use loc when selecting boolean mask, not wanting to drop False
    return f 

def overlap_exclude(fires: pd.DataFrame, years: float = 3.0, min_pct: float = 5.0) -> pd.DataFrame:
    """Repeat-fire rule (decided 2026-12-09, chains greedy 2026-12-11). At one gage, two fires that each burned
    >= min_pct of the basin and ignited less than `years` apart (either order) conflict. Per gage, greedily: the fire
    with the largest burned share is kept, every fire conflicting with a kept fire is excluded, then the largest
    still-undecided fire, and so on (ties: the earlier fire first). An excluded fire excludes nothing itself, so in a
    chain A(50%) - B(40%, A+2 yr) - C(30%, A+4 yr) A and C are kept and B is excluded.
    Fires below min_pct never conflict and are never excluded (they are still masked from pre-fire records if they
    reach fires.mask_min_percent).

    Returns a copy with `excluded` ('' or 'repeat_fire'; an existing non-empty reason is kept) and `excluded_by`
    (fire_id of the kept fire that excluded the row). Rows are flagged, never dropped."""
    f = fires.copy()
    f["excluded"] = f["excluded"].fillna("") if "excluded" in f else ""
    f["excluded_by"] = ""
    win = pd.Timedelta(days=365.25 * years)
    ig = pd.to_datetime(f["ig_date"], utc=True)
    for _, gf in f[f["burned_pct"] >= min_pct].groupby("gage_id"):
        if len(gf) < 2:
            continue
        kept: list = []
        for i in gf.assign(_ig=ig).sort_values(["burned_pct", "_ig"], ascending=[False, True]).index:
            hit = next((k for k in kept if abs(ig[i] - ig[k]) < win), None)
            if hit is None:
                kept.append(i)
            else:
                if f.at[i, "excluded"] == "":
                    f.at[i, "excluded"] = "repeat_fire"
                f.at[i, "excluded_by"] = f.at[hit, "fire_id"]
    return f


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
    fires = search_periods(fires, cfg["fires"]["min_burned_pct"], cfg["fires"]["post_fire_yrs"])
    fires["searched"] &= np.array([(g, f) in ready for g, f in zip(fires.gage_id, fires.fire_id)], dtype=bool)
    n0, g0 = int(fires.searched.sum()), set(fires[fires.searched].gage_id)
    fires = overlap_exclude(fires, cfg["fires"]["repeat_fire_yrs"], cfg["fires"]["mask_min_percent"])
    fires["searched"] &= fires.excluded.eq("")
    gages = set(fires[fires.searched].gage_id)
    print(f"   repeat-fire rule: {int((fires.excluded == 'repeat_fire').sum())} fires flagged, searched pairs "
          f"{n0} -> {int(fires.searched.sum())}, gages {len(g0)} -> {len(gages)}; dropped {sorted(g0 - gages)}")

    b = screened_basins(P, gages)[["gage_id", "geometry", "area_km2", "geom_hash"]]

    b.to_file(out / "basins.gpkg", driver="GPKG")
    b.drop(columns="geometry").to_parquet(out / "sites.parquet")
    fires.to_parquet(out / "fires.parquet")
    print(f"   {len(b)} basins, {len(fires)} gage-fire rows, {int(fires.searched.sum())} searched")
