"""input step `literature`: the ungaged literature sites (lab/experiments/literature-sites) as date-only peaks.

sites    results/literature_final.csv rows that are ready and not excluded (36 rows / 28 sites, 2026-12-07); polygon
         from results/site_basins.gpkg, fire from results/burn_features.csv (both keyed on row_key)
ids      gage_id = "lit_" + geom_hash: keyed on the polygon, never the site, so a re-delineated basin gets a new id
         (../CLAUDE.md literature rules). Rows of one site on one polygon share an id.
pulls    the same per-cell AORC, daily snow and Tc caches as the gaged basins, through those steps' run(b=..., need=...):
         years = each peak's calendar year, plus the year before for a peak in the first LEAD_DAYS days (antecedent
         rain and the snow look-back). Tc outlet = the site coordinate. NHDPlus does not resolve basins of a few km2:
         those get NaN Tc with a tc_note, and date_window then searches without a Tc lead (flag no_tc)
-> {literature}/basins.gpkg   gage_id, geom_hash, area_km2, site, geometry (EPSG:4326)
   {literature}/peaks.csv     one row per literature peak: row_key, gage_id, site, study, peak_date, peak_cfs,
                              Qpeak_cms, lat, lon, utc_offset_h, fire_id, fire_name, ig_date, burned_pct,
                              polygon_reliable, peak_method
02b_literature.py turns peaks.csv into date-only peak rows (source "literature") through the snowmelt filter.

python -m firepeaks.inputs.literature   -> the plan, nothing pulled or written
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import geopandas as gpd
from firepeaks.inputs.common import EQUAL_AREA, geom_hash

LIT = Path(__file__).resolve().parents[3] / "lab" / "experiments" / "literature-sites" / "results"
LEAD_DAYS = 14
CMS_TO_CFS = 35.3147


def load(lit: Path = LIT) -> tuple[gpd.GeoDataFrame, pd.DataFrame]:
    d = pd.read_csv(lit / "literature_final.csv")
    d = d[d.ready.astype(bool) & ~d.excluded.astype(bool)]
    poly = gpd.read_file(lit / "site_basins.gpkg").set_index("row_key")
    burn = pd.read_csv(lit / "burn_features.csv").set_index("row_key")
    missing = sorted(set(d.row_key) - set(poly.index))
    if missing:
        raise KeyError(f"literature rows with no polygon: {missing}")
    g = gpd.GeoSeries(poly.geometry.loc[d.row_key].values, crs=poly.crs).to_crs(4326)
    h = g.map(geom_hash).to_numpy()
    pk = pd.DataFrame(dict(
        row_key=d.row_key.values, gage_id=["lit_" + x for x in h], geom_hash=h, site=d.site.values, study=d.study.values,
        peak_date=pd.to_datetime(d.peak_date).dt.strftime("%Y-%m-%d").values, Qpeak_cms=d.Qpeak_cms.values,
        peak_cfs=d.Qpeak_cms.values * CMS_TO_CFS, area_km2_rep=d.area_km2_rep.values, lat=d.lat.values, lon=d.lon.values,
        utc_offset_h=np.round(d.lon.values / 15), peak_method=d.peak_method.values))
    b5 = burn.loc[d.row_key]
    pk["fire_id"] = b5.Event_ID.values
    pk["fire_name"] = b5.fire_name.values
    pk["ig_date"] = b5.Ig_Date.values
    pk["burned_pct"] = b5.MTBS_burnedarea_per.values
    pk["polygon_reliable"] = b5.polygon_reliable.values
    b = gpd.GeoDataFrame(dict(gage_id=pk.gage_id, geom_hash=h, site=pk.site), geometry=g.values, crs=4326)
    b = b.drop_duplicates("gage_id").reset_index(drop=True)
    b["area_km2"] = b.to_crs(EQUAL_AREA).area / 1e6
    return b, pk


def years_needed(pk: pd.DataFrame) -> dict[str, set[int]]:
    out: dict[str, set[int]] = {}
    for g, t in zip(pk.gage_id, pd.to_datetime(pk.peak_date)):
        out.setdefault(g, set()).update({t.year, (t - pd.Timedelta(days=LEAD_DAYS)).year})
    return out


def run(cfg: dict, P: dict, dry: bool = False) -> None:
    from firepeaks.inputs import aorc, snow
    from firepeaks.window import run_tc
    b, pk = load()
    need = years_needed(pk)
    print(f"   literature: {len(pk)} peaks, {pk.site.nunique()} sites, {len(b)} polygons, "
          f"{sum(map(len, need.values()))} basin-years")
    if not dry:
        out = Path(P["literature"])
        out.mkdir(parents=True, exist_ok=True)
        b.to_file(out / "basins.gpkg", driver="GPKG")
        pk.to_csv(out / "peaks.csv", index=False)
    aorc.run(cfg, P, dry, b=b, need=need)
    snow.run(cfg, P, dry, b=b, need=need)
    first = pk.drop_duplicates("gage_id").set_index("gage_id")
    run_tc(cfg, P, dry, b=b, outlets={g: (first.lon[g], first.lat[g]) for g in b.gage_id})


if __name__ == "__main__":
    from firepeaks.config import load as load_cfg
    cfg, P = load_cfg(sys.argv[1] if len(sys.argv) > 1 else None)
    run(cfg, P, dry=True)
