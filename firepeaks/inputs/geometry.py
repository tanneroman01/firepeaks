"""geometry check: one vetted polygon per candidate gage, and the fire pairs recomputed on it.

Runs after `candidates`, before `flow_catalog`. Reads the candidate pairs ({candidates}; the pre-2024-fix files in
{nldi_out} until the fires + pairs steps are rerun) and config/basin_corrections.csv.

    polygon     NLDI basin, or the GAGES-II polygon (paths.basins) where corrections say polygon_gagesii
    holes       interior rings are filled (an NLDI hole is a catchment missing from the merge, e.g. 4.4 km2 in
                05017500). fill_holes: false keeps them
    area check  area_err_pct = polygon area vs NWIS drain_area_va. NLDI polygons fail when |err| > area_max_err_pct;
                GAGES-II polygons are already vetted against DRAIN_SQKM, so their error is reported, not screened
    drop        corrections action `drop`
    pairs       burned % recomputed on every polygon that changed (filled or swapped); unchanged polygons keep the
                NLDI pair rows. Pairs >= candidates.min_pct are kept

-> {flow_screen}/basins_checked.gpkg  one row per gage: polygon_src, area_sqkm, nwis_km2, area_err_pct, holes_km2,
                                      geom_ok, geom_reason (failures are kept, flagged)
   {flow_screen}/pairs_checked.csv    the candidate pairs on the checked polygons, with geom_ok / geom_reason
   {flow_screen}/nwis_site_info.csv   NWIS site service (expanded): station name, location, drainage area. Cached
"""
from __future__ import annotations
from pathlib import Path
import geopandas as gpd
import pandas as pd
import shapely
from firepeaks import flow
from firepeaks.inputs.common import EQUAL_AREA, normalize_gage_id

SQMI_KM2 = 2.589988
REPO = Path(__file__).resolve().parents[2]


def site_info(sites, cache_file: Path, batch: int = 100) -> pd.DataFrame:
    """NWIS expanded site info (drain_area_va in sq mi), cached; only sites not yet asked are fetched"""
    cols = ["site_no", "station_nm", "dec_lat_va", "dec_long_va", "drain_area_va", "contrib_drain_area_va", "huc_cd"]
    have = pd.read_csv(cache_file, dtype=str) if cache_file.exists() else pd.DataFrame(columns=cols)
    todo = sorted(set(sites) - set(have.site_no))
    for i in range(0, len(todo), batch):
        txt = flow._get(flow.SITE_URL, {"format": "rdb", "sites": ",".join(todo[i:i + batch]),
                                        "siteOutput": "expanded", "siteStatus": "all"})
        t = flow._rdb(txt) if txt else pd.DataFrame(columns=cols)
        have = pd.concat([have, t.reindex(columns=cols)], ignore_index=True)
        print(f"   NWIS site info {min(i + batch, len(todo))}/{len(todo)}", flush=True)
    if todo:
        have.drop_duplicates("site_no").to_csv(cache_file, index=False)
    return have[have.site_no.isin(set(sites))]


def _fill(g):
    """drop interior rings, keep every exterior part"""
    if g.geom_type == "Polygon":
        return shapely.Polygon(g.exterior)
    if g.geom_type == "MultiPolygon":
        return shapely.MultiPolygon([shapely.Polygon(p.exterior) for p in g.geoms])
    return g


def _holes_km2(g) -> float:
    ps = g.geoms if g.geom_type == "MultiPolygon" else [g]
    return sum(shapely.Polygon(r).area for p in ps if p.geom_type == "Polygon" for r in p.interiors) / 1e6


def pairs_dir(P: dict) -> Path:
    """the candidates fires/pairs outputs: {candidates} once rerun with the 2024-gap fix, else the pre-fix {nldi_out}"""
    c = P.get("candidates")
    return c if c is not None and (c / "fire_basin_pairs_5pct.csv").exists() else P["nldi_out"]


def fires(P: dict, types: list[str], near) -> gpd.GeoDataFrame:
    """wildfire perimeters (EPSG 5070) that can touch `near`: every >= min_pct candidate fire (MTBS + NIFC) plus the
    full MTBS file, so a swapped polygon can pick up a fire no NLDI basin had"""
    cols = ["source", "fire_id", "fire_name", "fire_date", "fire_type", "geometry"]
    w = gpd.read_file(pairs_dir(P) / "wildfires_5pct.gpkg")[cols]
    mask = gpd.GeoSeries([near], crs=EQUAL_AREA).to_crs(4269).iloc[0]
    m = gpd.read_file(P["mtbs"], mask=mask)
    m = gpd.GeoDataFrame({"source": "MTBS", "fire_id": m.Event_ID, "fire_name": m.Incid_Name,
                          "fire_date": pd.to_datetime(m.Ig_Date), "fire_type": m.Incid_Type}, geometry=m.geometry)
    f = pd.concat([w.to_crs(EQUAL_AREA), m.to_crs(EQUAL_AREA)], ignore_index=True)
    f["fire_date"] = pd.to_datetime(f.fire_date, format="mixed")
    f = f[f.fire_type.isin(types)].drop_duplicates(["source", "fire_id"]).reset_index(drop=True)
    f["geometry"] = f.geometry.make_valid()
    return f


def pairs_on(b: gpd.GeoDataFrame, f: gpd.GeoDataFrame, min_pct: float) -> pd.DataFrame:
    """same columns as candidates.step_pairs, for the basins in b (EPSG 5070, site_no, area_sqkm)"""
    bi, fi = f.sindex.query(b.geometry, predicate="intersects")
    pieces = shapely.intersection(b.geometry.values[bi], f.geometry.values[fi])
    p = pd.concat([b.iloc[bi][["site_no", "area_sqkm"]].reset_index(drop=True),
                   f.iloc[fi][["source", "fire_id", "fire_name", "fire_date", "fire_type"]].reset_index(drop=True)],
                  axis=1)
    p["burned_sqkm"] = shapely.area(pieces) / 1e6
    p["pct_burned"] = 100 * p.burned_sqkm / p.area_sqkm
    return p[p.pct_burned >= min_pct]


def run(cfg: dict, P: dict) -> tuple[gpd.GeoDataFrame, pd.DataFrame]:
    c, cc, out = cfg["inputs"]["geometry"], cfg["inputs"]["candidates"], P["flow_screen"]
    out.mkdir(parents=True, exist_ok=True)
    corr = pd.read_csv(REPO / c["corrections"], dtype=str, comment="#").fillna("")
    act = corr.groupby("site_no").action.agg(set)
    why = corr.set_index(["site_no", "action"]).reason

    src = pairs_dir(P)
    print(f"   candidate pairs from {src}")
    p0 = pd.read_csv(src / "fire_basin_pairs_5pct.csv", dtype={"site_no": str, "fire_id": str})
    nl = gpd.read_file(src / "basins_5pct.gpkg")[["site_no", "geometry"]]
    swap = sorted(s for s, a in act.items() if "polygon_gagesii" in a)
    gi = gpd.read_file(P["polygons_gagesii"])
    gi["site_no"] = gi.GAGE_ID.map(normalize_gage_id)
    gi = gi[gi.site_no.isin(swap)].dissolve("site_no").reset_index()[["site_no", "geometry"]]
    if set(swap) - set(gi.site_no):
        print(f"   no GAGES-II polygon for {sorted(set(swap) - set(gi.site_no))}; NLDI kept")
    b = pd.concat([nl[~nl.site_no.isin(gi.site_no)].to_crs(EQUAL_AREA).assign(polygon_src="nldi"),
                   gi.to_crs(EQUAL_AREA).assign(polygon_src="gagesii")], ignore_index=True)
    b = gpd.GeoDataFrame(b, geometry="geometry", crs=EQUAL_AREA)
    b["geometry"] = b.geometry.make_valid()
    b["holes_km2"] = b.geometry.map(_holes_km2)
    if c["fill_holes"]:
        b["geometry"] = b.geometry.map(_fill)
    b["area_sqkm"] = b.area / 1e6

    info = site_info(b.site_no, out / "nwis_site_info.csv")
    nw = pd.to_numeric(info.set_index("site_no").drain_area_va, errors="coerce") * SQMI_KM2
    b["station_nm"] = b.site_no.map(info.set_index("site_no").station_nm)
    b["nwis_km2"] = b.site_no.map(nw)
    b["area_err_pct"] = 100 * (b.area_sqkm / b.nwis_km2 - 1)

    reasons = []
    for r in b.itertuples():
        x = []
        if "drop" in act.get(r.site_no, set()):
            x.append("dropped: " + why[(r.site_no, "drop")])
        if r.polygon_src == "nldi" and abs(r.area_err_pct) > c["area_max_err_pct"]:      # NaN compares False
            x.append(f"area {r.area_err_pct:+.0f}% vs NWIS")
        reasons.append("; ".join(x))
    b["geom_reason"] = reasons
    b["geom_ok"] = b.geom_reason == ""

    # pairs: NLDI rows where the polygon is unchanged, recomputed where it was filled or swapped
    changed = b[(b.polygon_src == "gagesii") | (b.holes_km2 > 0 if c["fill_holes"] else False)]
    f = fires(P, cc["wildfire_types"], changed.union_all())
    new = pairs_on(changed[["site_no", "area_sqkm", "geometry"]].reset_index(drop=True), f, cc["min_pct"])
    p = pd.concat([p0[~p0.site_no.isin(changed.site_no)], new], ignore_index=True)
    p["area_sqkm"] = p.site_no.map(b.set_index("site_no").area_sqkm)
    p = p.merge(b[["site_no", "polygon_src", "geom_ok", "geom_reason"]], on="site_no", how="inner")
    p = p.sort_values(["site_no", "fire_date"], kind="stable").reset_index(drop=True)

    b.to_crs(4326).to_file(out / "basins_checked.gpkg", driver="GPKG")
    p.to_csv(out / "pairs_checked.csv", index=False)
    print(f"   {len(b)} basins: {int(b.geom_ok.sum())} ok, {int((~b.geom_ok).sum())} flagged; "
          f"{int((b.holes_km2 > 0).sum())} had holes, {len(gi)} GAGES-II polygons swapped in")
    print(f"   {len(p)} pairs ({len(new)} recomputed on {len(changed)} changed polygons)")
    for r in b[~b.geom_ok].itertuples():
        print(f"     {r.site_no} {str(r.station_nm)[:40]:40s} {r.geom_reason}")
    return b, p
