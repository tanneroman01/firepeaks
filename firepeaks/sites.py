"""
Helper functions for sites_01.py. 
  
read_sites(df)       -> standard events table (timestamps) 
get_basins(events)   -> Geodataframe, one row per site with geometry, area, souce, geom_hash
search_windows()      -> one row per event: basin + window_start, window_end, window_src
build_windows()        -> calls the previous three functions in sequence



"""

from __future__ import annotations 
import hashlib
import numpy as np 
import pandas as pd 
import geopandas as gpd 
from shapely import set_precision

EQUAL_AREA = 5070
MTBS_COLS = ["Event_ID", "Incid_Name", "Incid_Type", "Ig_Date", "BurnBndAc"]

# guarding functions to help prevent date and id issues 

def normalize_gage_id(g) -> str | None:
    """takes gage ids and converts to strings, removes decimals, etc. pandas will read in gage id's as float"""
    if g is None or (isinstance(g, float) and np.isnan(g)):  #dont pass nans 
        return None
    s = str(g).strip().split(".")[0] # converts to string and splits, then indexes to the first item (removing decimals)
    return s.zfill(8) if len(s) < 8 else s


def load_basins(path, sites: pd.DataFrame, area_tolerance: float = 0.10) -> gpd.GeoDataFrame:   
    """ensure every site in sites.csv has a basin polygon, return flag if calc'd area is > area_tolerance * gagesii area in either direction"""
    g = gpd.read_file(path)
    g["gage_id"] = g["GAGE_ID"].map(normalize_gage_id)
    g = g[["gage_id", "geometry"]].merge(sites, on = "gage_id", how = "inner", validate="one_to_one")
    missing = set(sites.gage_id) - set(g.gage_id) 
    if missing: 
        raise ValueError(f"{len(missing)} sites have no polygon: {sorted(missing)[:10]}")
    g["area_km2"] = g.to_crs(EQUAL_AREA).area / 1e6 
    g["area_ratio"] = g["area_km2"] / g["drain_sqkm_gii"]
    g["area_flag"] = (g["area_ratio"] - 1).abs() > area_tolerance
    g["geom_hash"] = g.to_crs(4326).geometry.map(geom_hash)
    return g 

def fire_pairs(basins: gpd.GeoDataFrame, mtbs_path, wildfire_only: bool = True) -> pd.DataFrame: 
    """Every MTBS fire intersecting every basin, with burned share of the basin polygon"""
    import shapely
    b = basins.to_crs(EQUAL_AREA)[["gage_id", "area_km2", "geometry"]]
    mask = basins.to_crs(4269).union_all()               # read only parameters near a basin (the file is big!), MTBS is is NAD83, so mask in 4269
    f = gpd.read_file(mtbs_path, columns=MTBS_COLS, mask = mask).to_crs(EQUAL_AREA)
    if wildfire_only: 
        f = f[f["Incid_Type"].eq("Wildfire")]
    f["geometry"] = f.geometry.make_valid()
    j = gpd.sjoin(b, f, predicate="intersects", how = "inner")
    burned = shapely.intersection(j.geometry.values, f.geometry.loc[j["index_right"]].values) 
    return pd.DataFrame({
        "gage_id": j["gage_id"].values, 
        "fire_id": j["Event_ID"].values,
        "incid_name": j["Incid_Name"].values, 
        "ig_date": pd.to_datetime(j["Ig_Date"].values).tz_localize("UTC"),
        "burned_km2": shapely.area(burned) / 1e6,
        "burned_pct": 100 * shapely.area(burned) / 1e6 / j["area_km2"].values,
    })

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



def _to_utc(col: pd.Series, tz: str) -> pd.Series:
    """take a column of times and return them as time zone aware timestamps in UTC, times with no timezones are assumed to be 
    local time in the zone you pass as tz (should be IANA name)"""
    t = pd.to_datetime(col, errors='coerce', utc=True)
    if t.dt.tz is None: 
        t = t.dt.tz_localize(tz, ambiguous= "NaT", nonexistent="shift_forward")
    return t.dt.tz_convert("UTC") 


# events table 
def read_sites(df: pd.DataFrame, site_col: str = "site_id", gage_col: str | None = "gage_id",
               lat_col: str | None = "lat", lon_col: str | None = "lon",
               peak_col: str | None = "peak_time", start_col: str | None = None,
               end_col: str | None = None, tz: str = "UTC") -> pd.DataFrame:
    """Standardise an events table. Each row needs a gage ID or lat/lon, and a peak time or a
    start+end pair. A peak given as a date (any lit or field observation)  is flagged `peak_is_date` and widened
    to the whole day in search_windows()."""
    out = pd.DataFrame({"site_id": df[site_col].astype(str)})
    out["gage_id"] = df[gage_col].map(normalize_gage_id) if gage_col in df else None
    out["lat"] = df[lat_col].astype(float) if lat_col in df else np.nan
    out["lon"] = df[lon_col].astype(float) if lon_col in df else np.nan
    for name, col in (("peak_time", peak_col), ("start", start_col), ("end", end_col)):
        out[name] = _to_utc(df[col], tz) if col in df else pd.NaT
    raw = df[peak_col].astype(str) if peak_col in df else pd.Series("", index=df.index)
    out["peak_is_date"] = raw.str.fullmatch(r"\d{4}-\d{2}-\d{2}")
    out["event_id"] = out["site_id"] + "_" + out.groupby("site_id").cumcount().astype(str)

    no_loc = out["gage_id"].isna() & out[["lat", "lon"]].isna().any(axis=1)
    no_time = out["peak_time"].isna() & (out["start"].isna() | out["end"].isna())
    if no_loc.any() or no_time.any():
        bad = out.loc[no_loc | no_time, "event_id"].tolist()
        raise ValueError(f"{len(bad)} events lack a location or a usable time: {bad[:10]}")
    return out


# Basins, functions to cache given basins(already have) or pull basin geometries in input table is just a 
# list of sites 

def geom_hash(geom_4326, precision: float = 1e-6) -> str: 
    """stable hash of the polygon. Key every downstream cache on this, so that a re-delineated bsin 
    keeps its id"""
    return hashlib.sha1(set_precision(geom_4326, precision).normalize().wkb).hexdigest()[:12]
