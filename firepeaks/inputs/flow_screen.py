"""screen candidate basin-fire pairs on usable NWIS 15 min discharge, then pull and cache that discharge for later steps 

There are two sequential steps here, the second is more expensive: 

1. run_catalog 
    every candidate pair (flow_screen / pairs_checked.csv from the geometry step, geom_ok, min_km2 <= area <= max_km2) gets searched
    for its gages IV period of record
    usable_catalog when the record spans >= peaks.min_years before ignition (from peaks.record_start or pre_years_max) and 
                                         >= post_min_years of fires.post_fire_yrs window after ignition 
    first/last dates only, gaps arent identified here
    
2. run_pull 
    for pairs in """
#{flow_screen}/<pull_from> where <pull_flag>: every calendar year needed (pre-fire window through the
#    end of the post-fire window, within the gage's IV record) and the annual peak file. Then, on the downloaded data:
#        pre_years_data   days with data in the pre-fire window / 365.25
#        post_frac_data   share of post-fire-window days (to today) with data
#        ready            pre_years_data >= peaks.min_years and post_frac_data >= post_min_frac
#    -> {iv_cache}/<gage>/<year>.parquet, {peak_cache}/<gage>.rdb, {flow_screen}/pairs_ready.csv, sites_ready.csv
#The pre-fire numbers ignore earlier fires that 02_peaks masks out; 02_peaks applies min_years again after masking.


from __future__ import annotations 
import time 
import pandas as pd 
from firepeaks import flow 

#literals
# you can print literals in f strings with {{}} which keeps the object as plain text not the value of _
YEAR = pd.Timedelta(days = 365.25) # the ol leap year 

def candidate_pairs(P: dict, min_km2: float, max_km2: float) -> pd.DataFrame:
    """pairs on the vetted polygons (geometry step); basins that failed the geometry check are left out"""
    p = pd.read_csv(P["flow_screen"] / "pairs_checked.csv", dtype= {"site_no": str, "fire_id": str})
    bad = p[~p.geom_ok.astype(bool)]
    if len(bad):
        print(f"   geometry check removes {bad.site_no.nunique()} basins ({len(bad)} pairs)")
    p = p[p.geom_ok.astype(bool)].copy()
    p["fire_date"] = pd.to_datetime(p.fire_date, format = "mixed", utc=True).dt.tz_localize(None).dt.normalize()
    return p[(p.area_sqkm >= min_km2) & (p.area_sqkm <= max_km2)].reset_index(drop=True)

def windows(pairs: pd.DataFrame, record_start, post_years: float, pre_years_max) -> tuple[pd.Series, pd.Series]: 
    """start of the pre-fire window, end of the post_fire window, per-pair"""
    ig = pairs.fire_date
    pre0 = pd.Series(pd.Timestamp(record_start), index= pairs.index)
    if pre_years_max: 
        pre0 = pd.concat([pre0, ig - pre_years_max * YEAR], axis=1).max(axis = 1)
    return pre0, ig + post_years * YEAR


def funnel(m: pd.DataFrame, steps: list[str]) -> None:
    keep = pd.Series(True, index=m.index)
    print(f"   {'candidate pairs':22s} {len(m):6d} pairs {m.site_no.nunique():6d} basins")
    for s in steps:
        keep &= m[s].astype(bool)
        print(f"   {'+ ' + s:22s} {int(keep.sum()):6d} pairs {m.site_no[keep].nunique():6d} basins")


def run_catalog(cfg: dict, P: dict) -> pd.DataFrame:
    c, out = cfg["inputs"]["flow"], P["flow_screen"]
    out.mkdir(parents=True, exist_ok=True)
    pairs = candidate_pairs(P, c["min_km2"], c["max_km2"])
    cat = flow.iv_catalog(pairs.site_no.unique(), out / "iv_catalog.csv", c["catalog_batch"], pause=c["pause_s"])
    m = pairs.merge(cat, on="site_no", how="left")
    pre0, post1 = windows(m, cfg["peaks"]["record_start"], cfg["fires"]["post_fire_yrs"], c["pre_years_max"])
    b, e, ig = m.begin_date, m.end_date, m.fire_date
    m["has_iv"] = b.notna()
    pre = (ig - pd.concat([b, pre0], axis=1).max(axis=1)) / YEAR
    post = (pd.concat([e, post1], axis=1).min(axis=1) - pd.concat([b, ig], axis=1).max(axis=1)) / YEAR
    m["pre_years_cat"] = pre.clip(lower=0).where(m.has_iv, 0.0)
    m["post_years_cat"] = post.clip(lower=0).where(m.has_iv, 0.0)
    m["pre_ok"] = m.pre_years_cat >= cfg["peaks"]["min_years"]
    m["post_ok"] = m.post_years_cat >= c["post_min_years"]
    m["usable_catalog"] = m.has_iv & m.pre_ok & m.post_ok
    m.to_csv(out / "pairs_flow_catalog.csv", index=False)
    funnel(m, ["has_iv", "pre_ok", "post_ok"])
    return m


def run_pull(cfg: dict, P: dict) -> pd.DataFrame:
    c, out = cfg["inputs"]["flow"], P["flow_screen"]
    src = pd.read_csv(out / c["pull_from"], dtype={"site_no": str, "fire_id": str},
                      parse_dates=["fire_date", "begin_date", "end_date"])
    pairs = src[src[c["pull_flag"]].astype(bool)].reset_index(drop=True)
    pre0, post1 = windows(pairs, cfg["peaks"]["record_start"], cfg["fires"]["post_fire_yrs"], c["pre_years_max"])
    pairs["pre_start"], pairs["post_end"] = pre0, post1

    # years to fetch: the pair's screening window, or with events.scope whole_record the gage's whole 15-min record
    # from peaks.record_start (02_peaks then searches all of it; the screens below still use the pair windows)
    whole = cfg.get("events", {}).get("scope") == "whole_record"
    first = pd.Timestamp(cfg["peaks"]["record_start"]).year
    years: dict[str, set[int]] = {}
    for r in pairs.itertuples():
        y0 = max(first if whole else r.pre_start.year, r.begin_date.year)
        y1 = r.end_date.year if whole else min(r.post_end.year, r.end_date.year)
        years.setdefault(r.site_no, set()).update(range(y0, min(y1, pd.Timestamp.now().year) + 1))
    print(f"   {len(pairs)} pairs, {len(years)} gages, {sum(map(len, years.values()))} gage-years "
          f"(cached years are skipped)", flush=True)
    failed: list[tuple[str, int]] = []
    for i, (g, ys) in enumerate(sorted(years.items()), 1):
        t = time.time()
        n, bad = flow.pull_iv(g, ys, P["iv_cache"])
        failed += [(g, y) for y in bad]
        try:
            flow.annual_peaks(g, P["peak_cache"], fetch=True)
        except Exception as ex:
            print(f"      {g} peak file failed, skipped ({type(ex).__name__}); rerun to retry", flush=True)
        print(f"   [{i}/{len(years)}] {g}: {n} of {len(ys)} years fetched ({time.time() - t:.0f}s)", flush=True)
    if failed:
        print(f"   {len(failed)} gage-years failed and were not cached; rerun flow_pull to retry: {failed[:10]}")

    now = pd.Timestamp.now().normalize()
    pre_d, post_f = {}, {}
    for g, d in pairs.groupby("site_no"):
        q = flow.load_iv(g, P["iv_cache"])
        for r in d.itertuples():
            pre_d[r.Index] = flow.days_with_data(q, r.pre_start, r.fire_date) / 365.25
            post_f[r.Index] = flow.coverage(q, r.fire_date, min(r.post_end, now))
    pairs["pre_years_data"] = pd.Series(pre_d)
    pairs["post_frac_data"] = pd.Series(post_f)
    pairs["pre_data_ok"] = pairs.pre_years_data >= cfg["peaks"]["min_years"]
    pairs["post_data_ok"] = pairs.post_frac_data >= c["post_min_frac"]
    pairs["ready"] = pairs.pre_data_ok & pairs.post_data_ok
    pairs.to_csv(out / "pairs_ready.csv.tmp", index=False)        # atomic: other steps read this file while
    (out / "pairs_ready.csv.tmp").replace(out / "pairs_ready.csv") #   a long pull runs
    (pairs.groupby("site_no").agg(area_sqkm=("area_sqkm", "first"), n_pairs=("fire_id", "size"),
                                  n_ready=("ready", "sum"))
          .reset_index().rename(columns={"site_no": "gage_id"}).to_csv(out / "sites_ready.csv", index=False))
    funnel(pairs, ["pre_data_ok", "post_data_ok"])
    return pairs
