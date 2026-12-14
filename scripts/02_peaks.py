"""dfsadfd"""

import pandas as pd 
import numpy as np 
import geopandas as gpd
from pathlib import Path 
import yaml 
import firepeaks.pre_fire_peaks as pre 
import firepeaks.post_fire_peaks as post 
import firepeaks.flow as flow 
from firepeaks.snow_cover import SnowCover


# paths and config
REPO = Path(__file__).resolve().parents[1]  # path object to which we add child items
cfg = yaml.safe_load((REPO / "config/default.yaml").read_text()) #loads in defaults dict from yaml
P = {k: (REPO / v).resolve() for k, v in cfg["paths"].items()} # takes key k and appends item v then adds to PATH object
P["s02"].mkdir(parents = True, exist_ok = True)
C, F, FL = cfg["peaks"], cfg["fires"], cfg["filters"]


fires = pd.read_parquet(P["s01"] / "fires.parquet")
# fires.searched is already limited to ready pairs (flow cached and usable) by the study_set input step
sites = pd.read_parquet(P["s01"] / "sites.parquet")
area = sites.set_index("gage_id").area_km2
lon = pd.read_csv(P["flow_screen"] / "nwis_site_info.csv", dtype={"site_no": str}).set_index("site_no").dec_long_va


snow = SnowCover(cfg, P)       # daily basin snow cover from the `snow` input step ({snow_cache})

match = pd.Timedelta(days=C["nwis_match_days"]) # constant from config YAML 
now = pd.Timestamp.now(tz = "UTC") # for run logs 
pair_rows, peak_rows = [], []

for g, gf, in fires[fires.searched].groupby("gage_id"): 
    q = flow.load_iv(g, P["iv_cache"], C["record_start"], min(gf.search_end.max(), now)) 
    if q.dropna().empty: 
        print(f"{g}: no IV discharge on disk, skipped", flush= True)
        continue
    qh_all = post.hourly_max(q)
    ann_all = flow.annual_peaks(g, P["peak_cache"], fetch= False)
    ef = post.EventFilter(g, snow, FL["ac24_min"], FL["prom_min"], cfg["snow"]["require_ac24"])
    if not ef.has_snow: 
        print(f"{g}: no snow cover in {P['snow_cache']}, snowmelt filter not applied", flush= True)
    # water years whose NWIS annual peak is coded 5 (regulation) or 6 (diversion): flagged, not screened (2026-12-07)
    wy = ann_all.peak_dt.dt.year + (ann_all.peak_dt.dt.month >= 10)
    reg_wy = set(wy[ann_all.peak_cd.fillna("").str.contains("5|6")])
    masked = fires[(fires.gage_id == g) & (fires.burned_pct >= F["mask_min_percent"])]     # earlier fires to mask

    for f in gf.itertuples():
        prior = masked.loc[masked.ig_date < f.ig_date, "ig_date"].tolist()
        qpre = pre.pre_fire_record(q, f.ig_date, prior, C["recovery_years"])
        th = pre.pot_threshold(qpre, C["pot_rate"], C["min_sep_h"], C["trough_ratio"], C["min_years"])
        kw = dict(ef=ef, min_sep_h=C["min_sep_h"], trough_ratio=C["trough_ratio"])

        # pre-fire
        pk_pre = post.detect(qpre, th["q_thr"], qpre.index.min(), qpre.index.max(), qh=post.hourly_max(qpre), **kw)
        # post-fire
        t0, t1 = post.post_fire_period(f.ig_date, F["post_fire_yrs"])
        post_yrs = pre.record_years(q.loc[t0:t1])
        ev = post.detect(q, th["q_thr"], t0, t1, qh=qh_all, **kw).assign(source="iv", peak_time_known=True)
        # NWIS annual peaks the IV record cannot see (gaps, damaged gage), through the same snowmelt / crest filter
        rec, sup = post.nwis_gap_peaks(ann_all, q, qh_all, th["q_thr"], t0, t1, lon[g], ev, ef, match)
        ev.loc[sup, "excluded"] = "superseded_nwis"                  # IV saw only part of a recovered flood
        if len(rec):
            ev = pd.concat([ev, rec], ignore_index=True).sort_values("peak_time", ignore_index=True)
        ev = ev.assign(gage_id=g, fire_id=f.fire_id, ig_date=f.ig_date, q_thr=th["q_thr"],
                       regulated=[(t.year + (t.month >= 10)) in reg_wy for t in ev.peak_time],
                       event_id=[f"{g}_{f.fire_id}_{t:%Y%m%d%H%M}" for t in ev.peak_time],
                       days_since_fire=(ev.peak_time - t0).dt.total_seconds() / 86400)
        peak_rows.append(ev)

        kept = ev[ev.excluded == ""]
        ann = ann_all[(ann_all.peak_dt >= t0) & (ann_all.peak_dt <= t1)]
        caught = sum(len(kept) > 0 and (kept.peak_time - a).abs().min() <= match for a in ann.peak_dt)
        pair_rows.append(dict(
            gage_id=g, fire_id=f.fire_id, incid_name=f.incid_name, ig_date=f.ig_date, burned_pct=f.burned_pct,
            next_fire_overlaps=f.next_fire_overlaps, area_km2=area.get(g, np.nan), snow_data=ef.has_snow,
            prior_fires_masked=len(prior), q_thr=th["q_thr"], pot_rate=th["rate"], pre_years=th["record_years"],
            short_record=th["short_record"],
            pre_rate=(pk_pre.excluded == "").sum() / th["record_years"] if np.isfinite(th["q_thr"]) else np.nan,
            pre_removed_snowmelt=int((pk_pre.excluded == "snowmelt").sum()),
            pre_removed_minor_crest=int((pk_pre.excluded == "minor_crest").sum()),
            post_years_with_iv=post_yrs, n_peaks=len(kept),
            post_rate=len(kept) / post_yrs if post_yrs else np.nan,
            post_removed_snowmelt=int((ev.excluded == "snowmelt").sum()),
            post_removed_minor_crest=int((ev.excluded == "minor_crest").sum()),
            post_ros_suspect=int(kept.ros_suspect.sum()),
            nwis_annual=len(ann), nwis_caught=caught,
            nwis_recovered=int((ev.source == "nwis_peak").sum()),
            nwis_recovered_kept=int((kept.source == "nwis_peak").sum()),
            nwis_regulated=int(ann.peak_cd.fillna("").str.contains("6").sum())))
        print(f"{g} {f.fire_id}: thr {th['q_thr']:.0f} cfs, pre {th['record_years']:.1f} yr ({len(prior)} masked), "
              f"post {post_yrs:.2f} yr, {len(kept)} peaks ({len(ev) - len(kept)} excluded), "
              f"NWIS {caught}/{len(ann)}", flush=True)

pairs = pd.DataFrame(pair_rows)
peaks = pd.concat(peak_rows, ignore_index=True)
# one flood, several fires (a gage reburned within post_fire_yrs): the counted row belongs to the most recent fire
# that ignited before the peak; the others become excluded = "dup_fire" (kept, not deleted). Decided 2026-12-07
c = peaks[peaks.excluded == ""]
c = c[pd.to_datetime(c.ig_date, utc=True) <= c.peak_time]
keep = c.sort_values("ig_date").groupby(["gage_id", "peak_time"]).tail(1).index
peaks.loc[(peaks.excluded == "") & ~peaks.index.isin(keep), "excluded"] = "dup_fire"
n_unique = peaks[peaks.excluded == ""].groupby(["gage_id", "fire_id"]).size()
pairs["n_peaks_unique"] = [int(n_unique.get((g, f), 0)) for g, f in zip(pairs.gage_id, pairs.fire_id)]
pairs.to_parquet(P["s02"] / "pairs.parquet")
peaks.to_parquet(P["s02"] / "peaks.parquet")
print(f"\n{len(pairs)} pairs ({pairs.short_record.sum()} short pre-fire records, no threshold), "
      f"{(peaks.excluded == '').sum()} peaks counted, {(peaks.excluded == 'snowmelt').sum()} snowmelt and "
      f"{(peaks.excluded == 'minor_crest').sum()} minor crest excluded; "
      f"{((peaks.excluded == '') & peaks.ros_suspect).sum()} counted peaks flagged ros_suspect; "
      f"NWIS annual peaks caught {pairs.nwis_caught.sum()}/{pairs.nwis_annual.sum()}; "
      f"{pairs.nwis_recovered.sum()} recovered from the peak file where IV missed them "
      f"({pairs.nwis_recovered_kept.sum()} counted, the rest snowmelt / minor crest), "
      f"{(peaks.excluded == 'superseded_nwis').sum()} IV fragments superseded; "
      f"{(peaks.excluded == 'dup_fire').sum()} counted under an earlier overlapping fire -> dup_fire; "
      f"{((peaks.excluded == '') & peaks.regulated).sum()} counted peaks in code 5/6 water years (flag only)")