"""02: flood peaks on the 15-min record, through the snowmelt / minor-crest filters (post_fire_peaks.EventFilter).

config `events.scope` (decided 2026-12-14):
  whole_record   every peak over each study gage's whole cached record (from peaks.record_start), one POT threshold per
                 gage set on its UNBURNED record (every >= 5 % fire's first recovered_yrs masked; events.unburned_record),
                 each peak labelled with the fire it follows (events.attribute: phase pre / post / recovering /
                 recovered; fire_id on post peaks only). Recovering peaks (3-10 y after a fire) get
                 excluded = "recovering". The unburned record = pre-fire + >= fires.recovered_yrs after every fire.
                 -> {s02}/peaks.parquet (one row per peak, event_id <gage>_<UTC time>[_nwis]), gages.parquet (threshold, record,
                 counts per phase), pairs.parquet (per searched gage-fire pair: its post-fire window, the counted peaks
                 credited to it, NWIS annual peaks caught)
  post_fire      the original per-pair search: peaks only within post_fire_yrs of each searched fire, threshold from the
                 record before that fire (<= 20 yr). Kept to compare against; outputs go to the unsuffixed folders.
Excluded peaks are flagged (`excluded`), never dropped.

python scripts/02_peaks.py [config.yaml]
"""

import sys
import pandas as pd 
import numpy as np 
import geopandas as gpd
from pathlib import Path 
import yaml 
import firepeaks.pre_fire_peaks as pre 
import firepeaks.post_fire_peaks as post 
import firepeaks.flow as flow 
import firepeaks.events as events
from firepeaks.config import load
from firepeaks.snow_cover import SnowCover


# paths and config
cfg, P = load(sys.argv[1] if len(sys.argv) > 1 else None)        # paths resolved; s02/s04/s05/s06 carry the events.scope suffix (firepeaks/config.py)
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

def event_ids(prefix: str, ev: pd.DataFrame) -> list[str]:
    """<prefix><UTC peak time>, plus "_nwis" on a peak recovered from the NWIS peak file.
    Was: the time alone. Now: the source suffix. Why (2026-12-14 run): a recovered NWIS peak can fall on the very minute
    of the IV crest it supersedes (09484000, 1996-07-28 00:15 UTC: IV 1,200 cfs, NWIS 2,900 cfs at 17:15 MST), and
    both rows are kept (the IV one flagged superseded_nwis), so the time alone is not unique. IV ids are unchanged."""
    nwis = ev.source.eq("nwis_peak") if "source" in ev else pd.Series(False, index=ev.index)
    return [f"{prefix}{t:%Y%m%d%H%M}" + ("_nwis" if n else "") for t, n in zip(ev.peak_time, nwis)]


def whole_record() -> None:
    """every peak of each study gage's record, one threshold per gage, labelled with the fire it follows"""
    E = cfg["events"]
    start = pre.utc(C["record_start"])
    gage_rows, peak_rows, pair_rows = [], [], []
    for g in sorted(set(fires[fires.searched].gage_id)):
        gf = fires[fires.gage_id == g]                                # every >= 5 % fire at the gage, searched or not
        q = flow.load_iv(g, P["iv_cache"], start, now)
        if q.dropna().empty:
            print(f"{g}: no IV discharge on disk, skipped", flush=True)
            continue
        qh_all = post.hourly_max(q)
        ann_all = flow.annual_peaks(g, P["peak_cache"], fetch=False)
        ef = post.EventFilter(g, snow, FL["ac24_min"], FL["prom_min"], cfg["snow"]["require_ac24"])
        wy = ann_all.peak_dt.dt.year + (ann_all.peak_dt.dt.month >= 10)
        reg_wy = set(wy[ann_all.peak_cd.fillna("").str.contains("5|6")])
        qu = events.unburned_record(q, gf, F["recovered_yrs"], F["mask_min_percent"])     # pre + recovered flow only
        th = pre.pot_threshold(qu, C["pot_rate"], C["min_sep_h"], C["trough_ratio"], C["min_years"])
        kw = dict(ef=ef, min_sep_h=C["min_sep_h"], trough_ratio=C["trough_ratio"])
        t0, t1 = q.index.min(), q.index.max()
        ev = post.detect(q, th["q_thr"], t0, t1, qh=qh_all, **kw).assign(source="iv", peak_time_known=True)
        # NWIS annual peaks the IV record misses, only within the span the IV record covers: before the 15-min record
        # starts every annual peak would be "missed", and annual maxima alone are not a peaks-over-threshold sample
        rec, sup = post.nwis_gap_peaks(ann_all, q, qh_all, th["q_thr"], t0, t1, lon[g], ev, ef, match)
        ev.loc[sup, "excluded"] = "superseded_nwis"
        if len(rec):
            ev = pd.concat([ev, rec], ignore_index=True).sort_values("peak_time", ignore_index=True)
        ev = events.attribute(ev.assign(gage_id=g), gf, F["post_fire_yrs"], F["recovered_yrs"],
                              F["mask_min_percent"], E["fire_record_start"])
        # 3-10 years after a fire: neither burned (post) nor unburned (recovered); flagged, never modelled
        ev.loc[(ev.phase == "recovering") & (ev.excluded == ""), "excluded"] = "recovering"
        ev = ev.assign(q_thr=th["q_thr"], regulated=[(t.year + (t.month >= 10)) in reg_wy for t in ev.peak_time],
                       event_id=event_ids(f"{g}_", ev))
        peak_rows.append(ev)
        kept = ev[ev.excluded == ""]
        n = kept.phase.value_counts()
        gage_rows.append(dict(
            gage_id=g, area_km2=area.get(g, np.nan), snow_data=ef.has_snow, n_fires=len(gf), q_thr=th["q_thr"],
            pot_rate=th["rate"], unburned_years=th["record_years"], short_record=th["short_record"],
            iv_years=pre.record_years(q), iv_start=t0, iv_end=t1,
            **{f"n_{ph}": int(n.get(ph, 0)) for ph in events.PHASES},
            removed_minor_crest=int((ev.excluded == "minor_crest").sum()),
            removed_snow=int((ev.excluded == "snow").sum()),
            removed_no_snow_data=int((ev.excluded == "no_snow_data").sum()),
            nwis_recovered=int((ev.source == "nwis_peak").sum())))
        for f in gf[gf.searched].itertuples():
            a, b = post.post_fire_period(f.ig_date, F["post_fire_yrs"])
            mine = kept[(kept.fire_id == str(f.fire_id)) & (kept.phase == "post")]
            ann = ann_all[(ann_all.peak_dt >= a) & (ann_all.peak_dt <= b)]
            yrs = pre.record_years(q.loc[a:b])
            pair_rows.append(dict(
                gage_id=g, fire_id=f.fire_id, incid_name=f.incid_name, ig_date=f.ig_date, burned_pct=f.burned_pct,
                excluded=getattr(f, "excluded", ""), q_thr=th["q_thr"], post_years_with_iv=yrs, n_peaks=len(mine),
                post_rate=len(mine) / yrs if yrs else np.nan, nwis_annual=len(ann),
                nwis_caught=sum(len(mine) > 0 and (mine.peak_time - x).abs().min() <= match for x in ann.peak_dt)))
        print(f"{g}: thr {th['q_thr']:.0f} cfs on {th['record_years']:.1f} unburned yr, IV {t0:%Y}-{t1:%Y}, "
              f"{len(gf)} fires; counted pre {n.get('pre', 0)} post {n.get('post', 0)} recovered "
              f"{n.get('recovered', 0)} ({len(ev) - len(kept)} excluded, {int((ev.phase == 'recovering').sum())} "
              f"of them recovering)", flush=True)

    peaks = pd.concat(peak_rows, ignore_index=True)
    gages, pairs = pd.DataFrame(gage_rows), pd.DataFrame(pair_rows)
    dup = peaks.event_id.duplicated(keep=False)
    if dup.any():
        raise SystemExit(f"duplicate event_id: {peaks.loc[dup, 'event_id'].tolist()[:10]}")
    peaks.to_parquet(P["s02"] / "peaks.parquet")
    gages.to_parquet(P["s02"] / "gages.parquet")
    pairs.to_parquet(P["s02"] / "pairs.parquet")
    k = peaks[peaks.excluded == ""]
    print(f"\n02_peaks (whole record -> {P['s02']}): {len(gages)} gages ({int(gages.short_record.sum())} with < "
          f"{C['min_years']} unburned years: no threshold); {len(k)} peaks counted, by phase "
          f"{k.phase.value_counts().to_dict()}; {int((k.n_fires_window >= 2).sum())} within the window of 2+ fires; "
          f"{int((~k.fire_history_known).sum())} before the fire record starts; excluded "
          f"{peaks.excluded[peaks.excluded != ''].value_counts().to_dict()}; "
          f"{int(gages.removed_no_snow_data.sum())} removed for NO snow data (run the snow step for the whole-record "
          f"years first); {int((k.regulated).sum())} in code 5/6 water years (flag)")


if cfg["events"]["scope"] == "whole_record":
    whole_record()
    raise SystemExit(0)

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
                       event_id=event_ids(f"{g}_{f.fire_id}_", ev),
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