"""02b: literature-site peaks (input step `literature`) as date-only peak rows, through the same snowmelt filter as the
gaged peaks. No threshold: these are reported floods, entered as reported (q_thr NaN). No hydrograph, so ac24, dom48 and
prom_ratio are NaN: a snow-covered basin is classed snow_no_ac24 (kept, ros_suspect) unless require_ac24 is off, and
the minor-crest test cannot fire.

peak_time  local noon of the reported date, converted to UTC with the longitude's standard offset (round(lon / 15) h),
           peak_time_known False - the same convention as NWIS peak-file peaks with no time (post.nwis_gap_peaks)
inputs     {literature}/peaks.csv, {snow_cache}
-> {s02}/peaks_literature.parquet   columns as peaks.parquet (source "literature") + row_key, site, study, Qpeak_cms,
                                    area_km2_rep, polygon_reliable, peak_method. 04_windows reads it beside peaks.parquet.

python scripts/02b_literature.py [config.yaml]
"""
from __future__ import annotations
import sys
import pandas as pd
from firepeaks.config import load
import firepeaks.post_fire_peaks as post
from firepeaks.snow_cover import SnowCover

cfg, P = load(sys.argv[1] if len(sys.argv) > 1 else None)
FL = cfg["filters"]
pk = pd.read_csv(P["literature"] / "peaks.csv")
snow = SnowCover(cfg, P)
empty = pd.Series(dtype=float, index=pd.DatetimeIndex([], tz="UTC"))

rows = []
for g, gp in pk.groupby("gage_id"):
    ef = post.EventFilter(g, snow, FL["ac24_min"], FL["prom_min"], cfg["snow"]["require_ac24"])
    for r in gp.itertuples():
        t = pd.Timestamp(f"{r.peak_date} 12:00", tz="UTC") - pd.Timedelta(hours=r.utc_offset_h)
        f = ef.features(empty, t, float(r.peak_cfs))
        sc = ef.snow_class(f)
        ig = pd.Timestamp(r.ig_date, tz="UTC")
        rows.append(dict(peak_time=t, peak_cfs=float(r.peak_cfs), source="literature", utc_offset_h=r.utc_offset_h,
                         peak_time_known=False, nwis_peak_cd="") | f |
                    dict(excluded=ef.reason(f), snow_class=sc, ros_suspect=sc in ("rain_on_snow", "snow_no_ac24"),
                         gage_id=g, fire_id=r.fire_id, ig_date=ig, regulated=False, q_thr=float("nan"),
                         event_id=f"{g}_{r.fire_id}_{t:%Y%m%d%H%M}", days_since_fire=(t - ig).total_seconds() / 86400,
                         row_key=r.row_key, site=r.site, study=r.study, Qpeak_cms=r.Qpeak_cms,
                         area_km2_rep=r.area_km2_rep, polygon_reliable=r.polygon_reliable, peak_method=r.peak_method,
                         snow_data=ef.has_snow))

out = pd.DataFrame(rows)
# the same fire labels as whole-record gaged peaks (firepeaks/events.py). A literature peak is reported against one
# fire, so that fire is the one it follows; other fires at these ungaged sites are not searched
import firepeaks.events as events
lf = out[["gage_id", "fire_id", "ig_date"]].drop_duplicates(["gage_id", "fire_id"]).assign(burned_pct=100.0)
F = cfg["fires"]
out = events.attribute(out.drop(columns=["fire_id", "ig_date", "days_since_fire"]), lf, F["post_fire_yrs"], F["recovered_yrs"], 0.0,
    cfg["events"]["fire_record_start"]).assign(fire_burned_pct=float("nan"))
out.loc[(out.phase == "recovering") & (out.excluded == ""), "excluded"] = "recovering"
dup = out.event_id.duplicated(keep=False)
if dup.any():
    sys.exit(f"duplicate event_id (same polygon, fire and date): {out.loc[dup, ['row_key', 'site', 'event_id']]}")
out.to_parquet(P["s02"] / "peaks_literature.parquet")
print(f"02b_literature: {len(out)} peaks, {out.gage_id.nunique()} basins; counted {(out.excluded == '').sum()}, "
      f"excluded {out.excluded[out.excluded != ''].value_counts().to_dict()}; snow_class {out.snow_class.replace('', 'none').value_counts().to_dict()}; "
      f"no snow data {(~out.snow_data).sum()}")
