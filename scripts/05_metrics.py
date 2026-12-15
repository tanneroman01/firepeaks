"""05: storm metrics for every burst from 04_windows (flag "" or "aorc_gap"), from the per-cell hourly AORC.

  (i)  peak intensity (StormPeakInt_mmh, MI60) from the watershed MAXIMUM (wettest cell >= 0.5 inside, each hour)
  (ii) every other metric from the mean over the STORM FOOTPRINT (cells wet in >= 1 burst hour), including the
       storm_snow rain/snow split; definitions in firepeaks/aggregate.py and feature_builders/storm_snow.py

inputs   {s04}/windows.parquet, {s02}/peaks.parquet, {aorc_cells} (apcp; tmp for the rain fraction), {snow_cache}
-> {s05}/metrics.parquet   the windows table + metrics + storm_snow features + 02_peaks flags (snow_class,
                           ros_suspect, snow_frac, ac24, days_since_fire, q_thr) and, in whole-record scope, the
                           event's fire (phase, ig_date, fire_burned_pct, fire_excluded, n_fires_window, kept_fire_id,
                           fire_history_known; firepeaks/events.py). Events without a usable burst keep
                           their row with NaN metrics and their 04 flag; `metrics_note` says why a part is missing.

python scripts/05_metrics.py [config.yaml]
"""
from __future__ import annotations
import sys
import numpy as np
import pandas as pd
from firepeaks.config import load
from firepeaks.inputs import aorc
from firepeaks.precip import clean_precip
import firepeaks.aggregate as agg
import firepeaks.feature_builders.storm_snow as ss
import firepeaks.feature_builders.storm_geometry as sg
from firepeaks.inputs import flowdist
from firepeaks.snow_cover import SnowCover

cfg, P = load(sys.argv[1] if len(sys.argv) > 1 else None)
M, SS = cfg["metrics"], cfg["storm_snow"]
P["s05"].mkdir(parents=True, exist_ok=True)
H, D = pd.Timedelta(hours=1), pd.Timedelta(days=1)

win = pd.read_parquet(P["s04"] / "windows.parquet")
peaks = pd.read_parquet(P["s02"] / "peaks.parquet")
lit = P["s02"] / "peaks_literature.parquet"                   # 02b: literature peaks carry the same flags (04 reads both)
if lit.exists():
    peaks = pd.concat([peaks, pd.read_parquet(lit)], ignore_index=True)
peaks = peaks.set_index("event_id")
use = win[win.flag.isin(["", "aorc_gap"])]
snow = SnowCover(cfg, P) if M["storm_snow"] else None


def precip(folder, s, e):
    return clean_precip(aorc.read_precip(folder, s, e), fill=np.nan)


rows = []
for g, ge in use.groupby("gage_id"):
    try:
        folder = aorc.folder_for(g, P["aorc_cells"])
        w = aorc.read_cells(folder).frac
        fd = flowdist.load(folder)          # None until the flowdist input step has run: D1 NaN
    except (KeyError, FileNotFoundError):
        rows += [dict(event_id=e, metrics_note="no AORC cell set") for e in ge.event_id]
        continue
    for e in ge.itertuples():
        s, t, note = e.burst_start, e.burst_end, []
        try:
            p = precip(folder, s, t)
        except FileNotFoundError as ex:
            rows.append(dict(event_id=e.event_id, metrics_note=f"no AORC: {ex}"))
            continue
        try:
            pa = precip(folder, s - M["antecedent_days"] * D, s - H)
        except FileNotFoundError:
            pa = None
            note.append("antecedent outside the AORC years pulled")
        m, fp = agg.storm_metrics(p, w, pa, M["footprint_cell_mm"], cfg["precip"]["max_min_frac"])
        m |= sg.storm_geometry(p, w, fd)
        if snow is not None:
            m |= ss.pre_storm_snow(snow, g, s, t, SS["pre_lag_d"])
            try:
                tt = aorc.read_var(folder, "tmp", s - H, t)
                m |= ss.phase_from_arrays(p, tt, w, SS["rain_t50_c"], SS["rain_ramp_c"], fp=fp)
            except FileNotFoundError:
                note.append("no AORC temperature")
        rows.append(dict(event_id=e.event_id, **m, metrics_note="; ".join(note)))
    print(f"{g}: {len(ge)} bursts", flush=True)

met = pd.DataFrame(rows)
out = win.merge(met, on="event_id", how="left")
keep = [c for c in ("snow_class", "ros_suspect", "snow_frac", "ac24", "days_since_fire", "q_thr",
                    # whole-record scope (firepeaks/events.py): the fire each event follows
                    "phase", "ig_date", "fire_burned_pct", "fire_excluded", "n_fires_window", "kept_fire_id",
                    "fire_history_known", "regulated", "last_fire_id", "days_since_last_fire", "n_fires_recovery",
                    "swe_max_mm") if c in peaks]
out = out.join(peaks[keep], on="event_id")
if "rain_frac" in out:
    out["ros_event"] = (out.snow_pre_frac >= cfg["snow"]["frac_min"]) & (out.rain_frac >= SS["ros_rain_min"])
out.to_parquet(P["s05"] / "metrics.parquet")
ok = out.StormTotalPrecip_mm.notna() if "StormTotalPrecip_mm" in out else pd.Series(False, index=out.index)
print(f"\n05_metrics: {len(out)} events, {ok.sum()} with storm metrics; "
      f"median depth {out.StormTotalPrecip_mm.median():.1f} mm, MI60 {out.StormPeakInt_mmh.median():.1f} mm/h, "
      f"footprint {out.StormFootprintFrac.median():.2f}"
      + (f"; ros_suspect {int(out.ros_suspect.sum())}, ros_event {int(out.ros_event.sum())}" if "ros_event" in out
         else ""))
