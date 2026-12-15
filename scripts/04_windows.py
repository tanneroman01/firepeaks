"""04: the storm window and rain burst for every counted peak (02_peaks: excluded == "").

window [R - tc_mult x Tc_Kirpich - search_back_h, peak], trimmed to the burst: first to last hour with wet_stat >=
wet_mm (firepeaks/window.py, config `windows:`; Stage D default: basin Mean >= 0.25 mm/h, 2 h search-back).
R = flow rise onset on hourly-max flow (post_fire_peaks.rise_start).

inputs   {s02}/peaks.parquet (+ peaks_literature.parquet if present), {iv_cache}, {s03} (03_precip.py), {tc_cache} (input step tc)
-> {s04}/windows.parquet   one row per counted peak:
       event_id, gage_id, fire_id, peak_time, peak_cfs, rise_time, rise_cfs, rise_at_limit (no trough within 120 h:
       R is uncertain), rise_h, tc_h, win_start / win_end (physical UTC), burst_start / burst_end (AORC stamps,
       hour-ending, naive UTC), duration_h, wet_hours, max_dry_run_h, win_hours, win_missing_h, rain_out_share
       (diagnostic: share of basin-mean rain in [S - 2(P - S), P] before the window), flag
   flag   "" ok | aorc_gap (some window hours missing; metrics still computed) | no_burst (no wet hour) | no_aorc |
          no_tc | no_rise | empty_window. Flagged rows stay in the table (lab rule: flag and drop, never delete).

python scripts/04_windows.py [config.yaml]
"""
from __future__ import annotations
import sys
import numpy as np
import pandas as pd
from firepeaks.config import load
import firepeaks.peaks as pk
import firepeaks.flow as flow
import firepeaks.window as window
from firepeaks.inputs.tc import load_tc
from firepeaks.precip import read_hourly

cfg, P = load(sys.argv[1] if len(sys.argv) > 1 else None)
W = cfg["windows"]
P["s04"].mkdir(parents=True, exist_ok=True)

peaks = pd.read_parquet(P["s02"] / "peaks.parquet")
lit = P["s02"] / "peaks_literature.parquet"                     # 02b_literature.py: date-only, no IV
if lit.exists():
    peaks = pd.concat([peaks, pd.read_parquet(lit)], ignore_index=True)
ev = peaks[peaks.excluded == ""]
tc = load_tc(P)
LOOK = pd.Timedelta(hours=pk.MAX_LOOKBACK_H + 24)

rows = []
for g, ge in ev.groupby("gage_id"):
    if (ge.source == "iv").any():                             # date-only peaks need no flow record
        q = flow.load_iv(g, P["iv_cache"], ge.peak_time.min() - LOOK, ge.peak_time.max() + pd.Timedelta(hours=1))
        qh = pk.hourly_max(q)
    try:
        hourly = read_hourly(P["s03"], g)
    except FileNotFoundError:
        hourly = None
    tch = float(tc.tc_kirpich_h.get(g, np.nan)) if len(tc) else np.nan
    for e in ge.itertuples():
        src = getattr(e, "source", "iv")
        if src != "iv":                                           # date-only peak (NWIS peak file, literature)
            base = dict(event_id=e.event_id, gage_id=g, fire_id=e.fire_id, peak_time=e.peak_time, peak_cfs=e.peak_cfs,
                        source=src, window_method="date_only" if not e.peak_time_known else "time_only",
                        rise_time=pd.NaT, rise_cfs=np.nan, rise_at_limit=np.nan, rise_h=np.nan, tc_h=tch)
            if hourly is None or hourly.empty:
                rows.append(base | dict(flag="no_aorc"))
                continue
            rows.append(base | window.date_window(hourly, e.peak_time, e.utc_offset_h, bool(e.peak_time_known), tch,
                                                  W["wet_stat"], W["wet_mm"], W["tc_mult"], W["search_back_h"],
                                                  W["date_rise_lead_h"], W["date_gap_h"]))
            continue
        R, qR, lim = pk.rise_start(qh, e.peak_time, e.peak_cfs)
        base = dict(event_id=e.event_id, gage_id=g, fire_id=e.fire_id, peak_time=e.peak_time, peak_cfs=e.peak_cfs,
                    source=src, window_method="rise_tc", rise_time=R, rise_cfs=qR, rise_at_limit=lim,
                    rise_h=(e.peak_time - R) / pd.Timedelta(hours=1) if pd.notna(R) else np.nan, tc_h=tch)
        if hourly is None or hourly.empty:
            rows.append(base | dict(flag="no_aorc"))
            continue
        rows.append(base | window.storm_window(hourly, e.peak_time, R, tch, W["wet_stat"], W["wet_mm"],
                                               W["tc_mult"], W["search_back_h"]))
    print(f"{g}: {len(ge)} peaks, Tc {tch:.2f} h, "
          f"flags {pd.Series([r.get('flag', '') for r in rows[-len(ge):]]).value_counts().to_dict()}", flush=True)

win = pd.DataFrame(rows)
win.to_parquet(P["s04"] / "windows.parquet")
ok = win[win.flag.isin(["", "aorc_gap"])]
print(f"\n04_windows: {len(win)} peaks; flags {win.flag.replace('', 'ok').value_counts().to_dict()}; "
      f"burst duration median {ok.duration_h.median():.0f} h, start median {ok.rise_h.median():.1f} h rise + "
      f"{ok.tc_h.median():.1f} h Tc before the peak")
