"""Season and short-memory basin wetness, per event (lab/experiments/recovery-features: event season + PPET_90 added
+0.034 R2 under fire-cluster splits and explained most of the days-since-fire residual pattern).

    ev_sin, ev_cos   sin / cos of 2 pi x day-of-year / 365.25 of burst_start, in local standard time
    PPET_90          gridMET basin-mean precipitation / ASCE grass-reference ET, summed over the PPET_DAYS days that end
                     `gap_days` before the burst's local day (default 1: the 90 days before the burst's day); with
                     clip_at_ignition the window starts no earlier than ignition (the lab's definition: gap 8, clipped).
                     NaN when ET sums to 0 or the gridMET days are missing (`ppet_days` = days of data used, QC)

Data: the climate input step's daily gridMET cache (inputs/climate.py run_gridmet). Settings: config `season:`.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from firepeaks.inputs import climate as cache

PPET_DAYS = 90


def local_day(t_utc, lon) -> pd.Series:
    """the burst's calendar day in local standard time (UTC offset round(lon / 15) h)"""
    t = pd.to_datetime(t_utc, utc=True)
    return (t + pd.to_timedelta(np.round(np.asarray(lon, float) / 15.0), unit="h")).dt.tz_localize(None).dt.normalize()


def event_features(events: pd.DataFrame, P: dict, lon: pd.Series, geom_hash: pd.Series,
                   gap_days: int = 1, clip_at_ignition: bool = False) -> pd.DataFrame:
    """events (event_id, gage_id, burst_start UTC, ig_date) -> event_id, ev_sin, ev_cos, PPET_90, ppet_days.
    lon, geom_hash: by gage_id"""
    e = events[["event_id", "gage_id", "burst_start", "ig_date"]].reset_index(drop=True)
    day = local_day(e.burst_start, e.gage_id.map(lon))
    a = 2 * np.pi * day.dt.dayofyear / 365.25
    out = pd.DataFrame({"event_id": e.event_id, "ev_sin": np.sin(a), "ev_cos": np.cos(a),
                        "PPET_90": np.nan, "ppet_days": 0})
    ig = pd.to_datetime(e.ig_date, utc=True).dt.tz_localize(None).dt.normalize()
    for g, idx in e.groupby("gage_id").groups.items():
        h = geom_hash.get(g)
        s = cache.load_gridmet(P, h) if h is not None else None
        if s is None or s.empty:
            continue
        for i in idx:
            end = day[i] - pd.Timedelta(days=gap_days)
            start = end - pd.Timedelta(days=PPET_DAYS - 1)
            if clip_at_ignition and pd.notna(ig[i]):
                start = max(start, ig[i])
            w = s.loc[start:end]
            out.loc[i, "ppet_days"] = len(w)
            if len(w) and w.eto.sum() > 0:
                out.loc[i, "PPET_90"] = w.pr.sum() / w.eto.sum()
    return out
