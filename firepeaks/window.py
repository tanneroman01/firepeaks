"""storm windows (04_windows): where to look for the rain that made each peak.

 peak first, then
    window   [R - tc_mult x Tc_Kirpich - search_back_h, P]   physical time (UTC)
             R = flow rise onset (post_fire_peaks.rise_start, hourly-max flow), P = the peak
             (rain starts about one Kirpich Tc before the flow rises: fitted multiplier 1.02 on 90 labelled bursts)
    burst    the window trimmed to its first and last WET hour: basin mean (or wettest cell, `wet_stat`) >= wet_mm.
             wet_mm is a constant (user, 2026-11-16: never basin- or storm-scaled) above RREDI's 0.1 mm in any cell.
             Settled in Stage D (lab/experiments/storm-window/stage_d.py, 2026-11-30): basin Mean >= 0.25 mm/h with
             search_back_h = 2 (R - Tc runs a median 1.1 h late, and trimming only moves the start later). On 90
             labelled bursts: start |error| mean 4.3 h, 53% within 1 h, bias 0 (Max >= 0.25, no search-back: 4.9 h,
             41%); chosen leave-one-gage-out at every gage. Basin mean >= 1 or wettest cell >= 2 cuts real rain.
AORC stamps are hour-ending: stamp t holds rain in [t - 1 h, t]. Window -> stamps: every stamp t with S < t <= P (an
hour that ends after the window start, and ends by the peak; rain in the hour straddling the peak is left out, as in
the pass 2 labels). burst_start / burst_end are STAMPS (first / last wet hour); physical burst = [start - 1 h, end].

Tc_Kirpich = 0.0667 L^0.77 S^-0.385 h  (L km, S m/m; Michailidi et al. 2018, Table 2)
    L      NHDPlus V2 mainstem: the outlet's level path clipped to the basin (feature_builders/hydrography)
    S      s_1085 = (z_85 - z_10) / (0.75 L): channel elevations at 10 % and 85 % of the mainstem from the outlet, each
           the MINIMUM of 3DEP 10 m within 60 m of the point (reads the channel, not the bank). Floor 1e-4.
    Same definitions as lab/experiments/storm-window/basin_attrs.py (which used 3DEP 30 m from the National Map).
    Network (NHDPlus WaterData + Earth Engine), so it is an input step: `python scripts/001_build_inputs.py tc`.
    Cache {tc_cache}/<geom_hash>.json per polygon, {tc_cache}/basins.csv gage -> geom_hash.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from firepeaks.time_util import naive as _naive

H = pd.Timedelta(hours=1)
EQUAL_AREA = 5070

# ------------------------------------------------------------------------------------------------ the window
def _longest_run(b: np.ndarray) -> int:
    best = cur = 0
    for x in b:
        cur = cur + 1 if x else 0
        best = max(best, cur)
    return best


def storm_window(hourly: pd.DataFrame, peak_time, rise_time, tc_h: float, wet_stat: str = "Mean",
                 wet_mm: float = 0.25, tc_mult: float = 1.0, search_back_h: float = 2.0) -> dict:
    """one event's window and burst. hourly: the basin's 03_precip summary (stamp-time index, columns Max / Mean ...).
    Returns physical window bounds, burst stamps and diagnostics; `flag` is "" or the reason there is no usable burst"""
    P, R = _naive(peak_time), _naive(rise_time)
    out = dict(win_start=pd.NaT, win_end=P, burst_start=pd.NaT, burst_end=pd.NaT, duration_h=np.nan,
               wet_hours=np.nan, max_dry_run_h=np.nan, win_hours=0, win_missing_h=0, rain_out_share=np.nan, flag="")
    if pd.isna(R):
        return out | dict(flag="no_rise")
    if not np.isfinite(tc_h):
        return out | dict(flag="no_tc")
    S = R - pd.Timedelta(hours=tc_mult * tc_h + search_back_h)
    out["win_start"] = S
    first = S.floor("h") + H                                      # first stamp ending after S
    want = pd.date_range(first, P.floor("h"), freq="h")           # stamps t with S < t <= P
    out["win_hours"] = len(want)
    if not len(want):
        return out | dict(flag="empty_window")
    h = hourly.reindex(want)
    stat = h[wet_stat]
    out["win_missing_h"] = int(stat.isna().sum())
    if stat.isna().all():
        return out | dict(flag="no_aorc")
    wet = (stat >= wet_mm).to_numpy()
    if not wet.any():
        return out | dict(flag="no_burst")
    i0, i1 = np.flatnonzero(wet)[[0, -1]]
    inner = wet[i0:i1 + 1]
    out.update(burst_start=want[i0], burst_end=want[i1], duration_h=float(i1 - i0 + 1), wet_hours=float(inner.sum()),
               max_dry_run_h=float(_longest_run(~inner)))
    # diagnostic: share of basin-mean rain over [S - 2 (P - S), P] that fell before the window
    span = P - S
    m = hourly["Mean"]
    before = m[(m.index > S - 2 * span) & (m.index <= S)].sum()
    inside = m.reindex(want).sum()
    out["rain_out_share"] = float(before / (before + inside)) if before + inside > 0 else np.nan
    if out["win_missing_h"]:
        out["flag"] = "aorc_gap"
    return out


def date_window(hourly: pd.DataFrame, peak_time, utc_offset_h: float, time_known: bool, tc_h: float,
                wet_stat: str = "Mean", wet_mm: float = 0.25, tc_mult: float = 1.0, search_back_h: float = 2.0,
                rise_lead_h: float = 24.0, gap_h: float = 6.0) -> dict:
    """storm window for a peak with no hydrograph (NWIS peak file, literature): no rise onset R, often no time.
    The peak lies in its local day [D0, D1) (UTC via utc_offset_h), or at peak_time when NWIS gives the time (D1 = P).
    Search [D0 - rise_lead_h - tc_mult x Tc - search_back_h, D1]; wet hours (wet_stat >= wet_mm) split into bursts at
    dry runs >= gap_h; the burst with the most rain (Mean) is the storm. Same output fields as storm_window, plus
    n_bursts and burst_mm. Rain after the peak on its own day cannot be told apart when the time is unknown"""
    P = _naive(peak_time)
    if time_known:
        D0 = D1 = P
    else:
        loc = P + pd.Timedelta(hours=utc_offset_h)                          # local clock
        D0 = loc.normalize() - pd.Timedelta(hours=utc_offset_h)              # local midnight, in UTC
        D1 = D0 + pd.Timedelta(days=1)
    tc = tc_h if np.isfinite(tc_h) else 0.0
    S = D0 - pd.Timedelta(hours=rise_lead_h + tc_mult * tc + search_back_h)
    out = dict(win_start=S, win_end=D1, burst_start=pd.NaT, burst_end=pd.NaT, duration_h=np.nan, wet_hours=np.nan,
               max_dry_run_h=np.nan, win_hours=0, win_missing_h=0, rain_out_share=np.nan, n_bursts=0, burst_mm=np.nan,
               flag="" if np.isfinite(tc_h) else "no_tc")
    want = pd.date_range(S.floor("h") + H, D1.floor("h"), freq="h")
    out["win_hours"] = len(want)
    h = hourly.reindex(want)
    stat = h[wet_stat]
    out["win_missing_h"] = int(stat.isna().sum())
    if stat.isna().all():
        return out | dict(flag="no_aorc")
    wet = np.flatnonzero((stat >= wet_mm).to_numpy())
    if not len(wet):
        return out | dict(flag="no_burst")
    cut = np.flatnonzero(np.diff(wet) > gap_h) + 1                          # dry run >= gap_h between wet hours
    groups = np.split(wet, cut)
    depth = [float(h["Mean"].iloc[g[0]:g[-1] + 1].sum()) for g in groups]
    g = groups[int(np.argmax(depth))]
    inner = np.zeros(g[-1] - g[0] + 1, bool); inner[g - g[0]] = True
    out.update(burst_start=want[g[0]], burst_end=want[g[-1]], duration_h=float(len(inner)), wet_hours=float(len(g)),
               max_dry_run_h=float(_longest_run(~inner)), n_bursts=len(groups), burst_mm=max(depth))
    if out["win_missing_h"] and not out["flag"]:
        out["flag"] = "aorc_gap"
    return out
