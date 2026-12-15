import warnings
import numpy as np 
import pandas as pd 
from scipy.signal import find_peaks, argrelextrema, peak_prominences
from firepeaks.pre_fire_peaks import (MIN_SEP_H, TROUGH_RATIO, independent_peaks, utc) 
from firepeaks.snow_cover import SnowCover


# some config parameters (tunable)

REL_SLOPE = 0.05
ABS_SLOPE_FRAC = 0.01   # replaces RREDIS fixed 1 cfs/h, using a fraction of the peak instead (allows for tiny basin response flows)
TROUGH_ORDER_H = 6      # a trough must be the minimum within +/- this many hrs
MAX_LOOKBACK_H = 120

# event filters 
AC24_MIN = 0.3 
DIURNAL_DAYS = 5
CREST_WIN_H = 48 
PROM_MIN = 0.5 
PROM_WIN_H = 72 # window for the prominence calc 

# define the post fire period over which we search the hydrograph 
def post_fire_period(ig_date, years: float = 3.0): 
    t0 = utc(ig_date) 
    return t0, t0 + pd.DateOffset(years=years)


# pull the 
def hourly(q15: pd.Series) -> pd.Series: 
    """hourly mean of 15-min flow -- because AORC is hourly, we need to locate the rise start on hourly
    """
    return q15.resample("1h").mean()

def hourly_max(q15: pd.Series) -> pd.Series: 
    """Hourly MAXIMUM of 15 minute flow, the hourly() function shaves flashy peaks so we use it for rise detection only"""
    return q15.resample("1h").max()



def find_events(q15: pd.Series, threshold: float, start, end, min_sep_h: float = MIN_SEP_H,
                trough_ratio: float = TROUGH_RATIO):
    """Independent 15 min peaks above 'threshold' within [start, end]"""
    q = q15.loc[start:end].dropna()
    if len(q) < 3 or not np.isfinite(threshold):
        return pd.DataFrame({"peak_time": pd.DatetimeIndex([], tz = "UTC"), "peak_cfs": pd.Series(dtype = float)})
    pk = independent_peaks(q, pd.Timedelta(hours = min_sep_h), trough_ratio).sort_index()
    pk = pk[pk > threshold]
    return pd.DataFrame({"peak_time": pk.index, "peak_cfs": pk.values})


#--------------event filters run after find_events-----------------

def ac24(qh: pd.Series, pk, days: int = DIURNAL_DAYS) -> float: 
    """lag 24 h auto correlation of hourly flow minum its 24 h centred mean over 'days' since the event"""
    h = qh.loc[pk - pd.Timedelta(days= days):pk -
               pd.Timedelta(hours = 1)].interpolate(limit=3)
    if h.notna().sum() < 72: 
        return np.nan 
    r = (h - h.rolling(24, center=True, min_periods= 18).mean()).dropna()
    return float(r.autocorr(24)) if len(r) > 48 else np.nan 


# quality check on the flood peak, give it peak time pk, and the peaks flow qpk. Look at the hourly flow series qh around the time and answer: 
#   dom(dominance) "is it really the top of the flood?" if nearby is higher, peak detected isnt the highest point of event
#   prom(prominence) "does it stand out in nearby peaks?" measure drop on either side as frac of peak before reaching higher flow 

def crest(qh: pd.Series, pk, qpk: float, win_h: float = CREST_WIN_H, prom_win_h: float = PROM_WIN_H):
    """dom = hourly max flow within +- win_h / peak (>1 = a larger crest nearby), 
    prom = topographic prominence of the peak within +- prom_win_h window/peak"""
    win = qh.loc[pk - pd.Timedelta(hours= win_h): pk + pd.Timedelta(hours=win_h)] 
    dom = float(win.max() / qpk) if len(win) else np.nan 
    w = qh.loc[pk - pd.Timedelta(hours= prom_win_h):pk + pd.Timedelta(hours = prom_win_h)].interpolate(method = "linear", limit= 6).dropna() # fill dont drop so that readings either side of gap dont become neighbors 
    if len(w) < 3: 
        return dom, np.nan  # crest needs atleast 3 points (1 on either side, so nan for prom)
    i = int(np.argmin(np.abs(w.index-pk).total_seconds()))
    i = max(range(max(0, i-1), min(len(w), i+2)), key= lambda k: w.iloc[k]) # the hourly crest at the peak
    if not 0 < i < len(w) - 1:   
        return dom, np.nan   # give up if crest is at the edge of the window (if not reversest the chained comparison)
    with warnings.catch_warnings(): 
        warnings.simplefilter("ignore")
        prom = peak_prominences(w.to_numpy(), [i])[0][0]   # scipy gives a bunch of warnings for this func, e.g. flat top is prom of 0, but still meaningful in our case 
    return dom, float(prom / qpk)


class EventFilter: 
    """per-gage filter: each peak is "" (kept), "snow" / "no_snow_data" (rule no_snow) or "snowmelt" (rule melt_cycle),
    or "minor_crest".

    config snow.rule
      no_snow      (default since 2026-12-14) rain-on-snow and snowmelt are outside the study's scope: a peak is
                   excluded as "snow" when the basin had >= snow.exclude_frac snow cover on any day, or Daymet basin-mean
                   SWE >= snow.exclude_swe_mm, in the snow.lag_d days up to the peak; "no_snow_data" when neither source
                   covers the window (the rule cannot be checked, so the peak is not trusted), also for a basin with no
                   snow cache. 06_build_features applies the same rule again before the storm (burst start known)
      melt_cycle   the earlier, lenient rule (below): only snow WITH a daily melt cycle was excluded, rain on snow kept


    snowmelt     >= snow.frac_min of the basin was snow-covered on some day in the snow.lag_d days up to the peak
                 (daily MODIS / Daymet basin snow cover, firepeaks/snow_cover.py; per peak, per year, no melt season),
                 and, if require_ac24, the hourly flow also shows a daily melt cycle (ac24 >= ac24_min).
                 A peak with no snow data in its window is not excluded (snow_frac NaN).
    minor_crest  a larger hourly crest within +-48 h (dom48 > 1) and the peak barely stands out (prom_ratio < prom_min)

    snow_class (every peak, independent of `excluded`), so snow-present events can be dropped or kept downstream:
      ""              no snow before the peak (or no snow data: snow_frac NaN)
      "snowmelt"      snow and a daily melt cycle (with require_ac24; without it, every snow-present peak)
      "rain_on_snow"  snow but no melt cycle (ac24 < ac24_min): a storm peak with snow in the basin
      "snow_no_ac24"  snow, ac24 not computable (gaps in the hourly record); not excluded
    ros_suspect = snow_class in (rain_on_snow, snow_no_ac24): kept peaks that had snow on the ground. "Suspect" because
    snow cover alone cannot tell rain on snow from a storm that snowed on the upper basin; that needs the storm's
    rain/snow split (AORC temperature) at the event step.
    """
    def __init__(self, gage: str, snow: SnowCover | None, ac24_min: float = AC24_MIN, prom_min: float = PROM_MIN,
                 require_ac24: bool = False): 
        self.gage, self.ac24_min, self.prom_min, self.require_ac24 = gage, ac24_min, prom_min, require_ac24
        self.snow = snow
        self.rule = getattr(snow, "rule", "melt_cycle")          # kept even if this basin has no snow cache
        if snow is not None:
            try:
                snow.daily(gage)
            except (KeyError, FileNotFoundError):
                self.snow = None                    # no snow cache for this basin: snowmelt test not applied
        self.has_snow = self.snow is not None

    def features(self, qh: pd.Series, pk, qpk: float) -> dict: 
        frac, src = self.snow.snow_before(self.gage, pk) if self.has_snow else (np.nan, "")
        swe = self.snow.swe_before(self.gage, pk) if self.has_snow else np.nan
        snowy = bool(np.isfinite(frac) and frac >= self.snow.frac_min)
        a = ac24(qh, pk) if snowy else np.nan       # only needed when there was snow
        dom, prom = crest(qh, pk, qpk)
        return dict(snow_frac=frac, snow_src=src, snow_before=snowy, swe_max_mm=swe, ac24=a, dom48=dom,
                    prom_ratio=prom)

    def snow_class(self, f: dict) -> str:
        if not f["snow_before"]:
            return ""
        if not self.require_ac24 or f["ac24"] >= self.ac24_min:
            return "snowmelt"
        return "snow_no_ac24" if np.isnan(f["ac24"]) else "rain_on_snow"

    def reason(self, f: dict) -> str:
        if self.rule == "no_snow":
            r = self.snow.no_snow(f["snow_frac"], f.get("swe_max_mm", np.nan)) if self.snow is not None \
                else "no_snow_data"
            if r:
                return r
        elif self.snow_class(f) == "snowmelt":
            return "snowmelt"
        if f["dom48"] > 1.0 and f["prom_ratio"] < self.prom_min: 
            return "minor_crest"
        return ""


def detect(q15: pd.Series, threshold: float, start, end, ef: EventFilter | None = None, 
           qh: pd.Series | None = None, min_sep_h = MIN_SEP_H, trough_ratio: float = TROUGH_RATIO) -> pd.DataFrame:
    """find events with the filters, every peak above threshold with 'excluded' = "" (counted), "snowmelt" or "minor_crest",
    snow_class and ros_suspect (EventFilter), plus the filter features (snow_frac, snow_src, snow_before, ac24, dom48,
    prom_ratio) so rules can be re-scored offline.
    Excluded peaks are kept in the table, not deleted. qh is the hourly max of the same record; pass it in when calling
    repeatedly on one gage, else None"""
    ev = find_events(q15, threshold, start, end, min_sep_h, trough_ratio)
    if ef is None or ev.empty:
        return ev.assign(excluded="", snow_class="", ros_suspect=False)
    qh = hourly_max(q15) if qh is None else qh
    f = pd.DataFrame([ef.features(qh, t, v) for t, v in zip(ev.peak_time, ev.peak_cfs)], index=ev.index)
    rec = f.to_dict("records")
    sc = [ef.snow_class(r) for r in rec]
    return pd.concat([ev, f], axis=1).assign(excluded=[ef.reason(r) for r in rec], snow_class=sc,
                                             ros_suspect=[c in ("rain_on_snow", "snow_no_ac24") for c in sc])


#---------------------------- floods the IV record cannot see -----------------------------------

NWIS_GAP_RATIO = 0.5    # an NWIS annual peak is an IV gap when the IV max around it is below this share of the peak


def nwis_gap_peaks(ann: pd.DataFrame, q15: pd.Series, qh: pd.Series, threshold: float, start, end, lon: float,
                   ev: pd.DataFrame, ef: EventFilter | None = None, match=pd.Timedelta(days=1),
                   gap_ratio: float = NWIS_GAP_RATIO) -> tuple[pd.DataFrame, pd.Index]:
    """NWIS annual peaks in [start, end] above `threshold` that the 15-min record misses: no IV within the match window,
    or IV max there < gap_ratio x the NWIS peak (gage damaged, peak measured indirectly). These are the largest floods
    (City Creek 2003-12-25: NWIS 8,000 cfs, IV 1.7 cfs). Peak codes are not screened here, as IV peaks are not:
    nwis_peak_cd carries them (5/6 = regulation, diversion) so one rule can be applied to both sources downstream.

    Peak file times are local standard time; a peak with no time gets local noon. Both are converted to UTC with the
    longitude's standard offset (round(lon / 15) h); peak_time_known says whether NWIS gave a time.
    Each recovered peak goes through the same EventFilter as IV peaks (snowmelt from snow cover, plus the daily melt
    cycle from whatever hourly flow exists before it; minor crest). Returns (rows shaped like detect(), source
    "nwis_peak") and the index of IV events within the match window of a recovered peak, which saw only part of it"""
    cols = ["peak_time", "peak_cfs", "source", "utc_offset_h", "peak_time_known", "nwis_peak_cd"]
    if ann.empty or not np.isfinite(threshold):
        return pd.DataFrame(columns=cols), pd.Index([])
    off = pd.Timedelta(hours=-round(lon / 15))                       # local standard -> UTC
    a = ann[(ann.peak_dt + off >= start) & (ann.peak_dt + off <= end) & (ann.peak_va > threshold)]
    rows, superseded = [], []
    for p in a.itertuples():
        t = p.peak_dt + off
        w = q15.loc[t - match: t + match].dropna()
        if len(w) and w.max() >= gap_ratio * p.peak_va:
            continue                                                  # IV saw this flood
        near = ev.index[(ev.peak_time - t).abs() <= match] if len(ev) else pd.Index([])
        superseded += list(near)
        r = dict(peak_time=t, peak_cfs=float(p.peak_va), source="nwis_peak", utc_offset_h=-off / pd.Timedelta(hours=1),
                 peak_time_known=bool(getattr(p, "peak_tm_known", True)),
                 nwis_peak_cd="" if pd.isna(p.peak_cd) else str(p.peak_cd))
        if ef is not None:
            f = ef.features(qh, t, float(p.peak_va))
            sc = ef.snow_class(f)
            r |= f | dict(excluded=ef.reason(f), snow_class=sc, ros_suspect=sc in ("rain_on_snow", "snow_no_ac24"))
        else:
            r |= dict(excluded="", snow_class="", ros_suspect=False)
        rows.append(r)
    return pd.DataFrame(rows, columns=None if rows else cols), pd.Index(superseded).unique()


#---------------------------- When is the rise start?-------------------------------------------

def last_trough(qh: pd.Series, peak_time, max_lookback: int = MAX_LOOKBACK_H, order_h = TROUGH_ORDER_H):
    """lower bound for the rise search, the last local min before the peak (min within +-order_h h). Returns
    (time, at_limit): at_limit True when no trough was found in max_lookback h and the window start is used"""
    pre = qh.loc[peak_time - pd.Timedelta(hours=max_lookback):peak_time].interpolate(
        method="time", limit_area="inside").dropna()
    if len(pre) < 2:
        return (pre.index[0] if len(pre) else peak_time), True
    mins = argrelextrema(pre.values, np.less_equal, order=order_h)[0]   # <= so a flat stretch still has a minimum
    mins = mins[pre.index[mins] < peak_time]
    if len(mins):
        return pre.index[mins[-1]], False
    return pre.index[0], True


def rise_start(qh: pd.Series, peak_time, peak_mag: float):
    """flow rise onset R (RREDI's rule, lab/experiments/storm-window/peak_detect.py): from the minimum after the last
    trough, the first hour whose rise exceeds ABS_SLOPE_FRAC x peak for two consecutive hours, or REL_SLOPE x
    (peak - base) once; R is the hour before. Falls back to the minimum. qh = hourly MAX flow.
    Returns (R, flow at R, at_limit)"""
    lo, at_limit = last_trough(qh, peak_time)
    seg = qh.loc[lo:peak_time].dropna()
    if seg.empty:
        return pd.NaT, np.nan, True
    seg = seg.loc[seg.idxmin():]
    s, base = seg.diff(), seg.iloc[0]
    abs_thr, rel_thr = ABS_SLOPE_FRAC * peak_mag, REL_SLOPE * (peak_mag - base)
    for k in range(1, len(seg)):
        two = k + 1 < len(seg) and s.iloc[k] > abs_thr and s.iloc[k + 1] > abs_thr
        if two or s.iloc[k] > rel_thr:
            return seg.index[k - 1], float(seg.iloc[k - 1]), at_limit
    return seg.index[0], float(base), at_limit


# sparse table for the search? 
