"""snow features for a storm event: the snowpack the storm fell on, and how much of the storm fell as rain.

Two parts, both per event (gage, storm_start, storm_end), for testing rain-on-snow events in the model
(keep/drop `ros_suspect` from 02_peaks; with/without these columns):

pre_storm_snow    from the snow step's cache (firepeaks/snow_cover.py); days strictly BEFORE the storm's first day, so
                  the storm's own snowfall and cloud cover cannot leak in
  snow_pre_frac     snow-covered share of the basin on the day before the storm (fused MODIS / Daymet; if that day has
                    no value, the last value in the window)
  snow_pre_max      max share over the pre_lag_d days before the storm
  snow_pre_src      "modis" | "daymet" for snow_pre_frac (check this carries no residual signal: era switch at 2000)
  snow_pre_age_d    days since that value was observed (MODIS carried across cloud; 0 = observed that day, NaN = Daymet)
  swe_pre_mm        Daymet basin-mean SWE on the day before the storm (model; NaN after the last Daymet year)
  swe_loss_mm       DIAGNOSTIC, not a predictor (uses the day after the storm): Daymet SWE the day before minus the day
                    after; > 0 means the pack lost water over the storm (melt / rain-on-snow), < 0 it gained (snowfall)

storm_phase       from the AORC cache (inputs/aorc.py, vars apcp + tmp); rain/snow split per cell-hour from 2 m air temp
  rain share of an hour's precip = linear ramp from 0 at (t50 - ramp/2) to 1 at (t50 + ramp/2) deg C, on the mean of the
  temperatures at the hour's two ends (precip stamps are hour-ending, temperature is instantaneous)
  storm_p_mm        storm depth, mean over the storm footprint (cells wet in >= 1 storm hour; weights = cell share
                    inside the basin), as StormTotalPrecip_mm in firepeaks/aggregate.py
  rain_mm, snowfall_mm   its rain and snow parts
  rain_frac         rain_mm / storm_p_mm (NaN for a storm with no precip)
  rain_area_frac    share of the footprint where most of the storm fell as rain (a snowline proxy)
  t_storm_c         precipitation-weighted storm air temperature

ros_event = snow_pre_frac >= snow.frac_min and rain_frac >= storm_snow.ros_rain_min: snow on the ground the day before
            and mostly rain (a derived flag; keep the parts too). snow_pre_max is not used: it picks up snow that had
            already melted by the storm.

Storm times are UTC, naive or tz-aware; storm_start / storm_end are the hour-ending stamps of the first and last storm
hours (AORC convention; see lab memory "AORC hour-ending"). Settings: config/default.yaml `storm_snow:`.
"""
from __future__ import annotations
from functools import lru_cache
from pathlib import Path
import numpy as np
import pandas as pd
from firepeaks.snow_cover import SnowCover
from firepeaks.inputs import aorc
from firepeaks.precip import WET_MM, footprint

H = pd.Timedelta(hours=1)
D = pd.Timedelta(days=1)


def _naive(t) -> pd.Timestamp:
    t = pd.Timestamp(t)
    return t.tz_convert(None) if t.tzinfo else t


# ---------------------------------------------------------------------------------------------- snowpack before
def pre_storm_snow(sc: SnowCover, gage: str, storm_start, storm_end=None, lag_d: int = 7) -> dict:
    d0 = _naive(storm_start).normalize()                       # the storm's first day (UTC)
    out = dict(snow_pre_frac=np.nan, snow_pre_max=np.nan, snow_pre_src="", snow_pre_age_d=np.nan,
               swe_pre_mm=np.nan, swe_loss_mm=np.nan)
    try:
        daily = sc.daily(gage)
    except (KeyError, FileNotFoundError):
        return out
    w = daily.loc[d0 - lag_d * D:d0 - D].dropna(subset=["frac"])
    if len(w):
        last = w.iloc[-1]
        stale = (d0 - D - w.index[-1]).days                    # 0 if the day before has a value
        out.update(snow_pre_frac=float(last.frac), snow_pre_max=float(w.frac.max()), snow_pre_src=last.source,
                   snow_pre_age_d=float(last.age_d + stale) if last.source == "modis" else np.nan)
    s = sc.swe(gage)
    if len(s):                                                  # Daymet has no Dec 31 in leap years: last value <= 2 d old
        b = s.loc[d0 - 3 * D:d0 - D].dropna()
        b = float(b.iloc[-1]) if len(b) else np.nan
        out["swe_pre_mm"] = b
        if storm_end is not None:
            e = _naive(storm_end).normalize() + D
            a = s.loc[e:e + 2 * D].dropna()
            out["swe_loss_mm"] = b - float(a.iloc[0]) if len(a) else np.nan
    return out


def snow_gate(m: pd.DataFrame, exclude_frac: float, exclude_swe_mm: float) -> pd.Series:
    """the event snow rule before the storm (config snow.rule no_snow, user 2026-12-14), per event row of 05's table:
    "" snow-free | "snow" (snow_pre_max >= exclude_frac: cover on any of the pre_lag_d days before the storm's first
    day, OR swe_pre_mm >= exclude_swe_mm: Daymet SWE the day before) | "no_snow_data" (both NaN: not checkable, so
    not trusted). One source decides alone when the other is missing (MODIS only after Daymet's last year; Daymet only
    before 2000). 02_peaks applied the same thresholds around the peak; an event must pass both"""
    f = m.get("snow_pre_max", pd.Series(np.nan, index=m.index)).astype(float)
    w = m.get("swe_pre_mm", pd.Series(np.nan, index=m.index)).astype(float)
    snow = (f >= exclude_frac) | (w >= exclude_swe_mm)
    return pd.Series(np.where(f.isna() & w.isna(), "no_snow_data", np.where(snow, "snow", "")), index=m.index)


# ---------------------------------------------------------------------------------------------- rain / snow split
@lru_cache(maxsize=16)
def _year(folder: str, var: str, year: int) -> pd.DataFrame:
    """one cached year of one AORC variable for a basin, float32 (mm or deg C)"""
    p = aorc._file(Path(folder), var, year)
    if not p.exists():
        raise FileNotFoundError(f"{p} not pulled yet (input step aorc, vars {var})")
    raw = pd.read_parquet(p)
    v = raw.where(raw != aorc.FILL).astype("float32") * np.float32(aorc.SCALE)
    return v - np.float32(273.15) if var == "tmp" else v


def _read(folder: Path, var: str, start, end) -> pd.DataFrame:
    return pd.concat([_year(str(folder), var, y).loc[start:end] for y in range(start.year, end.year + 1)])


def rain_share(t_c, t50_c: float = 1.0, ramp_c: float = 2.0):
    """share of precipitation falling as rain at air temperature t_c (deg C)"""
    return np.clip((np.asarray(t_c, dtype=float) - (t50_c - ramp_c / 2)) / ramp_c, 0.0, 1.0)


def phase_from_arrays(p: pd.DataFrame, t_end: pd.DataFrame, w: pd.Series, t50_c: float = 1.0,
                      ramp_c: float = 2.0, fp: pd.Series | None = None, footprint_cell_mm: float = WET_MM) -> dict:
    """p: hourly precip (mm) per cell over the storm hours; t_end: temperature (deg C) per cell at those stamps AND the
    stamp before the first (one more row); w: cell weights. Depths are means over the STORM FOOTPRINT (fp; computed from
    p with footprint_cell_mm when not given), as the other storm metrics (firepeaks/aggregate.py).
    Arrays in memory, so inference can feed cells from the store"""
    fp = footprint(p[w.index], footprint_cell_mm) if fp is None else fp.reindex(w.index, fill_value=False)
    if not fp.any():
        return dict(storm_p_mm=0.0, rain_mm=0.0, snowfall_mm=0.0, rain_frac=np.nan, rain_area_frac=np.nan,
                    t_storm_c=np.nan)
    w = w[fp.to_numpy()]
    cols = w.index
    p = p[cols]
    t_end = t_end[cols]
    th = ((t_end + t_end.shift(1)) / 2).loc[p.index]          # mean over each hour from its two end stamps
    th = th.fillna(t_end.loc[p.index])                        # missing previous stamp: the end stamp alone
    r = pd.DataFrame(rain_share(th, t50_c, ramp_c), index=p.index, columns=cols)
    wsum = float(w.sum())
    tot_c, rain_c = p.sum(), (p * r).sum()                    # per cell, over the storm
    tot = float((tot_c * w).sum()) / wsum
    rain = float((rain_c * w).sum()) / wsum
    wet = tot_c > 0
    out = dict(storm_p_mm=tot, rain_mm=rain, snowfall_mm=tot - rain,
               rain_frac=rain / tot if tot > 0 else np.nan,
               rain_area_frac=float(w[wet & (rain_c >= 0.5 * tot_c)].sum() / w[wet].sum()) if wet.any() else np.nan,
               t_storm_c=float((p * th * w).sum().sum() / (p * w).sum().sum()) if tot > 0 else np.nan)
    return out


def storm_phase(folder: Path, storm_start, storm_end, t50_c: float = 1.0, ramp_c: float = 2.0) -> dict:
    s, e = _naive(storm_start), _naive(storm_end)
    w = aorc.read_cells(folder).frac
    p = _read(folder, "apcp", s, e)
    t = _read(folder, "tmp", s - H, e)
    return phase_from_arrays(p, t, w, t50_c, ramp_c)


# ---------------------------------------------------------------------------------------------- per event table
def event_snow_features(events: pd.DataFrame, cfg: dict, P: dict, snow: SnowCover | None = None,
                        phase: bool = True) -> pd.DataFrame:
    """one row per event (same index): the columns above. events needs gage_id, storm_start, storm_end.
    phase=False skips the AORC part (e.g. before the temperature pull)"""
    c = cfg["storm_snow"]
    snow = snow or SnowCover(cfg, P)
    rows, missing = [], set()
    for ev in events.itertuples():
        r = pre_storm_snow(snow, ev.gage_id, ev.storm_start, ev.storm_end, c["pre_lag_d"])
        if phase:
            try:
                r.update(storm_phase(aorc.folder_for(ev.gage_id, P["aorc_cells"]), ev.storm_start, ev.storm_end,
                                     c["rain_t50_c"], c["rain_ramp_c"]))
            except (KeyError, FileNotFoundError) as ex:
                missing.add(f"{ev.gage_id}: {str(ex)[:80]}")
        rows.append(r)
    out = pd.DataFrame(rows, index=events.index)
    if "rain_frac" in out:
        out["ros_event"] = (out.snow_pre_frac >= snow.frac_min) & (out.rain_frac >= c["ros_rain_min"])
    if missing:
        print(f"   storm_snow: no AORC phase for {len(missing)} gages, e.g. {sorted(missing)[:3]}")
    return out
