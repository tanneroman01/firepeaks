"""Climate normals, 1991-2020. Definitions and reasons: lab/experiments/feature-redefinitions/README.md.
Data: the `climate` input step (firepeaks/inputs/climate.py). No Earth Engine calls here.

per basin
    PPTAVG_BASIN          mean annual precipitation, cm: sum of the 12 PRISM 1991-2020 monthly normals (800 m)
    PRECIP_SEAS_IND       Markham (1970) seasonality of those 12 monthly normals: 0 = even, 1 = all in one month
    SNOW_PCT_PRECIP       share of 1991-2020 precipitation that fell as snow, %: Daymet daily precipitation split by
                          daily mean air temperature with the storm-phase ramp (sum snow / sum precipitation)
    RH_BASIN              mean daily relative humidity 1991-2020, %: gridMET (rmin + rmax) / 2
    PET                   mean annual reference evapotranspiration 1991-2020, mm: gridMET ASCE Penman-Monteith
                          (the same ET as PPET_90)
    WD_BASIN              mean annual days with >= 1 mm precipitation 1991-2020 (Daymet)
per event (calendar month of burst_start, local standard time)
    AvgMonthly_temp_DegC  PRISM 1991-2020 mean temperature of the event month, deg C
    AvgMonthly_Precip_cm  PRISM 1991-2020 mean precipitation of the event month, cm
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from firepeaks.inputs import climate as cache

MM_PER_CM = 10.0
MONTHS = [f"{m:02d}" for m in range(1, 13)]
BASIN_COLS = ["PPTAVG_BASIN", "PRECIP_SEAS_IND", "SNOW_PCT_PRECIP", "RH_BASIN", "PET", "WD_BASIN"]
EVENT_COLS = ["AvgMonthly_temp_DegC", "AvgMonthly_Precip_cm"]


def markham(ppt: np.ndarray) -> np.ndarray:
    """Markham (1970) seasonality index of monthly precipitation, rows = basins, 12 columns Jan..Dec.
    Each month is a vector of length p_m at angle 30 deg x m; the index is |sum of vectors| / sum p_m.
    NaN for a row with a missing month or no precipitation."""
    p = np.asarray(ppt, dtype=float).reshape(-1, 12)
    ang = np.radians(30.0 * np.arange(12))
    total = p.sum(axis=1)
    mag = np.hypot(p @ np.sin(ang), p @ np.cos(ang))
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(total > 0, mag / total, np.nan)


def basin_features(P: dict, v: pd.DataFrame | None = None) -> pd.DataFrame:
    """gage_id -> geom_hash + the per-basin normals. `v`: climate.load(P) if already read"""
    v = cache.load(P) if v is None else v
    ppt = v[[f"ppt_{m}" for m in MONTHS]].to_numpy(float)
    out = pd.DataFrame(index=v.index)
    out["geom_hash"] = v.geom_hash
    out["PPTAVG_BASIN"] = ppt.sum(axis=1) / MM_PER_CM
    out["PRECIP_SEAS_IND"] = markham(ppt)
    out["SNOW_PCT_PRECIP"] = 100 * v.snow_mm / v.p_mm.where(v.p_mm > 0)
    out["RH_BASIN"] = v.rh_sum / v.n_days
    out["PET"] = v.eto_mm / v.n_years
    out["WD_BASIN"] = v.wet_days / v.n_years
    out["climate_years"] = v.n_years                    # QC: 30 when complete
    return out


def local_month(t_utc: pd.Series, lon) -> pd.Series:
    """calendar month in local standard time (UTC offset round(lon / 15) h, no daylight saving): the month the storm
    fell in where it fell. Only a burst within a few hours of a month boundary is affected"""
    t = pd.to_datetime(t_utc, utc=True)
    return (t + pd.to_timedelta(np.round(np.asarray(lon, float) / 15.0), unit="h")).dt.month


def event_features(events: pd.DataFrame, P: dict, lon: pd.Series, v: pd.DataFrame | None = None) -> pd.DataFrame:
    """events (event_id, gage_id, burst_start UTC) -> event_id + the event-month normals.
    lon: longitude by gage_id (outlet), for the local month. A gage with no cached normals gets NaN"""
    v = cache.load(P) if v is None else v
    e = events[["event_id", "gage_id", "burst_start"]].reset_index(drop=True)
    month = local_month(e.burst_start, e.gage_id.map(lon)).to_numpy()
    row = v.index.get_indexer(e.gage_id)
    ok = (row >= 0) & ~np.isnan(month)

    def pick(prefix: str) -> np.ndarray:
        a = v[[f"{prefix}_{m}" for m in MONTHS]].to_numpy(float)
        out = np.full(len(e), np.nan)
        out[ok] = a[row[ok], month[ok].astype(int) - 1]
        return out

    return pd.DataFrame({"event_id": e.event_id, "AvgMonthly_temp_DegC": pick("tmean"),
                         "AvgMonthly_Precip_cm": pick("ppt") / MM_PER_CM})
