import numpy as np
import pandas as pd

WY_START_MONTH = 10                     # water year starts Oct 1 (WY 2016 = 2015-10-01 .. 2016-09-30)


def utc(t):
    return pd.to_datetime(t, utc=True)


def naive(t) -> pd.Timestamp:
    t = pd.Timestamp(t)
    return t.tz_convert(None) if t.tzinfo else t


def utc_offset_h(lon):
    return np.round(np.asarray(lon, float) / 15.0)


def local_standard(t_utc, lon) -> pd.Series:
    return pd.to_datetime(t_utc, utc=True) + pd.to_timedelta(utc_offset_h(lon), unit="h")


def local_month(t_utc: pd.Series, lon) -> pd.Series:
    """calendar month in local standard time (UTC offset round(lon / 15) h, no daylight saving): the month the storm
    fell in where it fell. Only a burst within a few hours of a month boundary is affected"""
    return local_standard(t_utc, lon).dt.month


def local_day(t_utc, lon) -> pd.Series:
    """the burst's calendar day in local standard time (UTC offset round(lon / 15) h)"""
    return local_standard(t_utc, lon).dt.tz_localize(None).dt.normalize()


def water_year(t):
    t = pd.DatetimeIndex(t) if not isinstance(t, (pd.Series, pd.Timestamp)) else t
    if isinstance(t, pd.Timestamp):
        return t.year + (t.month >= WY_START_MONTH)
    if isinstance(t, pd.Series):
        return t.dt.year + (t.dt.month >= WY_START_MONTH)
    return t.year + (t.month >= WY_START_MONTH)
