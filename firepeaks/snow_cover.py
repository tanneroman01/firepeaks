"""Daily basin snow-covered fraction, yearly snow-off dates and the per-peak snow test, read from the snow input step's
cache ({snow_cache}, firepeaks/inputs/snow.py). No network. Settings: config/default.yaml `snow:`.

Everything is per gage and per day: there is no climatological (mean) snow-off date and no masked season. A peak is
tested against the snow on the ground in its own basin in the days before it, in its own year.

SnowCover(cfg, P)
  .daily(gage)        one row per day: frac (snow-covered share of the basin, 0-1), source ("modis" | "daymet"),
                      age_d (days since the MODIS value was observed; 0 = that day; NaN for Daymet).
                      MODIS (observation) where usable: >= clear_min of the basin's pixels clear, frac = snow pixels /
                      clear pixels, carried across cloudy days for at most max_fill_d days. Daymet SWE (model) on every
                      other day: before 2000-02-24 and longer MODIS gaps. Days with neither are NaN.
  .snow_years(gage)   one row per water year: peak_frac, snowy (peak_frac >= frac_min; Canham et al. 2025's 10 % rule,
                      applied per year), onset / snow_off (first / last day frac >= frac_min), modis_share, n_days.
                      Diagnostics and validation only; the peak test does not use it.
  .snow_before(gage, t, lag_d=None)
                      (max frac over the lag_d days up to and including the peak's day, source on the peak's day).
                      The lag allows for melt water still draining after the snow is gone.
  .snowmelt(gage, t)  True if snow_before >= frac_min; None if there is no snow data for the window.
  .swe_before(gage, t, lag_d=None)
                      max Daymet basin-mean SWE (mm) over the same window; NaN where Daymet has no data (after its
                      last year)
  .no_snow(frac, swe) the event snow rule (config snow.rule "no_snow", user 2026-12-14): "" when the basin was snow-free,
                      "snow" when cover >= exclude_frac OR SWE >= exclude_swe_mm, "no_snow_data" when both are NaN.
                      Either source alone decides when the other is missing (MODIS-only after Daymet's last year)
  .swe(gage)          daily basin-mean SWE (mm), Daymet only (swe_sum / n_px).
"""
from __future__ import annotations
from functools import lru_cache
from pathlib import Path
import numpy as np
import pandas as pd

WY_START_MONTH = 10                     # water year starts Oct 1 (WY 2016 = 2015-10-01 .. 2016-09-30)


class SnowCover:
    def __init__(self, cfg: dict, P: dict):
        c = cfg["snow"]
        self.cache = Path(P["snow_cache"])
        self.frac_min = float(c["frac_min"])
        self.modis_band = c["modis_band"]
        self.daymet_band = c["daymet_band"]
        self.clear_min = float(c["clear_min"])
        self.max_fill_d = int(c["max_fill_d"])
        self.lag_d = int(c["lag_d"])
        self.rule = c.get("rule", "melt_cycle")
        self.exclude_frac = float(c.get("exclude_frac", self.frac_min))
        self.exclude_swe_mm = float(c.get("exclude_swe_mm", np.inf))
        self.daily = lru_cache(maxsize=64)(self._daily)

    # cache access -------------------------------------------------------------------------------------------------
    def geom_hash(self, gage: str) -> str:
        """the gage's polygon key; the last registered one if the basin was re-delineated"""
        reg = self.cache / "basins.csv"
        if not reg.exists():
            raise FileNotFoundError(f"{reg} missing: run `python scripts/001_build_inputs.py snow` first")
        b = pd.read_csv(reg, dtype={"gage_id": str, "geom_hash": str})
        k = b.loc[b.gage_id == str(gage).zfill(8), "geom_hash"]
        if k.empty:
            raise KeyError(f"{gage}: not in the snow cache")
        return k.iloc[-1]

    def _read(self, source: str, key: str) -> pd.DataFrame:
        files = sorted((self.cache / source / key).glob("*.csv"))
        d = [x for x in (pd.read_csv(f) for f in files) if len(x)]
        if not d:
            return pd.DataFrame()
        d = pd.concat(d, ignore_index=True)
        d["date"] = pd.to_datetime(d.date)
        return d.drop_duplicates("date").set_index("date").sort_index()

    # daily fraction -----------------------------------------------------------------------------------------------
    def _daily(self, gage: str) -> pd.DataFrame:
        key = self.geom_hash(gage)
        m, dm = self._read("modis", key), self._read("daymet", key)
        have = [x for x in (m, dm) if len(x)]
        if not have:
            return pd.DataFrame(columns=["frac", "source", "age_d"], index=pd.DatetimeIndex([], name="date"))
        idx = pd.date_range(min(x.index.min() for x in have), max(x.index.max() for x in have), name="date")
        frac = pd.Series(np.nan, index=idx)
        src = pd.Series("", index=idx, dtype=object)
        age = pd.Series(np.nan, index=idx)
        if len(dm):
            f = (dm[self.daymet_band] / dm.n_px.where(dm.n_px > 0)).reindex(idx)
            frac[f.notna()], src[f.notna()] = f[f.notna()], "daymet"
        if len(m):
            ok = m.n_clear / m.n_px.where(m.n_px > 0) >= self.clear_min
            f = (m[self.modis_band] / m.n_clear.where(m.n_clear > 0)).where(ok).reindex(idx)
            seen = pd.Series(idx.where(f.notna()), index=idx).ffill()
            a = pd.Series((idx - pd.DatetimeIndex(seen)).days, index=idx)
            fill = f.ffill().where(a <= self.max_fill_d)
            use = fill.notna()
            frac[use], src[use], age[use] = fill[use], "modis", a[use]
        return pd.DataFrame({"frac": frac.clip(0, 1), "source": src, "age_d": age})

    def swe(self, gage: str) -> pd.Series:
        """daily basin-mean SWE (mm) from Daymet: swe_sum / n_px. Model, not observation; 1980 -> last Daymet year"""
        if not hasattr(self, "_swe"):
            self._swe = lru_cache(maxsize=64)(self._swe_daily)
        return self._swe(gage)

    def _swe_daily(self, gage: str) -> pd.Series:
        dm = self._read("daymet", self.geom_hash(gage))
        if dm.empty or "swe_sum" not in dm:
            return pd.Series(dtype=float, name="swe_mm")
        return (dm.swe_sum / dm.n_px.where(dm.n_px > 0)).rename("swe_mm")

    # per water year -----------------------------------------------------------------------------------------------
    def snow_years(self, gage: str) -> pd.DataFrame:
        d = self.daily(gage).dropna(subset=["frac"])
        wy = d.index.year + (d.index.month >= WY_START_MONTH)
        rows = []
        for y, s in d.groupby(wy):
            on = (s.frac >= self.frac_min).to_numpy()
            rows.append(dict(wy=y, peak_frac=float(s.frac.max()), snowy=bool(on.any()),
                             onset=s.index[on].min() if on.any() else pd.NaT,
                             snow_off=s.index[on].max() if on.any() else pd.NaT,
                             modis_share=float((s.source == "modis").mean()), n_days=len(s)))
        return pd.DataFrame(rows).set_index("wy") if rows else pd.DataFrame()

    # per peak -----------------------------------------------------------------------------------------------------
    def snow_before(self, gage: str, t, lag_d: int | None = None) -> tuple[float, str]:
        """max snow-covered fraction over [day(t) - lag_d, day(t)] and the source on the last day with data. t is
        naive UTC or tz-aware; the cache dates are calendar days (MODIS: local overpass, Daymet: daily)"""
        t = pd.Timestamp(t)
        t = (t.tz_convert(None) if t.tzinfo else t).normalize()
        w = self.daily(gage).loc[t - pd.Timedelta(days=self.lag_d if lag_d is None else lag_d):t].dropna(subset=["frac"])
        if w.empty:
            return np.nan, ""
        return float(w.frac.max()), w.source.iloc[-1]

    def swe_before(self, gage: str, t, lag_d: int | None = None) -> float:
        t = pd.Timestamp(t)
        t = (t.tz_convert(None) if t.tzinfo else t).normalize()
        try:
            w = self.swe(gage).loc[t - pd.Timedelta(days=self.lag_d if lag_d is None else lag_d):t].dropna()
        except (KeyError, FileNotFoundError):
            return np.nan
        return float(w.max()) if len(w) else np.nan

    def no_snow(self, frac: float, swe: float) -> str:
        if np.isnan(frac) and np.isnan(swe):
            return "no_snow_data"
        if (np.isfinite(frac) and frac >= self.exclude_frac) or (np.isfinite(swe) and swe >= self.exclude_swe_mm):
            return "snow"
        return ""

    def snowmelt(self, gage: str, t, lag_d: int | None = None) -> bool | None:
        f, _ = self.snow_before(gage, t, lag_d)
        return None if np.isnan(f) else bool(f >= self.frac_min)
