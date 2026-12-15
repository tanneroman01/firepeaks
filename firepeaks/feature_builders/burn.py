"""Burn features per (gage, fire) and per event. Definitions and reasons: lab/experiments/feature-redefinitions/README.md.
Data: the `burn` input step (firepeaks/inputs/burn.py). No Earth Engine calls here.

per (gage, fire)
    BURNED_AREA_PCT     100 x area(basin x fire perimeter) / basin area (perimeter: MTBS, else NIFC)
    burn_date           the date the basin burned: ignition + the median day of first FIRMS MODIS active-fire detection
                        over the burned part of the basin; the ignition date where FIRMS has no detection there (before
                        November 2000, or a region smaller than its ~1 km pixels). burn_date_src: 'firms' | 'ignition'
    burn_spread_d       10th-90th percentile spread of those first-detection days (how long the basin took to burn)
    severity, from our own Landsat composites (initial assessment, `init`; the `ext` window is a variant), for each of
    dNBR, RdNBR, RBR (<idx> = dnbr | rdnbr | rbr):
        <idx>_mean          mean index over the burned part of the basin (valid pixels)
        <idx>_burned_pct    % of the BASIN at or above the unchanged/low breakpoint
        <idx>_mod_high_pct  % of the basin at or above the low/moderate breakpoint
        <idx>_high_pct      % of the basin at or above the moderate/high breakpoint
        breakpoints: Parks et al. (2014) corrected pooled CBI thresholds (inputs/burn.py THRESH). Shares of the burned
        region are measured on its valid (clear) pixels and scaled to the region's area
    MTBS_MOD_HIGH_PCT   variant: % of the basin in MTBS thematic classes 3-4 (moderate, high); NaN for fires not in
                        the MTBS annual mosaics (NIFC fires, the latest years)
    sev_valid_frac      QC: share of the burned region with a clear pre and post composite
per event
    DaysSinceFire       burst_start - burn_date, days
    DaysSinceIgnition   burst_start - ignition date, days (the published definition; variant)

unburned events (whole-record scope, phase "pre" or "recovered": no fire >= 5 % of the basin before the event, or the
last one >= fires.recovered_yrs (10 y) before it; unburned_fill)
    every area share (BURNED_AREA_PCT, <idx>_burned_pct / _mod_high_pct / _high_pct, MTBS_MOD_HIGH_PCT) = 0: the basin
    has no burned area, which is a measurement, not a gap. <idx>_mean, burn_date and both clocks stay NaN: there is no
    burned region to average and no fire to count from (random forests in scikit-learn >= 1.4 route NaN). Only "post"
    events carry a fire (events.attribute sets fire_id there only); "recovering" (3-10 y) events are not modelled
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from firepeaks.inputs import burn as cache

INDICES = ("dnbr", "rdnbr", "rbr")


def pair_features(P: dict, v: pd.DataFrame | None = None, window: str = "init") -> pd.DataFrame:
    """one row per (gage_id, fire_id). window: 'init' (primary) or 'ext'"""
    v = cache.load(P) if v is None else v
    out = v[["gage_id", "fire_id", "geom_hash"]].copy()
    ig = pd.to_datetime(v.ig_date)
    burned = v.burned_km2 / v.basin_km2                              # region share of the basin
    out["BURNED_AREA_PCT"] = 100 * burned
    det = v.get("firms_day_count", pd.Series(np.nan, index=v.index)).fillna(0) > 0
    p50 = v.get("firms_day_p50", pd.Series(np.nan, index=v.index))
    out["burn_date"] = ig + pd.to_timedelta(np.where(det, p50, 0.0), unit="D")
    out["burn_date_src"] = np.where(det, "firms", "ignition")
    out["burn_spread_d"] = np.where(det, v.get("firms_day_p90", np.nan) - v.get("firms_day_p10", np.nan), np.nan)
    out["ig_date"] = ig
    n_valid = v[f"{window}_n_valid"]
    for k in INDICES:
        out[f"{k}_mean"] = v[f"{window}_{k}_sum"] / n_valid.where(n_valid > 0)
        for name, i in (("burned", 1), ("mod_high", 2), ("high", 3)):
            frac = v[f"{window}_{k}_ge{i}"] / n_valid.where(n_valid > 0)
            out[f"{k}_{name}_pct"] = 100 * frac * burned
    mtbs = [f"mtbs_{c}" for c in (3, 4)]
    out["MTBS_MOD_HIGH_PCT"] = (100 * v[mtbs].sum(axis=1, min_count=2) * cache.PX_M2 / 1e6 / v.basin_km2
                                if all(c in v for c in mtbs) else np.nan)
    out["sev_valid_frac"] = n_valid / v[f"{window}_n_region"].where(v[f"{window}_n_region"] > 0)
    return out


def event_features(events: pd.DataFrame, pairs: pd.DataFrame) -> pd.DataFrame:
    """events (event_id, gage_id, fire_id, burst_start UTC) x pair_features -> event_id + the two clocks"""
    e = events[["event_id", "gage_id", "fire_id", "burst_start"]].merge(
        pairs[["gage_id", "fire_id", "burn_date", "ig_date"]], on=["gage_id", "fire_id"], how="left")
    t = pd.to_datetime(e.burst_start, utc=True).dt.tz_localize(None)
    return pd.DataFrame({"event_id": e.event_id,
                         "DaysSinceFire": (t - e.burn_date).dt.total_seconds() / 86400,
                         "DaysSinceIgnition": (t - e.ig_date).dt.total_seconds() / 86400})


AREA_SHARES = ["BURNED_AREA_PCT", "MTBS_MOD_HIGH_PCT"] + [f"{k}_{n}_pct" for k in INDICES
                                                         for n in ("burned", "mod_high", "high")]


def unburned_fill(ev: pd.DataFrame) -> pd.DataFrame:
    """events with phase "pre" or "recovered" get 0 for every burned-area share (module docstring); others unchanged.
    Tables without `phase` (post_fire scope) are returned as they are"""
    if "phase" not in ev:
        return ev
    ev = ev.copy()
    pre = ev.phase.isin(["pre", "recovered"])
    for c in AREA_SHARES:
        if c in ev:
            ev.loc[pre, c] = 0.0
        else:
            ev[c] = np.where(pre, 0.0, np.nan)
    return ev
