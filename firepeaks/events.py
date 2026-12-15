"""Whole-record events: which fire, if any, each peak follows (decided with the user 2026-12-14).

The event table holds every peak over a gage's whole 15-min record (config `events.scope: whole_record`), not only the
post-fire windows. One pipeline finds and attributes all of them; models subset afterwards:
    post-fire model     phase == "post"                (optionally fire_excluded == "" for the repeat-fire rule)
    all-events model    phase in (pre, post, recovered); fire features only on "post", zero / blank on the unburned
    change target       a baseline trained on the unburned rows (pre, recovered) predicts the post-fire rows
"recovering" peaks are excluded (02_peaks: excluded = "recovering") and never modelled.

Why one table and not a fork: event finding and attribution are identical for burned and unburned events; only the
search period differs. Two copies would need every fix twice, and the subsets must come from one definition to be
comparable.

Phases, from the most recent fire >= fires.mask_min_percent of the basin that ignited on or before the peak (every fire
counts, including ones the repeat-fire rule flagged: a basin that burned is burned, whatever the study design says):
    "pre"         no such fire (since the fire record starts, see fire_history_known)
    "post"        within fires.post_fire_yrs (3 y) of its ignition: the post-fire window and nothing more, the same
                  calendar offset as the post-fire search (sites.search_periods)
    "recovering"  post_fire_yrs to fires.recovered_yrs (3-10 y): neither burned in the studied sense nor unburned; not
                  modelled, and its flow does not set the threshold
    "recovered"   >= fires.recovered_yrs (10 y): treated as unburned. Not physically recovered (trees are not mature) but
                  hydrologically taken as representative of a never-burned basin (user, 2026-12-14: as conservative as
                  possible for the unburned baseline)

attribute() columns, per peak:
    fire_id, ig_date       the fire, for "post" peaks only; "" / NaT otherwise. Only post-fire peaks are attributed to a
                           fire: the burn and vegetation features join on fire_id, so unburned and recovering peaks get none
    fire_burned_pct        that fire's share of the basin ("post" only)
    days_since_fire        peak - ignition, days ("post" only). The burn builder's DaysSinceFire (from the FIRMS burn date)
                           replaces it in the feature table; this one is for bookkeeping
    last_fire_id, days_since_last_fire   the most recent fire whatever the phase (bookkeeping: why a peak is recovering)
    fire_excluded          the post fire's repeat-fire flag from study_set ("" or "repeat_fire")
    n_fires_window         fires igniting within post_fire_yrs before the peak (>= 2: two fires' effects overlap)
    n_fires_recovery       fires igniting within recovered_yrs before the peak (> n_fires_window: an earlier fire was
                           still recovering when this one burned)
    kept_fire_id           the most recent fire NOT flagged by the repeat-fire rule within post_fire_yrs before the peak
                           (""): the fire the per-pair search would have credited the peak to, so the published-style
                           post-fire subset can be rebuilt exactly
    fire_history_known     peak on or after events.fire_record_start (MTBS starts 1984): earlier "pre" peaks may follow a
                           fire no perimeter records
"""
from __future__ import annotations

import numpy as np
import pandas as pd

PHASES = ("pre", "post", "recovering", "recovered")
UNBURNED = ("pre", "recovered")


def _utc(s) -> pd.Series:
    return pd.to_datetime(s, utc=True)


def _offset(years: float):
    return pd.DateOffset(years=int(years)) if float(years).is_integer() else pd.Timedelta(days=365.25 * years)


def attribute(peaks: pd.DataFrame, fires: pd.DataFrame, post_yrs: float = 3.0, recovered_yrs: float = 10.0,
              min_pct: float = 5.0, fire_record_start="1984-01-01") -> pd.DataFrame:
    """peaks (gage_id, peak_time UTC, any other columns) + the columns above. fires: gage_id, fire_id, ig_date,
    burned_pct, optionally excluded. Row order and index of `peaks` are kept"""
    out = peaks.copy()
    t = _utc(out.peak_time)
    f = fires[fires.burned_pct >= min_pct].copy()
    f["ig_date"] = _utc(f.ig_date)
    f["fire_id"] = f.fire_id.astype(str)
    f["excluded"] = f["excluded"].fillna("").astype(str) if "excluded" in f else ""
    f = f.sort_values(["gage_id", "ig_date"])
    post, rec = _offset(post_yrs), _offset(recovered_yrs)

    n = len(out)
    cols = dict(last_fire_id=[""] * n, last_ig=[pd.NaT] * n, last_pct=[np.nan] * n, last_excl=[""] * n,
                n_fires_window=[0] * n, n_fires_recovery=[0] * n, kept_fire_id=[""] * n)
    pos = {k: i for i, k in enumerate(out.index)}
    for g, idx in out.groupby("gage_id").groups.items():
        gf = f[f.gage_id == g]
        if gf.empty:
            continue
        for k in idx:
            before = gf[gf.ig_date <= t[k]]
            if before.empty:
                continue
            last, i = before.iloc[-1], pos[k]
            cols["last_fire_id"][i], cols["last_ig"][i] = last.fire_id, last.ig_date
            cols["last_pct"][i], cols["last_excl"][i] = float(last.burned_pct), last.excluded
            win = before[before.ig_date + post >= t[k]]
            cols["n_fires_window"][i] = len(win)
            cols["n_fires_recovery"][i] = int((before.ig_date + rec >= t[k]).sum())
            kept = win[win.excluded == ""]
            cols["kept_fire_id"][i] = kept.fire_id.iloc[-1] if len(kept) else ""
    last_ig = pd.to_datetime(pd.Series(cols.pop("last_ig"), index=out.index), utc=True)
    last_pct, last_excl = cols.pop("last_pct"), cols.pop("last_excl")
    for c, v in cols.items():
        out[c] = v
    has = out.last_fire_id != ""
    phase = np.select([~has, t <= last_ig + post, t < last_ig + rec], ["pre", "post", "recovering"], "recovered")
    is_post = phase == "post"
    out["phase"] = phase
    out["days_since_last_fire"] = np.where(has, (t - last_ig).dt.total_seconds() / 86400, np.nan)
    out["fire_id"] = np.where(is_post, out.last_fire_id, "")
    out["ig_date"] = last_ig.where(is_post)
    out["fire_burned_pct"] = np.where(is_post, last_pct, np.nan)
    out["fire_excluded"] = np.where(is_post, last_excl, "")
    out["days_since_fire"] = np.where(is_post, out.days_since_last_fire, np.nan)
    out["fire_history_known"] = t >= pd.Timestamp(fire_record_start, tz="UTC")
    return out


def unburned_record(q: pd.Series, fires: pd.DataFrame, recovered_yrs: float = 10.0, min_pct: float = 5.0) -> pd.Series:
    """the gage's record with every fire's first `recovered_yrs` masked: only pre-fire and recovered (>= 10 y) flow is
    left, the record the per-gage POT threshold is set on (the post and recovering years never set it).
    One threshold per gage, from all of its unburned flow, replaces the per-pair threshold set on the record before each
    fire: every event at a gage is then selected by the same flow level (a pre-fire event cannot be selected by "the"
    pre-fire threshold when a gage has several fires), and it uses every unburned year instead of at most 20 before one
    fire. Gages left with < peaks.min_years get no threshold and no events: frequent repeat fires are outside the study's
    scope (user, 2026-12-14)"""
    from firepeaks.pre_fire_peaks import utc
    q = q.copy()
    for ig in fires.loc[fires.burned_pct >= min_pct, "ig_date"]:
        t0 = utc(ig)
        q.loc[t0:t0 + _offset(recovered_yrs)] = np.nan
    return q
