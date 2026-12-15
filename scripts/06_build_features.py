"""06: the event table - one row per event with a usable burst, every feature, from the caches the input steps wrote.

inputs   {s05}/metrics.parquet (04 windows + 05 storm metrics: depth, MI60, duration, antecedent, CoefVar, D1, snow)
         input-step caches: statics, nhdplus_attrs (BFI, TOPWET), climate (+ daily gridMET), burn; veg is fetched here
         (Earth Engine, cached in {veg}; --no-veg skips it)
events   04 flag "" or "aorc_gap" (a burst with a few missing AORC hours; metrics computed). no_burst / no_aorc /
         no_tc / ... are excluded entirely (decided 2026-12-09); they keep their flags in the 04 / 05 outputs.
         Snow (config snow.rule no_snow, 2026-12-14): events with snow before the storm are removed here
         (storm_snow.snow_gate: cover >= 5 % on any of the 7 days before, or Daymet SWE >= 1 mm the day before, or
         no snow data); 02 already removed peaks with snow around the peak
scope    config events.scope. whole_record: every peak of each gage's record with its `phase` (pre / post / late,
         firepeaks/events.py): pre, post (0-3 y after a fire) and recovered (>= 10 y). Fire and vegetation features
         only on post events (fire_id is set only there); burned shares are 0 for pre and recovered
         (feature_builders/burn.unburned_fill). Recovering (3-10 y) events never reach this table. Subset per model later
target   Q_cms = peak_cfs x 0.0283168; PeakArea = Q_cms / DRAIN_SQKM (m3/s/km2); the model uses log(PeakArea)
-> {s06}/event_table_<YYYYMMDD-HHMMSS>.parquet (+ .csv) and coverage_<...>.csv (non-null share per column).
   A new file every run: outputs are never overwritten.
Definitions: lab/experiments/feature-redefinitions/README.md and each builder's docstring.

python scripts/06_build_features.py [--no-veg] [config.yaml]
"""
from __future__ import annotations

import sys

import pandas as pd

from firepeaks.config import ee_init, load
from firepeaks.feature_builders import burn, catchment, climate, season, veg
from firepeaks.feature_builders import storm_snow as ss
from firepeaks.inputs import statics
from firepeaks.inputs.common import all_polygons

args = [a for a in sys.argv[1:] if not a.startswith("--")]
cfg, P = load(args[0] if args else None)
P["s06"].mkdir(parents=True, exist_ok=True)
CFS_TO_CMS = 0.0283168
stamp = pd.Timestamp.now().strftime("%Y%m%d-%H%M%S")

m = pd.read_parquet(P["s05"] / "metrics.parquet")
ev = m[m.flag.isin(["", "aorc_gap"])].copy()
print(f"06: {len(m)} events in 05, {len(ev)} with a usable burst "
      f"({len(m) - len(ev)} excluded: {m.flag[~m.flag.isin(['', 'aorc_gap'])].value_counts().to_dict()})")
if cfg["snow"].get("rule") == "no_snow":                     # no rain on snow in the model table (user, 2026-12-14)
    gate = ss.snow_gate(ev, cfg["snow"]["exclude_frac"], cfg["snow"]["exclude_swe_mm"])
    print(f"   snow rule before the storm: {int((gate != '').sum())} removed {gate[gate != ''].value_counts().to_dict()}")
    ev = ev[gate.eq("")].copy()
if "phase" in ev:                                             # recovering peaks are excluded in 02; belt and braces
    ev = ev[ev.phase.ne("recovering")].copy()
ev["fire_id"] = ev.fire_id.fillna("").astype(str)

poly = all_polygons(P).drop_duplicates("gage_id", keep="last").set_index("gage_id")
lon, ghash = poly.outlet_lon, poly.geom_hash

missing = []


def part(name: str, step: str, f):
    """a source whose cache is not built yet is reported and left out (its columns are absent), not fatal"""
    try:
        return f()
    except FileNotFoundError as ex:
        missing.append(f"{name} (input step `{step}`): {ex.filename}")
        return None


# basin statics
for name, step, f in (("statics", "statics", lambda: statics.load(P)),
                      ("BFI / TOPWET", "nhdplus_attrs", lambda: catchment.basin_features(P)),
                      ("climate normals", "climate", lambda: climate.basin_features(P))):
    t = part(name, step, f)
    if t is not None:
        ev = ev.join(t.drop(columns="geom_hash"), on="gage_id")

# per event
t = part("event-month normals", "climate", lambda: climate.event_features(ev, P, lon))
if t is not None:
    ev = ev.merge(t, on="event_id", how="left")
pairs = part("burn", "burn", lambda: burn.pair_features(P))
if pairs is not None:
    # ig_date already comes from 05 (the event's fire); pairs keeps its own for the clocks in event_features
    ev = ev.merge(pairs.drop(columns=["geom_hash", "ig_date"]), on=["gage_id", "fire_id"], how="left")
    ev = ev.merge(burn.event_features(ev, pairs), on="event_id", how="left")
    ev = burn.unburned_fill(ev)                 # whole-record "pre" events: burned shares 0, clocks NaN
    S = cfg["season"]
    t = part("PPET_90 / season", "climate", lambda: season.event_features(ev, P, lon, ghash, S["gap_days"],
                                                                           S["clip_at_ignition"]))
    if t is not None:
        ev = ev.merge(t, on="event_id", how="left")
if "--no-veg" not in sys.argv:
    ee_init()
    burned = ev[ev.fire_id.ne("")] if "phase" in ev else ev          # no fire, no recovery to measure
    ev = ev.merge(veg.build(burned, P), on="event_id", how="left")

# target
ev["Q_cms"] = ev.peak_cfs * CFS_TO_CMS
ev["PeakArea"] = ev.Q_cms / ev.gage_id.map(poly.to_crs(5070).area / 1e6)     # the polygon's area (= DRAIN_SQKM)
ev["geom_hash"] = ev.gage_id.map(ghash)

out = P["s06"] / f"event_table_{stamp}.parquet"
if out.exists():                                      # outputs are never overwritten
    sys.exit(f"{out} exists; rerun in a second")
ev.to_parquet(out)
ev.to_csv(out.with_suffix(".csv"), index=False)
cov = ev.notna().mean().rename("non_null").to_frame()
cov.to_csv(P["s06"] / f"coverage_{stamp}.csv")
low = cov[cov.non_null < 0.9]
print(f"06: {len(ev)} events x {ev.shape[1]} columns, {ev.gage_id.nunique()} basins -> {out.name}")
for x in missing:
    print("   MISSING cache, columns absent:", x)
if len(low):
    print("columns under 90% filled:", low.non_null.round(3).to_dict())
