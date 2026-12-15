"""Regression tests for logic that has broken before. No network, no caches: python -m pytest tests"""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import firepeaks.events as events
import firepeaks.time_util as timing
from firepeaks.feature_builders.storm_snow import snow_gate
from firepeaks.inputs import burn
from firepeaks.peaks import EventFilter

REPO = Path(__file__).resolve().parents[1]


def _script(name: str):
    spec = importlib.util.spec_from_file_location(name.replace(".py", ""), REPO / "scripts" / name)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_phase_boundaries():
    fires = pd.DataFrame({"gage_id": ["g"], "fire_id": ["F"], "ig_date": [pd.Timestamp("2000-07-01", tz="UTC")],
                          "burned_pct": [40.0]})
    t = pd.to_datetime(["1999-07-01", "2000-06-30", "2000-07-01", "2003-07-01", "2003-07-02", "2010-06-30",
                        "2010-07-01"], utc=True)
    out = events.attribute(pd.DataFrame({"gage_id": "g", "peak_time": t}), fires, 3, 10)
    assert out.phase.tolist() == ["pre", "pre", "post", "post", "recovering", "recovering", "recovered"]
    assert out.fire_id.tolist() == ["", "", "F", "F", "", "", ""]          # a fire only on post events
    assert out.fire_burned_pct.notna().tolist() == [False, False, True, True, False, False, False]


def test_small_fire_does_not_set_phase():
    fires = pd.DataFrame({"gage_id": ["g"], "fire_id": ["F"], "ig_date": [pd.Timestamp("2000-07-01", tz="UTC")],
                          "burned_pct": [2.0]})
    out = events.attribute(pd.DataFrame({"gage_id": "g", "peak_time": pd.to_datetime(["2001-01-01"], utc=True)}),
                           fires, 3, 10, min_pct=5)
    assert out.phase.tolist() == ["pre"]


def test_unburned_record_masks_ten_years():
    idx = pd.date_range("1995-01-01", "2015-01-01", freq="D", tz="UTC")
    q = pd.Series(1.0, index=idx)
    fires = pd.DataFrame({"ig_date": [pd.Timestamp("2000-01-01", tz="UTC")], "burned_pct": [50.0]})
    m = events.unburned_record(q, fires, 10, 5)
    assert m.loc["2000-01-01":"2009-12-31"].isna().all()
    assert m.loc[:"1999-12-31"].notna().all() and m.loc["2010-01-02":].notna().all()


def test_nwis_peak_on_the_iv_minute_gets_its_own_id():
    """09484000, 1996-07-28 00:15 UTC: the NWIS peak and the IV crest it supersedes share the minute"""
    ids = _script("02_peaks.py").event_ids("09484000_", pd.DataFrame({
        "peak_time": pd.to_datetime(["1996-07-28 00:15", "1996-07-28 00:15"], utc=True),
        "source": ["iv", "nwis_peak"]}))
    assert ids == ["09484000_199607280015", "09484000_199607280015_nwis"]


def test_burn_load_keeps_each_gage_of_a_shared_polygon(tmp_path):
    """09183500 / 09183600 share one polygon and so one cache json, which records only the first gage"""
    pd.DataFrame({"gage_id": ["09183500", "09183600"], "fire_id": ["F1", "F1"], "geom_hash": ["h", "h"],
                  "ig_date": ["2021-06-09", "2021-06-09"]}).to_csv(tmp_path / "pairs.csv", index=False)
    (tmp_path / "h_F1.json").write_text(json.dumps(dict(gage_id="09183500", fire_id="F1", ig_date="2021-06-09",
                                                        basin_km2=58.1, burned_km2=7.1, pre_y=2020, ext_y=2022)))
    v = burn.load({"burn": tmp_path})
    assert sorted(v.gage_id) == ["09183500", "09183600"]
    assert not v.duplicated(["gage_id", "fire_id"]).any()


def test_snow_gate():
    m = pd.DataFrame({"snow_pre_max": [0.0, 0.05, np.nan, np.nan, 0.01],
                      "swe_pre_mm": [0.0, 0.0, 1.0, np.nan, np.nan]})
    assert snow_gate(m, 0.05, 1.0).tolist() == ["", "snow", "snow", "no_snow_data", ""]


def test_no_snow_cache_means_no_snow_data():
    ef = EventFilter("g", None)
    f = dict(snow_frac=np.nan, swe_max_mm=np.nan, dom48=1.0, prom_ratio=1.0)
    assert ef.reason(f) == "no_snow_data"


@pytest.mark.parametrize("t, wy", [("2015-09-30", 2015), ("2015-10-01", 2016)])
def test_water_year(t, wy):
    assert timing.water_year(pd.Timestamp(t, tz="UTC")) == wy
    assert timing.water_year(pd.Series(pd.to_datetime([t], utc=True))).tolist() == [wy]


def test_local_day_uses_standard_offset():
    # 2020-07-01 05:30 UTC at lon -111 (UTC-7) is still June 30 locally
    d = timing.local_day(pd.Series(pd.to_datetime(["2020-07-01 05:30"], utc=True)), [-111.0])
    assert d.iloc[0] == pd.Timestamp("2020-06-30")
    assert timing.utc("2020-01-01") == pd.Timestamp("2020-01-01", tz="UTC")
