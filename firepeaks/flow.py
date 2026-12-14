"""NWIS discharge: the IV period-of-record catalog, the 15-min record, and the annual peak file.
Network calls are made only by the inputs steps (firepeaks/inputs/flow_screen.py); the pipeline reads the cache.

The 15-min record comes from the USGS Water Data API (/continuous, api.waterdata.usgs.gov), which needs a free key in
.env as USGS_API (https://api.waterdata.usgs.gov/signup/). Requests are paced to the key's hourly limit (the
X-RateLimit-Limit header, 1,000/h on 2026-11-24). Until 2026-11-24 it came from the legacy IV service (one gage-year:
~105 s, vs ~3.5 s here; same timestamps and values, lab/experiments/flow-pull-speed). The catalog and peak files still
use the legacy services (one request per 100 sites / per gage).

cache
    {iv_cache}/<gage>/<year>.parquet   q_cfs_<series> (float) and qual_<series> (str) per 00060 series, naive-UTC index.
                                       <series> is the legacy methodID for years cached before 2026-11-24 and the API's
                                       time_series_id after; load_iv merges any mix. qual_ is the approval code (A / P)
                                       then the qualifiers: legacy short codes (e, Ice, [91]) or API names (ESTIMATED,
                                       ICE). An empty file means NWIS had nothing that year, so it is not asked again.
                                       The current year is re-fetched (it was incomplete).
    {peak_cache}/<gage>.rdb            raw NWIS peak file ('# none' when NWIS has no peaks)
    iv_catalog.csv                     site_no, begin_date, end_date, count_nu of 00060 IV ('uv'); sites asked with no
                                       IV discharge are kept with empty dates so they are not asked again
"""
from __future__ import annotations
import gzip, io, json, os, time, urllib.parse, urllib.request
from pathlib import Path
import pandas as pd

OGC_URL = "https://api.waterdata.usgs.gov/ogcapi/v0/collections/continuous/items"
SITE_URL = "https://waterservices.usgs.gov/nwis/site/"
PEAK_URL = "https://nwis.waterdata.usgs.gov/nwis/peak"
UA = {"User-Agent": "firepeaks"}
NODATA = -999999
APPROVAL = {"Approved": "A", "Provisional": "P"}
_pace = {"last": 0.0, "gap": 3.7}           # Water Data API: start of the previous request, seconds between starts


def _utc(t) -> pd.Timestamp:
    t = pd.Timestamp(t)
    return t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")


def _get(url: str, params: dict, retries: int = 3, timeout: int = 180) -> str | None:
    """GET with backoff; None when NWIS answers 404 (its way of saying 'no data')"""
    q = url + "?" + urllib.parse.urlencode(params, safe=",")
    for k in range(retries):
        try:
            with urllib.request.urlopen(urllib.request.Request(q, headers=UA), timeout=timeout) as r:
                return r.read().decode("utf-8")
        except Exception as e:
            if getattr(e, "code", None) == 404:
                return None
            if k == retries - 1:
                raise
            time.sleep(5 * (k + 1))


def _rdb(txt: str) -> pd.DataFrame:
    lines = [l for l in txt.splitlines() if l and not l.startswith("#")]
    if len(lines) < 3:
        return pd.DataFrame()
    return pd.read_csv(io.StringIO("\n".join([lines[0]] + lines[2:])), sep="\t", dtype=str)


# ------------------------------------------------------------------ catalog (period of record)

def iv_catalog(sites, cache_file: Path, batch: int = 100, fetch: bool = True, pause: float = 1.0) -> pd.DataFrame:
    """first/last date and count of 00060 IV per site, from the site service (seriesCatalogOutput). Cached; only
    sites not yet asked are fetched"""
    cache_file = Path(cache_file)
    cols = ["site_no", "begin_date", "end_date", "count_nu"]
    have = pd.read_csv(cache_file, dtype={"site_no": str}) if cache_file.exists() else pd.DataFrame(columns=cols)
    todo = sorted(set(sites) - set(have.site_no))
    if todo and fetch:
        parts = [have]
        for i in range(0, len(todo), batch):
            ask = todo[i:i + batch]
            txt = _get(SITE_URL, {"format": "rdb", "sites": ",".join(ask), "seriesCatalogOutput": "true",
                                  "outputDataTypeCd": "iv", "siteStatus": "all"})
            t = _rdb(txt) if txt else pd.DataFrame()
            if len(t):
                t = t[(t.parm_cd == "00060") & (t.data_type_cd == "uv")]
                t = (t.assign(count_nu=pd.to_numeric(t.count_nu, errors="coerce"))
                     .groupby("site_no").agg(begin_date=("begin_date", "min"), end_date=("end_date", "max"),
                                             count_nu=("count_nu", "sum")).reset_index())
            got = set(t.site_no) if len(t) else set()
            parts += [t, pd.DataFrame({"site_no": [s for s in ask if s not in got]})]
            print(f"   iv catalog {min(i + batch, len(todo))}/{len(todo)} sites asked, {len(got)} with IV discharge",
                  flush=True)
            time.sleep(pause)
        have = pd.concat(parts, ignore_index=True)[cols]
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        have.to_csv(cache_file, index=False)
    out = have[have.site_no.isin(set(sites))].copy()
    for c in ("begin_date", "end_date"):
        out[c] = pd.to_datetime(out[c])
    return out


# ------------------------------------------------------------------ IV record

def _ogc_page(url: str, params: dict | None, retries: int = 30) -> dict:
    """one page from the Water Data API, paced to the key's hourly limit. 429 (over the limit) and 5xx / network errors
    wait and retry; other errors, or `retries` failures, raise"""
    from firepeaks.config import env
    q = url + ("?" + urllib.parse.urlencode(params) if params else "")
    req = urllib.request.Request(q, headers={**UA, "Accept-Encoding": "gzip", "X-Api-Key": env("USGS_API")})
    for k in range(retries):
        wait = _pace["gap"] - (time.time() - _pace["last"])
        if wait > 0:
            time.sleep(wait)
        _pace["last"] = time.time()
        try:
            with urllib.request.urlopen(req, timeout=300) as r:
                limit = int(r.headers.get("X-RateLimit-Limit") or 0)
                if limit:
                    _pace["gap"] = 3600 / limit * 1.02
                body = r.read()
                if r.headers.get("Content-Encoding") == "gzip":
                    body = gzip.decompress(body)
                return json.loads(body)
        except Exception as ex:
            code = getattr(ex, "code", None)
            if k == retries - 1 or (code is not None and code < 500 and code != 429):
                raise
            pause = 120 if code == 429 else min(10 * (k + 1), 120)
            print(f"      Water Data API {code or type(ex).__name__}; retry in {pause}s", flush=True)
            time.sleep(pause)


def fetch_iv_year(gage: str, year: int, cache: Path) -> bool:
    """fetch one UTC calendar year of 15-min discharge (instantaneous, statistic 00011) into the cache; False if it was
    already there (the current year is re-fetched). The API works in UTC, so the window is exactly the UTC year"""
    out = Path(cache) / gage / f"{year}.parquet"
    if out.exists() and year < pd.Timestamp.now().year:
        return False
    params = {"monitoring_location_id": f"USGS-{gage}", "parameter_code": "00060", "statistic_id": "00011",
              "time": f"{year}-01-01T00:00:00Z/{year + 1}-01-01T00:00:00Z", "limit": 50000, "f": "json",
              "properties": "time_series_id,statistic_id,time,value,approval_status,qualifier"}
    rows, url = [], OGC_URL
    while url:                                  # 50,000 rows a page (~1.4 years of 15-min data)
        page = _ogc_page(url, params)
        rows += [f["properties"] for f in page.get("features", [])]
        url = next((l["href"] for l in page.get("links", []) if l.get("rel") == "next"), None)
        params = None                           # the next link carries the query
    d = pd.DataFrame(rows)
    cols = {}
    if len(d):
        d = d[d.statistic_id == "00011"].assign(t=lambda x: pd.to_datetime(x.time, utc=True, format="ISO8601"))
        for ts, g in d.groupby("time_series_id"):
            g = g.drop_duplicates("t").set_index("t").sort_index()
            q = pd.to_numeric(g.value, errors="coerce")
            cols[f"q_cfs_{ts}"] = q.mask(q <= NODATA)
            qual = g.qualifier.map(lambda x: ",".join(map(str, x)) if isinstance(x, (list, tuple)) else (x or ""))
            code = g.approval_status.map(APPROVAL).fillna(g.approval_status.fillna(""))
            cols[f"qual_{ts}"] = code + qual.where(qual == "", "," + qual)
    if cols:
        df = pd.DataFrame(cols).sort_index()
        df = df[df.index.year == year]
        df.index = df.index.tz_convert(None)
    else:
        df = pd.DataFrame(index=pd.DatetimeIndex([]))
    df.index.name = "time_utc"
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".parquet.tmp")
    df.to_parquet(tmp)
    os.replace(tmp, out)                      # never leaves a half-written year behind
    return True


def pull_iv(gage: str, years, cache: Path) -> tuple[int, list[int]]:
    """fetch every listed year not yet cached; returns (years fetched, years that failed). A failed year is not cached,
    so the next run asks again"""
    n, failed = 0, []
    for y in sorted(set(years)):
        if y > pd.Timestamp.now().year:
            continue
        try:
            n += fetch_iv_year(gage, y, cache)
        except Exception as ex:
            print(f"      {gage} {y} failed, skipped ({type(ex).__name__}: {ex})", flush=True)
            failed.append(y)
    return n, failed


def load_iv(gage: str, cache: Path, start=None, end=None, fetch: bool = False) -> pd.Series:
    """the gage's 15-min discharge (cfs, UTC index) from the cache. Where NWIS has several series (methods), the one
    with the most data wins and the others fill its gaps. fetch=True is for interactive use only"""
    if fetch and start is not None and end is not None:
        pull_iv(gage, range(pd.Timestamp(start).year, pd.Timestamp(end).year + 1), cache)
    parts = [p for p in (pd.read_parquet(f) for f in sorted((Path(cache) / gage).glob("*.parquet"))) if len(p)]
    if not parts:
        return pd.Series(dtype=float, index=pd.DatetimeIndex([], tz="UTC"), name="q_cfs")
    q = pd.concat(parts).sort_index()
    qc = sorted((c for c in q.columns if c.startswith("q_cfs_")), key=lambda c: -q[c].notna().sum())
    if not qc:
        return pd.Series(dtype=float, index=pd.DatetimeIndex([], tz="UTC"), name="q_cfs")
    s = q[qc].bfill(axis=1).iloc[:, 0].dropna()
    s = s[~s.index.duplicated()]
    s.index = s.index.tz_localize("UTC")
    if start is not None:
        s = s.loc[_utc(start):]
    if end is not None:
        s = s.loc[:_utc(end)]
    return s.rename("q_cfs")


def days_with_data(q: pd.Series, start, end) -> int:
    """number of calendar days (UTC) in [start, end] with any discharge value"""
    start, end = _utc(start), _utc(end)
    return int(q.loc[start:end].index.normalize().nunique()) if end > start else 0


def coverage(q: pd.Series, start, end) -> float:
    """share of days in [start, end] with any discharge value"""
    start, end = _utc(start), _utc(end)
    n = (end - start) / pd.Timedelta(days=1)
    return days_with_data(q, start, end) / n if n > 0 else 0.0


# ------------------------------------------------------------------ annual peaks

def annual_peaks(gage: str, cache: Path, fetch: bool = True) -> pd.DataFrame:
    """the NWIS peak file. peak_dt = date plus time where NWIS has one (LOCAL time, labelled UTC: compare with a >= 1 day
    tolerance). peak_cd keeps the qualification codes (5/6 = regulation or diversion, C = urbanization etc.)"""
    p = Path(cache) / f"{gage}.rdb"
    empty = pd.DataFrame(columns=["peak_dt", "peak_va", "peak_cd", "peak_tm_known"])
    if not p.exists():
        if not fetch:
            return empty
        txt = _get(PEAK_URL, {"site_no": gage, "agency_cd": "USGS", "format": "rdb"}, timeout=120)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(txt or "# none\n", encoding="utf-8")
    t = _rdb(p.read_text(encoding="utf-8"))
    if t.empty:
        return empty
    t["peak_tm_known"] = t.peak_tm.notna() & (t.peak_tm.fillna("").str.strip() != "")
    t["peak_dt"] = pd.to_datetime(t.peak_dt + " " + t.peak_tm.where(t.peak_tm_known, "12:00"), format="%Y-%m-%d %H:%M",
                                  errors="coerce").dt.tz_localize("UTC")
    t["peak_va"] = pd.to_numeric(t.peak_va, errors="coerce")
    return t[["peak_dt", "peak_va", "peak_cd", "peak_tm_known"]].dropna(subset=["peak_dt"])
