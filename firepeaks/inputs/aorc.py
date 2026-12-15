""" pull per-cell hourly AORC (precip, and 2 m temperature for the storm's rain/snow split) and store it as
int16 parquet so that its much more memory efficient than full csvs

The summaries (max, mean, weighted mean, wet fraction, burned only, rain fraction) are computed from these files later

layout   {aorc_cells}/basins.csv                      gage_id -> cellset (a hash of the cell set, so a re-delineated
                                                      basin gets a new folder instead of the old basin's data)
         {aorc_cells}/<cellset>/cells.parquet         i, j, lat, lon, frac (share of the cell inside the basin), centre, col
         {aorc_cells}/<cellset>/<year>.parquet        APCP_surface, raw int16 (x 0.1 = mm), one column per cell
         {aorc_cells}/<cellset>/tmp/<year>.parquet    TMP_2maboveground, raw int16 (x 0.1 = K)
basins   the snow step's: every gage with a ready pair, vetted polygon (flow_screen/basins_checked.gpkg)
years    per gage, its ready pairs' windows (pre_start -> post_end); a tile group pulls the union of its members' years
times    AORC stamps are UTC and hour-ENDING (precip at 05:00 fell 04:00-05:00); temperature is the value at the stamp

python -m firepeaks.inputs.aorc   -> the plan (basins, tile groups, jobs), no pull and nothing written
"""

from __future__ import annotations
import hashlib, os, sys, threading, time, warnings
from concurrent.futures import ThreadPoolExecutor, as_completed
from functools import lru_cache
from pathlib import Path
import numpy as np
import pandas as pd
import geopandas as gpd

# CONFIG
BUCKET = "noaa-nws-aorc-v1-1-1km"
VARS = {"apcp": ("APCP_surface", ""),           # short name -> (zarr variable, subfolder)
        "tmp": ("TMP_2maboveground", "tmp")}
FILL = -32767         # missing value into the raw int16
SCALE = 0.1           # raw int16 * scale = mm (apcp) or K (tmp)
CHUNK_LAT, CHUNK_LON = 128, 256   # zarr chunk shape (the time chunk is 144 h)
FIRST_YEAR = 1979     # AORC starts 1979-02-01
EA = 5070            # CONUS Albers of course
STORE = Path(__file__).resolve().parents[2] / "cache" / "aorc_cells"
_LOCK = threading.Lock()

@lru_cache(maxsize = 1)
def _s3():
    import s3fs
    return s3fs.S3FileSystem(anon = True) # one filesystem for the whole run

@lru_cache(maxsize = 64)
def open_year(year: int):
    """one year of AORC as raw int16 (mask_and_scale = False skips the float64 conversion)"""
    import s3fs, xarray as xr
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return xr.open_zarr(s3fs.S3Map(f"{BUCKET}/{year}.zarr", s3 =_s3()),
                            consolidated=True, mask_and_scale=False)


@lru_cache(maxsize = 1)
def grid():
    """cell-centre corrdinates read from the store,
    the spacing is not exact, so dont compute from an origin"""
    ds = open_year(2000)
    return ds.latitude.values, ds.longitude.values

def basin_cells(geom, crs) -> pd.DataFrame:
    """Every AORC cell whose outline touches the basin,
    with frac share of the cell's area inside the basin (albers CONUS)
    centre True if the cell centre is inside
    col  grid index, column name used in yr files """
    from shapely import box
    lat, lon = grid()
    hlat, hlon = abs(np.diff(lat).mean()) / 2, abs(np.diff(lon).mean()) / 2
    basin = gpd.GeoSeries([geom], crs = crs)
    minx, miny, maxx, maxy = basin.to_crs(4326).total_bounds
    i = np.where((lat + hlat >= miny) & (lat - hlat <= maxy))[0]
    j = np.where((lon + hlon >= minx) & (lon - hlon <= maxx))[0]
    I, J = (a.ravel() for a in np.meshgrid(i, j, indexing="ij"))
    cy, cx = lat[I], lon[J]
    boxes = gpd.GeoSeries(box(cx - hlon, cy - hlat, cx + hlon, cy + hlat), crs = 4326).to_crs(EA)
    b = basin.to_crs(EA).iloc[0]
    inter = boxes.intersection(b).area.to_numpy()
    keep = inter > 0
    cells = pd.DataFrame({"i": I[keep], "j": J[keep], "lat": cy[keep], "lon": cx[keep],
                          "frac": inter[keep] / boxes.area.to_numpy()[keep]})
    pts = gpd.GeoSeries(gpd.points_from_xy(cells.lon, cells.lat), crs = 4326).to_crs(EA)
    cells["centre"] = pts.within(b).to_numpy()
    cells["col"] = cells.i.astype(str) + "_" + cells.j.astype(str)
    return cells

def register(name: str, geom, crs, store: Path = STORE, write: bool = True) -> tuple[Path, pd.DataFrame]:
    """cells.parquet for a basin, and name -> folder in basins.csv (write=False: compute only).
    the folder is named by a hash of the cell set, so a re-delinated basin gets a
    new folder instead of the old basin's data"""
    cells = basin_cells(geom, crs)
    key = np.column_stack([cells.i, cells.j, (cells.frac * 1e4).round()]).astype("int64")
    cid = hashlib.sha1(key.tobytes()).hexdigest()[:12]           # weights too: two polygons on one cell set differ
    folder = Path(store) / cid
    if not write:
        return folder, cells
    folder.mkdir(parents = True, exist_ok= True)
    if not (folder / "cells.parquet").exists():
        cells.to_parquet(folder / "cells.parquet")
    index = Path(store) / "basins.csv"
    with _LOCK:
        idx = pd.read_csv(index, dtype=str) if index.exists() else pd.DataFrame(columns = ["name", "cellset"])
        idx = idx[idx.name != str(name)]
        idx = pd.concat([idx, pd.DataFrame({"name": [str(name)], "cellset": [cid]})])
        idx.to_csv(index, index= False)
    return folder, cells

def folder_for(name: str, store: Path = STORE) -> Path:
    """the folder for a basin name """
    idx = pd.read_csv(Path(store) / "basins.csv", dtype= str).set_index("name")
    return Path(store) / idx.loc[str(name), "cellset"]


def _file(folder: Path, var: str, year: int) -> Path:
    return Path(folder) / VARS[var][1] / f"{year}.parquet"


def tile_groups(cells: dict[Path, pd.DataFrame]) -> list[list[Path]]:
    """group basins by the zarr tile their middle cell sits in, so neighbours share one fetch.
    a basin spanning two tiles still works, it just pulls the second tile itself"""
    groups: dict[tuple, list[Path]] = {}
    for f, c in cells.items():
        key = (int(c.i.median()) // CHUNK_LAT, int(c.j.median()) // CHUNK_LON)
        groups.setdefault(key, []).append(f)
    return list(groups.values())


def pull_group_year(folders: list[Path], year: int, var: str = "apcp") -> int:
    """fetch one year of one variable for a group of basins in a single read of the union of their cells,
    then split it into each basin's file. skips basins whose file already exists, writes
    through a .tmp so an interrupted run never leaves a half file. returns files written"""
    todo = [f for f in folders if not _file(f, var, year).exists()]
    if not todo:
        return 0
    cells = {f: pd.read_parquet(f / "cells.parquet", columns=["i", "j", "col"]) for f in todo}
    allc = pd.concat(cells.values()).drop_duplicates("col").sort_values(["i", "j"])
    da = open_year(year)[VARS[var][0]]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        arr = da.isel(latitude=("cell", allc.i.to_numpy()),
                      longitude=("cell", allc.j.to_numpy())).values      # (hours, cells) int16
    pos = pd.Series(np.arange(len(allc)), index=allc.col.to_numpy())
    t = pd.DatetimeIndex(da.time.values, name="time_utc")
    for f, c in cells.items():
        df = pd.DataFrame(arr[:, pos[c.col].to_numpy()], index=t, columns=c.col.to_numpy())
        out = _file(f, var, year)
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_suffix(".parquet.tmp")
        df.to_parquet(tmp, compression="zstd")
        os.replace(tmp, out)
    return len(todo)


def jobs_for(groups: list[list[Path]], years, vars=("apcp",)) -> list[tuple]:
    """(group, year, var) jobs. years: one iterable for every basin, or {folder: years} (a group pulls the union)"""
    out = []
    for g in groups:
        ys = set().union(*(years[f] for f in g)) if isinstance(years, dict) else set(years)
        out += [(g, y, v) for y in sorted(ys) for v in vars
                if not all(_file(f, v, y).exists() for f in g)]
    return out


def pull(jobs: list[tuple], workers: int = 4, retries: int = 3) -> list[tuple]:
    """pull every (tile group, year, var) in parallel. the work is network-bound, so threads help
    even on 4 cores. failures are retried with backoff, then returned rather than raised so
    one bad year doesn't stop a long run. rerun the same call to fill whatever failed"""

    def run1(g, y, v):
        for k in range(retries):
            try:
                return pull_group_year(g, y, v)
            except Exception:
                if k == retries - 1:
                    raise
                time.sleep(2 ** k)

    failed, done, t0 = [], 0, time.time()
    with ThreadPoolExecutor(workers) as ex:
        futs = {ex.submit(run1, g, y, v): (g, y, v) for g, y, v in jobs}
        for fut in as_completed(futs):
            g, y, v = futs[fut]
            done += 1
            try:
                n = fut.result()
                print(f"[{done}/{len(jobs)}] {v} {y} {len(g)} basins, {n} written  {time.time() - t0:.0f}s", flush=True)
            except Exception as e:
                failed.append((g, y, v, repr(e)))
                print(f"[{done}/{len(jobs)}] {v} {y} FAILED {e!r}", flush=True)
    return failed


def read_var(folder: Path, var: str, start, end, cols=None) -> pd.DataFrame:
    """hourly per-cell values (float32, NaN where AORC is missing) for [start, end] UTC (naive or tz-aware):
    apcp in mm, tmp in deg C"""
    start, end = (pd.Timestamp(x).tz_convert(None) if pd.Timestamp(x).tzinfo else pd.Timestamp(x) for x in (start, end))
    parts = []
    for y in range(start.year, end.year + 1):
        p = _file(folder, var, y)
        if not p.exists():
            raise FileNotFoundError(f"{p} not pulled yet")
        parts.append(pd.read_parquet(p, columns=cols).loc[start:end])
    raw = pd.concat(parts)
    v = raw.where(raw != FILL).astype("float32") * np.float32(SCALE)
    return v - np.float32(273.15) if var == "tmp" else v


def read_precip(folder: Path, start, end, cols=None) -> pd.DataFrame:
    """hourly per-cell depth in mm (float32, NaN where AORC is missing) for [start, end] UTC"""
    return read_var(folder, "apcp", start, end, cols)


def read_cells(folder: Path) -> pd.DataFrame:
    """the cell table, indexed by column name, for weights (frac) and subsets (centre)"""
    return pd.read_parquet(Path(folder) / "cells.parquet").set_index("col")


def run(cfg: dict, P: dict, dry: bool = False, b=None, need=None) -> None:
    """b / need: basins (gage_id, geometry) and gage -> years to pull instead of the study set's (literature step)"""
    from firepeaks.inputs.common import screened_basins
    from firepeaks.inputs.snow import years_needed
    a = cfg["inputs"]["aorc"]
    store = Path(P["aorc_cells"])
    if b is None:
        need = years_needed(cfg, P)
        b = screened_basins(P, need)
    last = pd.Timestamp.now().year - 1 if a.get("last_year") is None else int(a["last_year"])
    reg = {g: register(g, geom, b.crs, store, write=not dry) for g, geom in zip(b.gage_id, b.geometry)}
    cells = {f: c for f, c in reg.values()}
    years: dict[Path, set[int]] = {}
    for g, (f, _) in reg.items():
        years.setdefault(f, set()).update(y for y in need[g] if a.get("first_year", FIRST_YEAR) <= y <= last)
    jobs = jobs_for(tile_groups(cells), years, tuple(a["vars"]))
    print(f"   aorc: {len(b)} basins, {len(cells)} cell sets, {len(tile_groups(cells))} tile groups, "
          f"vars {a['vars']}, years to {last}: {len(jobs)} (group, year, var) jobs to pull")
    if dry or not jobs:
        return
    failed = pull(jobs, a["workers"], a["retries"])
    print(f"   aorc: {len(failed)} jobs failed" + ("; rerun the step to fill them" if failed else ""))


if __name__ == "__main__":                                   # python -m firepeaks.inputs.aorc -> the plan, no pull
    from firepeaks.config import load
    cfg, P = load(sys.argv[1] if len(sys.argv) > 1 else None)
    run(cfg, P, dry=True)
