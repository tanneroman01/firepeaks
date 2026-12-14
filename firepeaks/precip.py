""" Helper Functions imported by 03_precip.py 
    These summarize raw gridded AORC precip in a watershed to a watershed timeseries 
    Adapted from 7_SummarizeAORCData_weights_full.py (Canham and Lane 2025, Casey update 2026)
    
    Inputs are the two files that the script (03_precip.py) will read: 
        raw precip (wide CSV, a Date column, then one column per AORC cell, headed with coords)
        points info (one row per cell, POINT_Y (lat), POINT_X (lon), weight, and optionally BHmodhighP

    summaries per time step outputed: 
        Max    max of the weighted cell values 
        WetAvg mean of the weighted cell values over all cells 
        StormAvg meean of the weighted cell values over wet cells only (weighted value != 0)
        Sum      sum of the weighted cell values 
        WtdMean   sum(w*p) / sum(w), the weight normalized basin mean (NEW )

        
    Purpose of each function: 
        coord_key 
            keep script from breaking if two files are written with different precision (matching by astype(str)
            breaks if compared exactly) 
        read_raw_precip 
            parse te dates into the index and rename each column with the coord_key, date in index means can be joined 
            to flow series easily 
        clean_precip 
            replace values above or below [min, max] and print n replaced
        read_cell_weights 
            reads the points file keyed the same way and keep all columns 





        summarize
            takes in memore data rather than file paths so that you can also feed it cells pulled
            from the zarr store at run time (e.g. for inference stage)
        max_cells, footprint, footprint_mean
            the two spatial aggregations the storm metrics use (05_metrics, firepeaks/aggregate.py):
            the watershed MAXIMUM (wettest cell >= 0.5 inside) for peak intensity, and the mean over the STORM
            footprint (cells wet in at least one storm hour) for everything else
        basin_hourly
            summarize() over every pulled year of a basin in the per-cell AORC cache (03_precip)
    """


from __future__ import annotations 
import numpy as np 
import pandas as pd  
from pathlib import Path 





# -------------------------- CONFIG --------------------------------
PRECIP_MAX_MM = 125.0 # we treat hourly values above this as errors (5 in of rain in an hr is physically possible but sooo unlikely)
COORD_DIGITS = 4 # AORC spacing is 1/120 deg, so 4 decimals keep cells unique 
WET_MM = 0.1     # precip needed @ AORC resolution to count as wet
MAX_MIN_FRAC = 0.5   # cells at least half inside the basin can set the Max 


#------------------------------FUNCTIONS------------------------------------

def coord_key(lat, lon, ndigits: int = COORD_DIGITS) -> str: 
    """the lat/lon str used to match a precip column to its weight, round both sides to same # such that eg 40.1 and 40.00001 match"""
    return f"{round(float(lat), ndigits):.{ndigits}f},{round(float(lon), ndigits):.{ndigits}f}"

def read_raw_precip(path, date_col: str = "Date", ndigits: int = COORD_DIGITS) -> pd.DataFrame: 
    """read a *_raw_precip.csv into a wide frame, Datetimeindex, one column per cell with the column 
     names rewritten by coord key """
    df = pd.read_csv(path)
    df[date_col] = pd.to_datetime(df[date_col])
    df = df.set_index(date_col)
    keys = []
    for c in df.columns: 
        lat, lon = str(c).split(",")
        keys.append(coord_key(lat, lon, ndigits))
    if len(set(keys)) != len(keys): 
        raise ValueError(f"{path}: two cell columns collapse tp the same key at {ndigits} decimals!")
    df.columns = keys
    return df 

def clean_precip(precip: pd.DataFrame, lo: float = 0.0, hi: float = PRECIP_MAX_MM, 
                 fill: float = 0.0) -> pd.DataFrame: 
    """replace values outside of [lo, hi] and report n replace"""
    bad = (precip > hi) | (precip < lo)
    n_bad = int(bad.to_numpy().sum())
    if n_bad:
        print(f"{n_bad} values outside of [{lo}, {hi}] replaced with {fill}")
    return precip.mask(bad, fill)


def read_cell_weights(path, lat: str = "POINT_Y", lon: str = "POINT_X", ndigits: int = COORD_DIGITS) -> pd.DataFrame: 
    """read a *points_info.csv and index it by coord_key, keep every column so they can be used for weighting and subsetting"""
    pts = pd.read_csv(path)
    pts.index = [coord_key(a, b, ndigits) for a, b in zip(pts[lat], pts[lon])]
    if pts.index.duplicated().any(): 
        raise ValueError(f"{path}: duplicated cell coordinates")
    return pts 
 


def align_weights(precip: pd.DataFrame, points: pd.DataFrame, weight: str = "weight", strict: bool = True) -> pd.Series: 
    """The weight for each precip column, raise if cell with no weight exists unless strict = False"""
    w = points[weight].reindex(precip.columns)
    missing = w.index[w.isna()].to_list()
    if missing: 
        msg = f"{len(missing)} columns out of {len(w)} have no weight"
        if strict: 
            raise KeyError(msg)
        print("oops:" + msg)
    return w 

def select_cells(points: pd.DataFrame, col: str = "BHmodhighP", min_value: float = 50.0) -> list[str]: 
    """cells to keep for a burned-only summary if desired, e.g cells > 50% mod/high severity"""
    return points.index[points[col] >= min_value].to_list()

def max_cells(weights: pd.Series, min_frac: float = MAX_MIN_FRAC) -> pd.Index:
    """cells allowed to set the watershed MAXIMUM: at least min_frac inside the basin. A basin with none (smaller than
    a cell) falls back to its most-inside cell, so every basin has a max"""
    w = weights.astype(float)
    c = w.index[w >= min_frac]
    return c if len(c) else w.index[[int(np.argmax(w.to_numpy()))]]


def summarize(precip: pd.DataFrame, weights: pd.Series, wet_mm: float = WET_MM, min_frac: float = MAX_MIN_FRAC,
              cell_km2: pd.Series | None = None) -> pd.DataFrame:
    """ per timestep basin summaries, precip is unweighted depth per cell, weight is the fraction of each cell inside the basin
        Max       wettest cell (cells >= min_frac inside; max_cells)
        Mean      sum(w p) / sum(w) over cells with data (the basin mean)
        WetAvg    the same over wet cells only (p >= wet_mm): the mean over that HOUR's footprint
        WetFrac   weighted share of the basin that is wet that hour
        Vol_m3    with cell_km2: sum(w p cell_km2) x 1e3"""
    w = weights.astype(float)
    missing = w.index.difference(precip.columns)
    if len(missing):
        raise KeyError(f"{len(missing)} weighted cells have no precip column")
    p = precip[w.index]
    wp = p.mul(w, axis=1)
    is_wet = p >= wet_mm
    area_have = p.notna().mul(w, axis=1).sum(axis=1).replace(0, np.nan)
    area_wet = is_wet.mul(w, axis=1).sum(axis=1)
    out = pd.DataFrame(index=p.index)
    out["Max"] = p[max_cells(w, min_frac)].max(axis=1)
    out["Mean"] = wp.sum(axis=1) / area_have
    out["WetAvg"] = wp.where(is_wet).sum(axis=1) / area_wet.replace(0, np.nan)
    out["WetFrac"] = area_wet / area_have
    if cell_km2 is not None:
        out["Vol_m3"] = p.mul(w * cell_km2.reindex(w.index), axis=1).sum(axis=1) * 1e3
    return out.astype("float32")


def footprint(precip: pd.DataFrame, wet_mm: float = WET_MM) -> pd.Series:
    """the STORM footprint: cells with >= wet_mm in at least one hour of `precip` (the storm's hours). bool per cell"""
    return (precip >= wet_mm).any(axis=0)


def footprint_mean(precip: pd.DataFrame, weights: pd.Series, fp: pd.Series) -> pd.Series:
    """hourly weighted mean over a fixed footprint: sum(w p) / sum(w) over the footprint cells (NaN: no footprint)"""
    c = fp.index[fp.to_numpy()]
    if not len(c):
        return pd.Series(np.nan, index=precip.index)
    w = weights[c].astype(float)
    p = precip[c]
    have = p.notna().mul(w, axis=1).sum(axis=1).replace(0, np.nan)
    return p.mul(w, axis=1).sum(axis=1) / have


def summarize_files(raw_file, points_file, out_file = None, burned_col: str | None = None,
                    burned_min: float = 50.0, fill: float = 0.0) -> pd.DataFrame:
    """The whole looop for one watershed, read, clean, weight, summarize, and optionally write (Casey's wide-CSV
    format). burned_col: summarize only the cells with burned_col >= burned_min"""
    precip = clean_precip(read_raw_precip(raw_file), fill = fill)
    points = read_cell_weights(points_file)
    weights = align_weights(precip, points)
    if burned_col:
        weights = weights[select_cells(points, burned_col, burned_min)]
    out = summarize(precip, weights)
    if out_file is not None:
        out.to_parquet(out_file)
    return out


def read_hourly(s03: Path, gage: str, start=None, end=None) -> pd.DataFrame:
    """a gage's 03_precip summaries ({s03}/<gage>/<year>.parquet), stamp time, naive UTC; [start, end] optional"""
    files = sorted((Path(s03) / str(gage)).glob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"{Path(s03) / str(gage)}: no 03_precip output (run 03_precip.py)")
    if start is not None:
        files = [f for f in files if pd.Timestamp(start).year <= int(f.stem) + 1]
    if end is not None:
        files = [f for f in files if int(f.stem) <= pd.Timestamp(end).year + 1]
    h = pd.concat([pd.read_parquet(f) for f in files]).sort_index() if files else pd.DataFrame()
    return h.loc[start:end] if len(h) else h


def basin_hourly(folder: Path, years=None, wet_mm: float = WET_MM, min_frac: float = MAX_MIN_FRAC) -> pd.DataFrame:
    """summarize() for every pulled year of a basin in the AORC cache (inputs/aorc.py); stamp time (hour-ending, UTC)"""
    from firepeaks.inputs import aorc
    w = aorc.read_cells(folder).frac
    ys = sorted(int(p.stem) for p in Path(folder).glob("*.parquet") if p.stem.isdigit())
    ys = [y for y in ys if years is None or y in set(years)]
    parts = [summarize(clean_precip(aorc.read_precip(folder, f"{y}-01-01", f"{y}-12-31 23:00"), fill=np.nan), w,
                       wet_mm, min_frac) for y in ys]
    return pd.concat(parts) if parts else pd.DataFrame(columns=["Max", "Mean", "WetAvg", "WetFrac"])



# a different approach to summarize_files that uses chucking (yet to check if this improves memory usage but should)





# next issues to keep in mind: 
# AORC times are UTC, these are time zone unawater, NWIS IV come back in local time, make sure to convert before any pairing 
# 
    
