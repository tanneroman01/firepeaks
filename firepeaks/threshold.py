"""take a hydrograph and identify peaks, working in the opposite direction of RREDI, then set a thresh from pre-fire flow """

from bisect import bisect_left

import numpy as np 
import pandas as pd 
from scipy.signal import find_peaks

# some config parameters (tunable)

MIN_SEP_H = 12          #two peaks are independent only if they are >= MIN_SEP_H hours apart
TROUGH_RATIO = 0.75      # AND flow between this drops below TROUGH_RATIO * smaller peak
POT_RATE = 5            # threshold = flow independent peaks exceed POT_RATE times/yr
TROUGH_ORDER_H = 6      # a trough must be the minimum within +/- this many hrs 
MIN_YEARS = 5.0          # shorter pre-fire records get no threshold 
HOURS_PER_YEAR = 8766.0  # account for leap years! 
SQKM_PER_SQMI = 2.58999



def record_years(q: pd.Series) -> float: 
    """record length of the whole pre_fire period sampled in yrs, not calendar gaps so that the masked periods dont count"""
    q = q.sort_index()
    return float(q.resample("1h").mean().notna().sum() / HOURS_PER_YEAR) 

def _range_min(v: np.ndarray):
    """Sparse table for O(1) minimum over v[a:b+1], so the trough test stays fast on decades of hourly flow"""
    table = [v]
    k = 1
    while 2 * k <= len(v):
        prev = table[-1]
        table.append(np.minimum(prev[:-k], prev[k:]))
        k *= 2
    def query(a: int, b: int) -> float:
        lvl = int(np.log2(b - a + 1))
        return float(min(table[lvl][a], table[lvl][b - (1 << lvl) + 1]))
    return query

def independent_peaks(q: pd.Series, sep: pd.Timedelta, trough_ratio: float = 0.75, max_keep: int | None = None) -> pd.Series:
    """Independent peaks, greedy for largest first, following USWRC (1976) Bulletin 17: a candidate is kept only if it is at least
    'sep' from its nearest kept neighbours on both sides (see independence_sep()) AND flow between it and each of those neighbours
    drops below 'trough_ratio' * the smaller of the two peaks. Returned largest first."""
    q = q.dropna().sort_index()
    if q.empty:
        return q.rename("peak")
    v = q.to_numpy(dtype=float)
    t = ((q.index - q.index[0]) / pd.Timedelta(seconds=1)).to_numpy() # seconds since start, convert timestamps to handle irregulr intervals
    sep_s = sep / pd.Timedelta(seconds=1)
    trough = _range_min(v)
    idx, _ = find_peaks(v) # every local maximum is a candidate; independence is decided below
    kept: list[int] = []      # positions, in the order kept (largest first)
    kept_pos: list[int] = []  # the same positions, kept sorted by time
    for p in idx[np.argsort(v[idx], kind="stable")[::-1]]:  # sort then slice to reverse list
        j = bisect_left(kept_pos, p) # get the index where to insert candidate peak in kept positions
        neighbours = ([kept_pos[j - 1]] if j > 0 else []) + ([kept_pos[j]] if j < len(kept_pos) else [])
        if any(abs(t[p] - t[nb]) < sep_s or trough(min(p, nb), max(p, nb)) >= trough_ratio * min(v[p], v[nb])
               for nb in neighbours):
            continue
        kept_pos.insert(j, p)
        kept.append(p)
        if max_keep and len(kept) >= max_keep:
            break
    return q.iloc[kept].rename("peak")
        
    
def pot_threshold(qpre: pd.Series, rate: float = POT_RATE, min_sep_h = MIN_SEP_H, 
                  trough_ratio: float = TROUGH_RATIO, min_years: int = MIN_YEARS) -> dict: 
    """ peaks over threshod for nominal rate (rate), pass in entire pre-fire  series
    """
    y = record_years(qpre)
    m = y * rate
    pk = independent_peaks(qpre, pd.Timedelta(hours = min_sep_h), trough_ratio, max_keep=int(np.ceil(m)) + 2)
    x = pk[pk > 0 ].to_numpy()
    if y < min_years or len(x) < np.ceil(m): 
        val = np.nan
    else: 
        lo = max(int(np.floor(m)), 1)
        hi = min(lo + 1, len(x))
        val = float(np.interp(m, [lo, hi], [x[lo-1], x[hi -1]]))
    return dict(q_thr = val, rate = rate, record_years = y, short_record = y < min_years) # populates short record boolean if short
