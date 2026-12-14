"""Storm spatial structure over the basin, per event, from the per-cell AORC depth over the burst.
Definitions and reasons: lab/experiments/feature-redefinitions/README.md.

P_c = cell c's depth summed over the burst hours (mm); w_c = the cell's share inside the basin (area weight). Every
basin cell counts, wet or dry (decided 2026-12-09): a storm that misses half the basin is non-uniform over the basin.

CoefVar   population coefficient of variation of P over the basin: sqrt(sum w (P - Pbar)^2 / sum w) / Pbar,
          Pbar = sum w P / sum w. 0 = uniform. NaN for a burst with no rain
D1        Zoccatelli et al. (2011) delta_1: the rain-weighted mean FLOW distance to the outlet over the area-weighted
          mean flow distance, (sum w P d / sum w P) / (sum w d / sum w), d_c = mean D8 flow distance of the cell's
          in-basin pixels (input step flowdist). < 1 rain concentrated near the outlet, > 1 toward the head. Cells
          with no distance (none of their pixels drains to the outlet on the DEM) are left out of both means
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def storm_geometry(p: pd.DataFrame, w: pd.Series, d_km: pd.Series | None) -> dict:
    """p: hourly per-cell depth over the burst (columns = cells); w: cell weights; d_km: cell flow distance or None"""
    depth = p[w.index].sum(axis=0, min_count=1)
    ok = depth.notna() & (w > 0)
    P, W = depth[ok].to_numpy(float), w[ok].to_numpy(float)
    out = dict(CoefVar=np.nan, D1=np.nan, D1_cells_frac=np.nan)
    if not len(P) or W.sum() <= 0:
        return out
    mu = (W * P).sum() / W.sum()
    if mu > 0:
        out["CoefVar"] = float(np.sqrt((W * (P - mu) ** 2).sum() / W.sum()) / mu)
    if d_km is not None:
        d = d_km.reindex(depth.index)[ok].to_numpy(float)
        k = np.isfinite(d)
        out["D1_cells_frac"] = float(W[k].sum() / W.sum())
        if k.any() and (W[k] * P[k]).sum() > 0:
            num = (W[k] * P[k] * d[k]).sum() / (W[k] * P[k]).sum()
            den = (W[k] * d[k]).sum() / W[k].sum()
            out["D1"] = float(num / den) if den > 0 else np.nan
    return out
