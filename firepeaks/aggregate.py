""" storm metrics for one event (05_metrics), from the per-cell hourly AORC over its burst (04_windows).

Two spatial aggregations, by design (user, 2026-11-30):
  (i)  peak intensity from the watershed MAXIMUM: each hour's wettest cell among cells >= 0.5 inside the basin
       (precip.max_cells), as the published RREDI features did (Canham & Lane 2026 S3.2.2)
  (ii) everything else from the mean over the STORM FOOTPRINT: the cells with >= footprint_cell_mm in at least one
       burst hour (precip.footprint), weighted by their share inside the basin, one fixed footprint per storm

StormPeakInt_mmh      MI60: max over burst hours of the hourly watershed-max depth            (i)
StormTotalPrecip_mm   footprint-mean depth summed over the burst                               (ii)
StormDuration_h       burst span: first to last wet hour, inclusive (04_windows; dry hours inside are kept)
StormWetHours_h       burst hours that pass the wet test (04_windows)
StormMeanInt_mmh      StormTotalPrecip_mm / StormDuration_h                                    (ii)
StormFootprintFrac    footprint share of the basin (weights)
AntecedentPrecip_mm   BASIN-mean depth (every cell, weighted by its share inside the basin) over the antecedent_days
                      before the burst's first hour: the basin's wetting, not that of the cells the coming storm hits
                      (was the storm-footprint mean; changed 2026-12-14, lab/experiments/feature-redefinitions). A plain
                      total; RREDI summed whole storms STARTING in the prior 6 days
StormMissingCellHours share of (burst hour x footprint cell) values missing in AORC

Times are AORC stamps (hour-ending), as the bursts in 04_windows.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from firepeaks.precip import WET_MM, MAX_MIN_FRAC, footprint, footprint_mean, max_cells

ANTECEDENT_DAYS = 6


def storm_metrics(p: pd.DataFrame, w: pd.Series, p_ante: pd.DataFrame | None = None,
                  footprint_cell_mm: float = WET_MM, min_frac: float = MAX_MIN_FRAC) -> tuple[dict, pd.Series]:
    """p: hourly per-cell depth (mm) over the burst stamps; w: cell weights (share inside the basin); p_ante: the same
    over the antecedent stamps. Returns (metrics, footprint bool per cell) so other features reuse the footprint"""
    w = w.astype(float)
    p = p[w.index]
    fp = footprint(p, footprint_cell_mm)
    mx = p[max_cells(w, min_frac)].max(axis=1)
    fm = footprint_mean(p, w, fp)
    n = len(p)
    tot = float(fm.sum()) if fp.any() else 0.0
    out = dict(StormPeakInt_mmh=float(mx.max()) if mx.notna().any() else np.nan,
               StormTotalPrecip_mm=tot,
               StormDuration_h=float(n),
               StormMeanInt_mmh=tot / n if n else np.nan,
               StormFootprintFrac=float(w[fp].sum() / w.sum()),
               StormMissingCellHours=float(p.loc[:, fp].isna().to_numpy().mean()) if fp.any() else np.nan,
               AntecedentPrecip_mm=np.nan)
    if p_ante is not None:
        every = pd.Series(True, index=w.index)
        out["AntecedentPrecip_mm"] = float(footprint_mean(p_ante[w.index], w, every).sum(min_count=1))
    return out, fp
