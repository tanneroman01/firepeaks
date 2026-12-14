"""Base-flow index and topographic wetness: the two GAGES-II grid statics kept from the USGS NHDPlus V2 catchment
attribute releases (Wieczorek et al.), because no better national source exists. Reasons and the features that left
this module: lab/experiments/feature-redefinitions/README.md.

    BFI_AVE    base-flow index, % (Wolock 2003 grid, interpolated from gaged base-flow separation)   CAT_BFI
    TOPWET     topographic wetness index ln(a / tan b) (Wolock grid)                                  CAT_TWI

Values come from the `nhdplus_attrs` input step: catchment values area-weighted over the basin polygon, weights =
area inside the basin x (1 - NODATA%). QC (not features): cat_cover = catchment area found / basin area, n_cat.
"""
from __future__ import annotations

import pandas as pd

from firepeaks.inputs import nhdplus_attrs

RENAME = {"BFI": "BFI_AVE", "TWI": "TOPWET"}
COLS = list(RENAME.values())
QC = ["cat_cover", "n_cat"]


def basin_features(P: dict, v: pd.DataFrame | None = None) -> pd.DataFrame:
    """gage_id -> geom_hash, BFI_AVE, TOPWET and the QC columns. `v`: nhdplus_attrs.load(P) if already read"""
    v = nhdplus_attrs.load(P) if v is None else v
    return v[["geom_hash", *RENAME, *QC]].rename(columns=RENAME)
