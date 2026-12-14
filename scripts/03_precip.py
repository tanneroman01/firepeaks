"""03: hourly basin precipitation summaries per gage, from the per-cell AORC cache (input step `aorc`).

-> {s03}/<gage>/<year>.parquet   index time_utc (AORC stamps, hour-ending, naive UTC), float32 columns
       Max      wettest cell among cells >= precip.max_min_frac inside the basin (the watershed maximum)
       Mean     basin mean, sum(w p) / sum(w)
       WetAvg   mean over that hour's wet cells (>= precip.wet_mm)
       WetFrac  wet share of the basin that hour
   {s03}/<gage>/cellset.txt     the AORC cell set the files were built from
04_windows trims storm windows on these series; 05_metrics reads the per-cell cache directly (the storm footprint
depends on the storm). Incremental: only years on disk in the AORC cache and not yet in {s03} are summarised, so it is
safe to run during the AORC pull (its year files appear atomically) and to rerun afterwards.

python scripts/03_precip.py [config.yaml]
"""
from __future__ import annotations
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
from firepeaks.config import load
from firepeaks.precip import basin_hourly

cfg, P = load(sys.argv[1] if len(sys.argv) > 1 else None)
C = cfg["precip"]
P["s03"].mkdir(parents=True, exist_ok=True)

reg_file = Path(P["aorc_cells"]) / "basins.csv"
if not reg_file.exists():
    sys.exit(f"{reg_file} missing: run the aorc input step first")
reg = pd.read_csv(reg_file, dtype=str).drop_duplicates("name", keep="last")

t_all, n_new, skipped = time.time(), 0, []
for g, cid in zip(reg.name, reg.cellset):
    src = Path(P["aorc_cells"]) / cid
    dst = P["s03"] / g
    have = sorted(int(p.stem) for p in src.glob("*.parquet") if p.stem.isdigit())
    if not have:
        continue
    dst.mkdir(exist_ok=True)
    tag = dst / "cellset.txt"
    if tag.exists() and tag.read_text().strip() != cid:
        skipped.append(g)                       # basin re-delineated since: never overwrite, ask
        continue
    tag.write_text(cid)
    todo = [y for y in have if not (dst / f"{y}.parquet").exists()]
    for y in todo:
        h = basin_hourly(src, [y], C["wet_mm"], C["max_min_frac"])
        h.index.name = "time_utc"
        h.to_parquet(dst / f"{y}.parquet.tmp")
        (dst / f"{y}.parquet.tmp").replace(dst / f"{y}.parquet")
    if todo:
        n_new += len(todo)
        print(f"{g}: {len(todo)} years summarised ({min(todo)}-{max(todo)}), {len(have)} on disk", flush=True)

print(f"\n03_precip: {n_new} gage-years written ({time.time() - t_all:.0f}s)")
if skipped:
    print(f"   {len(skipped)} gages have a different AORC cell set than their existing {P['s03']} files "
          f"(re-delineated?), not touched: {skipped[:10]}")
