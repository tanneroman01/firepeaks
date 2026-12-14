""""""


import pandas as pd 
import geopandas as gpd 
from pathlib import Path
from firepeaks import sites as S 
import yaml


# paths and constants config
REPO = Path(__file__).resolve().parents[1]
cfg = yaml.safe_load((REPO / "config/default.yaml").read_text())
P = {k: (REPO / v).resolve() for k, v in cfg["paths"].items()}
P["s01"].mkdir(parents = True, exist_ok = True)

site_list = pd.read_csv(P["sites"], dtype={"gage_id": str, "site_id": str}) 
basins = S.load_basins(P["basins"], site_list, **cfg["sites"])

fires = S.fire_pairs(basins, P["mtbs"], wildfire_only= cfg["fires"]["wildfire_only"])
fires = S.search_periods(fires, cfg["fires"]["min_burned_pct"], cfg["fires"]["post_fire_yrs"])
fires = S.overlap_exclude(fires, cfg["fires"]["repeat_fire_yrs"], cfg["fires"]["mask_min_percent"])
fires["searched"] &= fires.excluded.eq("")      # repeat_fire rows stay in the file (masking), never searched
basins = basins[basins.gage_id.isin(fires[fires.searched].gage_id)]


basins.to_file(P["s01"] / "basins.gpkg", driver="GPKG")
basins.drop(columns="geometry").to_parquet(P["s01"] / "sites.parquet")
fires.to_parquet(P["s01"] / "fires.parquet")
print (f"{len(basins)} basinss ({basins.area_flag.sum()} area -flagged ), "
       f"{len(fires)} gage-fire pairs, {fires.searched.sum()} searched") 
