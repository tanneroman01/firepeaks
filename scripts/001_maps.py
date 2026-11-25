"""maps, physiography and screen figures for the basins the input steps pass (run after 001_build_inputs.py unaltered)

    basins_flow_pull.shp    basins with >= 1 pair passing every screen (the flow-pull set), one row per basin
    basins_screened.shp     every basin that reached the disturbance screen (usable 15-min flow), with fail_why
    trace_162.csv           where each of the 162 GAGES-II model gages leaves the screens, and why
    physiography.csv        flow-pull set + the 162 (GAGES-II polygons): terrain, climate, land cover, ecoregion
    figs/01..06_*.png       map, distributions, ecoregions, elevation vs precip, disturbance metrics vs thresholds

Physiography is Earth Engine (3DEP 10 m at 30 m, PRISM normals, Annual NLCD 2019, EPA L3 ecoregions at 250 m),
cached per polygon in {disturbance}/physiography_cache.csv, so a rerun only fetches new polygons.
-> outputs/maps/ (overwritten)
"""
from __future__ import annotations
import sys
from pathlib import Path
import geopandas as gpd
import matplotlib
import numpy as np
import pandas as pd
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import ks_2samp
from firepeaks.config import load
from firepeaks.sites import geom_hash

cfg, P = load(sys.argv[1] if len(sys.argv) > 1 else None)
FS, OUT = P["flow_screen"], P["s01"].parent / "maps"
FIGS = OUT / "figs"
FIGS.mkdir(parents=True, exist_ok=True)
FL = ["no_dams", "low_imperv", "low_dev", "few_canals"]
FLAG_TEXT = {"no_dams": "dam storage", "low_imperv": "impervious", "low_dev": "developed", "few_canals": "canals"}

u = pd.read_csv(FS / "pairs_unaltered.csv", dtype={"site_no": str, "fire_id": str})
u["fire_yr"] = pd.to_datetime(u.fire_date, format="mixed").dt.year
bc = gpd.read_file(FS / "basins_checked.gpkg")
cls = pd.read_csv(P["gagesii_dir"] / "conterm_bas_classif.txt", dtype=str, encoding="latin1").set_index("STAID")
info = pd.read_csv(FS / "nwis_site_info.csv", dtype={"site_no": str}).drop_duplicates("site_no").set_index("site_no")
s162 = sorted(set(pd.read_csv(P["sites"], dtype=str).gage_id.str.zfill(8)))


# ------------------------------------------------------------------ shapefiles

def per_basin(x: pd.DataFrame) -> pd.Series:
    ok = x[x.unaltered]
    return pd.Series(dict(
        station=info.station_nm.get(x.name, ""), gii_class=str(cls.CLASS.get(x.name, "")).strip(),
        area_km2=x.area_sqkm.iloc[0], n_pairs=len(x), n_pass=len(ok), n_fires=ok.fire_id.nunique(),
        max_burn=ok.pct_burned.max(), fire_yr0=ok.fire_yr.min(), fire_yr1=ok.fire_yr.max(),
        stor_mm=x.stor_mm.max(), imperv=x.imperv_pct.max(), dev_pct=x.dev_pct.max(), canal_pct=x.canal_pct.max(),
        n_dams=x.n_dams_all.max(), contains=";".join(sorted(set(";".join(x.contains.fillna("")).split(";")) - {""})),
        in_162=int(x.name in s162),
        fail_why="" if len(ok) else ";".join(sorted(set(";".join(x.reason.fillna("")).split(";")) - {""})),
        fires=";".join(sorted(set(ok.fire_name.astype(str))))[:254]))


scr = u.groupby("site_no").apply(per_basin, include_groups=False).reset_index()
scr = bc[["site_no", "polygon_src", "geometry"]].rename(columns={"polygon_src": "poly_src"}).merge(scr, on="site_no")
scr["passed"] = (scr.n_pass > 0).astype(int)
scr.to_file(OUT / "basins_screened.shp")
fp = scr[scr.passed == 1].drop(columns=["fail_why", "passed"])
fp.to_file(OUT / "basins_flow_pull.shp")
print(f"new set: {len(fp)} basins, {int(fp.n_pass.sum())} pairs, {u[u.unaltered].fire_id.nunique()} fires; "
      f"{len(scr)} screened basins")


# ------------------------------------------------------------------ the 162

PC = pd.read_csv(FS / "pairs_checked.csv", dtype={"site_no": str})
CAT = pd.read_csv(FS / "pairs_flow_catalog.csv", dtype={"site_no": str})


def trace(g: str) -> dict:
    """the first screen gage g fails, and the value that failed it"""
    pc, cat = PC, CAT
    p, c, x = pc[pc.site_no == g], cat[cat.site_no == g], u[u.site_no == g]
    if not len(p):
        has = (bc.site_no == g).any()
        return dict(stage="0 candidates", why="no wildfire burning >=5% of the polygon" if has else "no basin polygon")
    if not p.geom_ok.astype(bool).any():
        return dict(stage="1 geometry", why=p.geom_reason.iloc[0])
    if not len(c):
        return dict(stage="2 area", why=f"polygon {p.area_sqkm.iloc[0]:.0f} km2 > {cfg['inputs']['flow']['max_km2']}")
    if not c.usable_catalog.any():
        if not c.has_iv.any():
            return dict(stage="3 flow record", why="no 15-min record")
        if not c.pre_ok.any():
            return dict(stage="3 flow record", why=f"<{cfg['peaks']['min_years']} yr 15-min record before the fire "
                                                    f"(best {c.pre_years_cat.max():.1f} yr)")
        return dict(stage="3 flow record", why="15-min record too short after the fire")
    if not x.unaltered.any():
        r = x.loc[x[FL].sum(axis=1).idxmax()]                          # the pair closest to passing
        val = {"no_dams": f"{r.stor_mm:.0f} mm", "low_imperv": f"{r.imperv_pct:.1f}%", "low_dev": f"{r.dev_pct:.1f}%",
               "few_canals": f"{r.canal_pct:.1f}%"}
        return dict(stage="4 disturbance", why="; ".join(f"{FLAG_TEXT[f]} {val[f]}" for f in FL if not r[f]))
    return dict(stage="5 pass", why="")


t162 = pd.DataFrame([dict(site_no=g, station=info.station_nm.get(g, ""), gii_class=str(cls.CLASS.get(g, "")).strip(),
                          **trace(g), gii_remark=str(cls.WR_REPORT_REMARKS.get(g, "") or "")) for g in s162])
t162.to_csv(OUT / "trace_162.csv", index=False)
print("\nthe 162 GAGES-II model gages:\n" + t162.stage.value_counts().sort_index().to_string())


# ------------------------------------------------------------------ physiography (Earth Engine, cached per polygon)

def physiography(b: gpd.GeoDataFrame, cache: Path) -> pd.DataFrame:
    """one row per geom_hash; only polygons missing from the cache go to Earth Engine"""
    have = pd.read_csv(cache) if cache.exists() else pd.DataFrame(columns=["geom_hash"])
    todo = b[~b.geom_hash.isin(have.geom_hash)].drop_duplicates("geom_hash")
    if len(todo):
        import ee
        from shapely.geometry import mapping
        from firepeaks.config import ee_init
        from firepeaks.feature_builders import climate as CL
        ee_init()
        print(f"\nphysiography: {len(todo)} new polygons to Earth Engine", flush=True)
        dem = (ee.ImageCollection("USGS/3DEP/10m_collection").select("elevation").mosaic()
               .setDefaultProjection("EPSG:5070", None, 10))
        slope = ee.Terrain.slope(dem).multiply(np.pi / 180).tan().multiply(100)
        lc = (ee.ImageCollection("projects/sat-io/open-datasets/USGS/ANNUAL_NLCD/LANDCOVER")
              .filter(ee.Filter.stringContains("system:index", "2019")).first().select(0))
        lcb = [lc.gte(41).And(lc.lte(43)).rename("forest"), lc.eq(52).rename("shrub"), lc.eq(71).rename("grass"),
               lc.gte(21).And(lc.lte(24)).rename("developed"), lc.eq(31).rename("barren"),
               lc.gte(81).And(lc.lte(82)).rename("ag")]
        terr = ee.Image.cat([dem.rename("elev"), slope.rename("slope")] + lcb)
        eco = ee.FeatureCollection("EPA/Ecoregions/2013/L3").map(lambda f: f.set("code", ee.Number.parse(f.get("us_l3code"))))
        ecoimg = eco.reduceToImage(["code"], ee.Reducer.first()).rename("l3")
        red = ee.Reducer.mean().combine(ee.Reducer.min(), sharedInputs=True).combine(ee.Reducer.max(), sharedInputs=True)
        simp = todo.to_crs(5070).geometry.simplify(30).to_crs(4326)
        feats = [ee.Feature(ee.Geometry(mapping(g)), {"key": h}) for g, h in zip(simp, todo.geom_hash)]
        rows: dict[str, dict] = {}
        for i in range(0, len(feats), 20):
            fc = ee.FeatureCollection(feats[i:i + 20])
            for img, r, sc in [(terr, red, 30), (ecoimg, ee.Reducer.mode(), 250)]:
                for f in img.reduceRegions(fc, r, scale=sc, crs="EPSG:5070", tileScale=8).getInfo()["features"]:
                    rows.setdefault(f["properties"]["key"], {}).update(f["properties"])
            for p in CL.basin_normals(fc, id="key"):
                rows[p["key"]].update(p)
            print(f"   {min(i + 20, len(feats))}/{len(feats)}", flush=True)
        r = pd.DataFrame(rows.values()).rename(columns={"key": "geom_hash"})
        mo = [f"{k:02d}" for k in range(1, 13)]
        r["ppt_mm"] = r[[f"ppt_{k}" for k in mo]].sum(axis=1)
        r["tmean_c"] = r[[f"tmean_{k}" for k in mo]].mean(axis=1)
        r["snow_pct"] = 100 * sum(r[f"ppt_{k}"] * r[f"tmean_{k}"].map(CL.snow_fraction) for k in mo) / r.ppt_mm
        lcn = ["forest", "shrub", "grass", "developed", "barren", "ag"]
        r = r.rename(columns={"elev_mean": "elev_mean_m", "elev_min": "elev_min_m", "elev_max": "elev_max_m",
                              "slope_mean": "slope_pct", "mode": "l3", **{f"{c}_mean": f"{c}_pct" for c in lcn}})
        for c in lcn:
            r[f"{c}_pct"] *= 100
        r["relief_m"] = r.elev_max_m - r.elev_min_m
        r["l3"] = r.l3.round().astype("Int64")                  # the mode reducer returns e.g. 5.999999
        names = eco.distinct("us_l3code").select(["us_l3code", "us_l3name", "na_l2name", "na_l1name"]).getInfo()
        names = pd.DataFrame([f["properties"] for f in names["features"]])
        names["l3"] = names.us_l3code.astype(int).astype("Int64")
        r = r.merge(names[["l3", "us_l3name", "na_l2name", "na_l1name"]], on="l3", how="left")
        keep = ["geom_hash", "elev_mean_m", "elev_min_m", "elev_max_m", "relief_m", "slope_pct", "ppt_mm", "tmean_c",
                "snow_pct", *[f"{c}_pct" for c in lcn], "l3", "us_l3name", "na_l2name", "na_l1name"]
        have = pd.concat([have, r[keep]], ignore_index=True)
        have.to_csv(cache, index=False)
    return have


old = gpd.read_file(P["basins"]).to_crs(4326)
old["site_no"] = old.GAGE_ID.astype(str).str.zfill(8)
sets = pd.concat([fp[["site_no", "geometry"]].assign(set="flow_pull"),
                  old[old.site_no.isin(s162)][["site_no", "geometry"]].assign(set="gagesii_162")], ignore_index=True)
sets = gpd.GeoDataFrame(sets, crs=4326)
sets["geom_hash"] = sets.geometry.map(geom_hash)
sets["area_km2"] = sets.to_crs(5070).area / 1e6
ph = physiography(sets, P["disturbance"] / "physiography_cache.csv")
p = sets.drop(columns="geometry").merge(ph, on="geom_hash", how="left")
p.drop(columns="geom_hash").to_csv(OUT / "physiography.csv", index=False)


# ------------------------------------------------------------------ figures

BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK2, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "figure.facecolor": SURF, "axes.facecolor": SURF, "axes.titlesize": 9.5,
                     "axes.titleweight": "bold", "axes.titlecolor": INK})
new, ref = p[p.set == "flow_pull"], p[p.set == "gagesii_162"]
both = set(new.site_no) & set(ref.site_no)
L = {"flow_pull": f"New set (n={len(new)})", "gagesii_162": f"GAGES-II model set (n={len(ref)})"}
PAIR = [(new, BLUE, "flow_pull"), (ref, ORANGE, "gagesii_162")]

# 01 map
st = gpd.read_file(P["states"]).to_crs(5070)
nb, ob = fp.to_crs(5070), old[old.site_no.isin(s162)].to_crs(5070)
fig, ax = plt.subplots(figsize=(7.5, 7.5))
st.plot(ax=ax, color="#f0efec", edgecolor="#b8b7b0", lw=0.6)
for g, c, lab in [(ob[~ob.site_no.isin(both)], ORANGE, f"GAGES-II model set only ({len(ref) - len(both)})"),
                  (nb[~nb.site_no.isin(both)], BLUE, f"New set only ({len(new) - len(both)})"),
                  (nb[nb.site_no.isin(both)], AQUA, f"In both ({len(both)})")]:
    g.plot(ax=ax, color=c, edgecolor=SURF, lw=0.3)
    g.geometry.centroid.plot(ax=ax, color=c, markersize=9, edgecolor=SURF, lw=0.5, label=lab)
xb = np.r_[nb.total_bounds[[0, 2]], ob.total_bounds[[0, 2]]]
yb = np.r_[nb.total_bounds[[1, 3]], ob.total_bounds[[1, 3]]]
ax.set_xlim(xb.min() - 1e5, xb.max() + 1e5); ax.set_ylim(yb.min() - 1e5, yb.max() + 1e5); ax.set_axis_off()
ax.legend(loc="lower left", frameon=False, fontsize=8.5, markerscale=1.6)
ax.set_title("Study basins: new set vs. the 162 GAGES-II model basins", loc="left")
fig.savefig(FIGS / "01_map.png", dpi=200, bbox_inches="tight"); plt.close(fig)

# 02 distributions
V = [("area_km2", "Drainage area (km²)", True), ("elev_mean_m", "Mean elevation (m)", False),
     ("relief_m", "Relief, max − min (m)", False), ("slope_pct", "Mean slope (%)", False),
     ("ppt_mm", "Mean annual precip (mm)", False), ("tmean_c", "Mean annual temp (°C)", False),
     ("snow_pct", "Snow share of precip (%)", False), ("forest_pct", "Forest cover, 2019 (%)", False),
     ("shrub_pct", "Shrub cover, 2019 (%)", False)]
fig, axs = plt.subplots(3, 3, figsize=(10, 8.4))
stats = []
for ax, (c, lab, logx) in zip(axs.flat, V):
    for d, col, s in PAIR:
        x = np.sort(d[c].dropna())
        ax.step(x, np.arange(1, len(x) + 1) / len(x), where="post", color=col, lw=2, label=L[s])
        ax.axvline(np.median(x), color=col, lw=1, ls=(0, (2, 2)))
    ks = ks_2samp(new[c].dropna(), ref[c].dropna())
    stats.append(dict(var=lab, med_flow_pull=new[c].median(), med_162=ref[c].median(),
                      q25_flow_pull=new[c].quantile(.25), q75_flow_pull=new[c].quantile(.75),
                      q25_162=ref[c].quantile(.25), q75_162=ref[c].quantile(.75), ks_D=ks.statistic, ks_p=ks.pvalue))
    ax.set_title(lab, loc="left"); ax.grid(color=GRID, lw=0.6); ax.set_axisbelow(True)
    ax.set_ylim(0, 1.02); ax.set_yticks([0, .5, 1]); ax.set_yticklabels(["0", "50%", "100%"])
    if logx:
        ax.set_xscale("log")
    ax.text(0.98, 0.04, f"KS D={ks.statistic:.2f}", transform=ax.transAxes, ha="right", color=INK2, fontsize=8)
axs.flat[0].legend(frameon=False, loc="upper left", fontsize=8)
fig.suptitle("Cumulative distributions by basin (dashed = median). Same Earth Engine method for both sets.",
             x=0.01, ha="left", color=INK2, fontsize=9)
fig.tight_layout(); fig.savefig(FIGS / "02_distributions.png", dpi=200); plt.close(fig)
pd.DataFrame(stats).to_csv(FIGS / "compare_stats.csv", index=False)


# 03, 04 ecoregions
def share_plot(col: str, fname: str, title: str, h: float) -> None:
    t = pd.crosstab(p[col].str.title(), p.set, normalize="columns") * 100
    n = pd.crosstab(p[col].str.title(), p.set)
    t = t.loc[t.max(axis=1).sort_values().index]
    fig, ax = plt.subplots(figsize=(8, h))
    y, hgt = np.arange(len(t)), 0.38
    for k, (s, c) in enumerate([("gagesii_162", ORANGE), ("flow_pull", BLUE)]):
        ax.barh(y + (k - 0.5) * (hgt + 0.03), t[s], height=hgt, color=c, label=L[s])
        for yi, v, nn in zip(y, t[s], n.loc[t.index, s]):
            if nn:
                ax.text(v + 0.5, yi + (k - 0.5) * (hgt + 0.03), str(nn), va="center", fontsize=7, color=INK2)
    ax.set_yticks(y); ax.set_yticklabels(t.index)
    ax.set_xlabel("Share of basins in set (%)  ·  labels = basin count")
    ax.grid(axis="x", color=GRID, lw=0.6); ax.set_axisbelow(True)
    hh, ll = ax.get_legend_handles_labels(); ax.legend(hh[::-1], ll[::-1], frameon=False, loc="lower right", fontsize=8)
    ax.set_title(title, loc="left"); fig.tight_layout(); fig.savefig(FIGS / fname, dpi=200); plt.close(fig)


share_plot("na_l1name", "03_ecoregion_L1.png", "EPA Level I ecoregion (area-majority)", 3.4)
share_plot("us_l3name", "04_ecoregion_L3.png", "EPA Level III ecoregion (area-majority), all present", 8)

# 05 elevation vs precip
fig, ax = plt.subplots(figsize=(6.5, 5))
for d, col, s in PAIR[::-1]:
    ax.scatter(d.elev_mean_m, d.ppt_mm, s=22, color=col, edgecolor=SURF, lw=0.8, alpha=0.9, label=L[s])
ax.set_yscale("log"); ax.set_xlabel("Mean basin elevation (m)"); ax.set_ylabel("Mean annual precip (mm, log)")
ax.grid(color=GRID, lw=0.6); ax.set_axisbelow(True); ax.legend(frameon=False, fontsize=8)
ax.set_title("Climate–elevation space covered by each set", loc="left")
fig.tight_layout(); fig.savefig(FIGS / "05_elev_vs_precip.png", dpi=200); plt.close(fig)

# 06 disturbance metrics vs thresholds, basins with usable 15-min flow, by GAGES-II class
c = cfg["inputs"]["unaltered"]
b = scr.assign(cls=scr.site_no.map(cls.CLASS.str.strip()).fillna("not in GAGES-II"))
G = [("Ref", BLUE), ("Non-ref", ORANGE), ("not in GAGES-II", AQUA)]
D = [("stor_mm", "Dam storage, mm over basin (log; 0 plotted at 0.01)", c["dam_max_stor_mm"], True),
     ("imperv", "Impervious, fire year (%)", c["imperv_max_pct"], False),
     ("dev_pct", "Developed NLCD 22–24, fire year (%)", c["dev_max_pct"], False),
     ("canal_pct", "Canal / ditch / pipeline, % of flowline length", c["canal_max_pct"], False)]
fig, axs = plt.subplots(2, 2, figsize=(10, 7))
for ax, (col, lab, thr, logx) in zip(axs.flat, D):
    for k, color in G:
        x = np.sort(b.loc[b.cls == k, col].fillna(0).values)
        x = np.clip(x, 0.01, None) if logx else x
        ax.step(x, np.arange(1, len(x) + 1) / len(x), where="post", color=color, lw=2, label=f"{k} (n={len(x)})")
    ax.axvline(thr, color=INK, lw=1.2, ls=(0, (3, 2)))
    r = b.loc[b.cls == "Ref", col].fillna(0)
    ax.text(thr, 0.06, f"  cap {thr:g}: {int((r <= thr).sum())}/{len(r)} Ref pass", color=INK, fontsize=8)
    if logx:
        ax.set_xscale("log")
    else:
        ax.set_xlim(0, max(4 * thr, b[col].quantile(0.9)))
    ax.set_ylim(0, 1.02); ax.set_yticks([0, .5, 1]); ax.set_yticklabels(["0", "50%", "100%"])
    ax.grid(color=GRID, lw=0.6); ax.set_axisbelow(True); ax.set_title(lab, loc="left")
axs.flat[0].legend(frameon=False, loc="upper left", fontsize=8)
fig.suptitle(f"Disturbance screens on the {len(b)} basins with usable 15-min flow. Share of basins at or below x; "
             "dashed = cap.", x=0.01, ha="left", color=INK2, fontsize=9)
fig.tight_layout(); fig.savefig(FIGS / "06_disturbance_thresholds.png", dpi=200); plt.close(fig)

print("\n" + pd.DataFrame(stats).round(3).to_string(index=False))
print(f"\nwrote {OUT}")
