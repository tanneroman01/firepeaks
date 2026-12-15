"""Surface soils from POLARIS (Chaney et al. 2019, 30 m probabilistic remapping of SSURGO). Definitions and reasons:
lab/experiments/feature-redefinitions/README.md (replaces the GAGES-II STATSGO averages PERMAVE, SANDAVE, SILTAVE,
CLAYAVE).

    SAND_PCT_0_30, SILT_PCT_0_30, CLAY_PCT_0_30
        basin mean of each pixel's depth-weighted 0-30 cm texture (layers 0-5, 5-15, 15-30 cm weighted 5 / 10 / 15)
    KSAT_MMH_0_30
        effective VERTICAL saturated hydraulic conductivity of the top 30 cm per pixel (layers in series: harmonic mean,
        30 / sum(d_i / K_i)), aggregated over the basin as a GEOMETRIC mean (mean of log10 K: Ksat is log-normal and
        spans orders of magnitude), mm/h
    soil_cover   share of the basin with POLARIS data (QC)

The surface layer is chosen because post-fire runoff is generated at the surface (infiltration-excess); STATSGO's
PERMAVE averaged permeability over the whole profile. POLARIS layers are `mean` statistics; ksat is log10(cm/h).
"""
from __future__ import annotations

ASSET = "projects/sat-io/open-datasets/polaris/{v}_mean"
LAYERS = (("0_5", 5.0), ("5_15", 10.0), ("15_30", 15.0))
DEPTH_CM = sum(t for _, t in LAYERS)
COLS = ["SAND_PCT_0_30", "SILT_PCT_0_30", "CLAY_PCT_0_30", "KSAT_MMH_0_30", "soil_cover"]


def _layer(v: str, d: str):
    import ee
    return ee.Image(ee.ImageCollection(ASSET.format(v=v)).filter(ee.Filter.eq("system:index", f"{v}_{d}")).first())


def image():
    """per-pixel sand, silt, clay (%, 0-30 cm depth-weighted), log10 K_eff (mm/h, 0-30 cm harmonic), valid (0/1)"""
    import ee
    bands = []
    for v in ("sand", "silt", "clay"):
        acc = None
        for d, t in LAYERS:
            x = _layer(v, d).multiply(t)
            acc = x if acc is None else acc.add(x)
        bands.append(acc.divide(DEPTH_CM).rename(v))
    resist = None                                            # sum of d_i / K_i, K in cm/h
    for d, t in LAYERS:
        x = ee.Image.constant(t).divide(ee.Image.constant(10).pow(_layer("ksat", d)))
        resist = x if resist is None else resist.add(x)
    keff_mmh = ee.Image.constant(DEPTH_CM).divide(resist).multiply(10)
    bands.append(keff_mmh.log10().rename("log10k"))
    img = ee.Image.cat(bands).toFloat()
    valid = img.select("log10k").mask().unmask(0).rename("valid")
    return img.addBands(valid.toFloat()), _layer("sand", "0_5").projection()


def soil_stats(basin_4326_geojson: dict) -> dict:
    """one basin (GeoJSON geometry in EPSG:4326); needs ee.Initialize()"""
    import ee
    from firepeaks.ee_utils import get
    img, proj = image()
    geom = ee.Geometry(basin_4326_geojson)
    r = get(img.reduceRegion(ee.Reducer.mean(), geom, crs=proj, maxPixels=1e10, tileScale=4))
    lk = r.get("log10k")
    return dict(SAND_PCT_0_30=r.get("sand"), SILT_PCT_0_30=r.get("silt"), CLAY_PCT_0_30=r.get("clay"),
                KSAT_MMH_0_30=10 ** lk if lk is not None else float("nan"), soil_cover=r.get("valid"))
