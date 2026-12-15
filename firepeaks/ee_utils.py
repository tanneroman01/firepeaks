from __future__ import annotations
import time

# Landsat Collection 2 Level 2 surface reflectance, bands per index: collection -> (band a, band b), index = (a - b) / (a + b)
LANDSAT_NBR = {"LANDSAT/LT05/C02/T1_L2": ("SR_B4", "SR_B7"), "LANDSAT/LE07/C02/T1_L2": ("SR_B4", "SR_B7"),
               "LANDSAT/LC08/C02/T1_L2": ("SR_B5", "SR_B7"), "LANDSAT/LC09/C02/T1_L2": ("SR_B5", "SR_B7")}
LANDSAT_NDVI = {"LANDSAT/LT05/C02/T1_L2": ("SR_B4", "SR_B3"), "LANDSAT/LE07/C02/T1_L2": ("SR_B4", "SR_B3"),
                "LANDSAT/LC08/C02/T1_L2": ("SR_B5", "SR_B4"), "LANDSAT/LC09/C02/T1_L2": ("SR_B5", "SR_B4")}
SR_SCALE, SR_OFFSET = 0.0000275, -0.2
QA_BAD = 0b10111111    # QA_PIXEL bits 0-5 and 7: fill, dilated cloud, cirrus, cloud, shadow, snow, water
RATE_LIMIT_MSGS = ("concurrent", "Too many", "rate", "timed out")


def ee_init(project: str | None = None) -> None:
    """ee.Initialize with the given project, else EE_PROJECT from .env"""
    import ee
    from firepeaks.config import env
    ee.Initialize(project=project or env("EE_PROJECT"))


def get(obj, tries: int = 6):
    """getInfo with backoff for GEE"""
    for k in range(tries):
        try:
            return obj.getInfo()
        except Exception as e:
            if k == tries - 1 or not any(t in str(e) for t in RATE_LIMIT_MSGS):
                raise
            time.sleep(5 * 2 ** k)


def landsat_index(geom, start: str, end: str, bands: dict, qa_bad: int, name: str):
    import ee

    def prep(a, b):
        def f(img):
            sr = img.select([a, b], ["a", "b"]).multiply(SR_SCALE).add(SR_OFFSET)
            ok = img.select("QA_PIXEL").bitwiseAnd(qa_bad).eq(0)
            return sr.normalizedDifference(["a", "b"]).rename(name).toFloat().updateMask(ok)
        return f

    out = None
    for c, ab in bands.items():
        col = ee.ImageCollection(c).filterBounds(geom).filterDate(start, end).map(prep(*ab))
        out = col if out is None else out.merge(col)
    return out


def median_or_empty(col, band: str):
    import ee
    empty = ee.Image.constant(0).toFloat().rename(band).updateMask(0)
    return col.merge(ee.ImageCollection([empty])).median()
