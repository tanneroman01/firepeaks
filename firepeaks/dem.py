"""Fetch a DEM from USGS 3DEP"""



def _fetch_tile(x0, y0, x1, y1, w, h, timeout):
    import time
    q = dict(bbox=f"{x0},{y0},{x1},{y1}", bboxSR=EQUAL_AREA, imageSR=EQUAL_AREA,
             size=f"{w},{h}", format="tiff", pixelType="F32",
             noDataInterpretation="esriNoDataMatchAny",
             interpolation="RSP_BilinearInterpolation", f="image")
    req = urllib.request.Request(SVC + "?" + urllib.parse.urlencode(q),
                                 headers={"User-Agent": "Mozilla/5.0"})
    last = None
    for k in range(4):                       # the ImageServer 504s intermittently under load
        try:
            data = urllib.request.urlopen(req, timeout=timeout).read()
            if data[:2] in (b"II", b"MM"):
                return data
            last = RuntimeError(f"3DEP returned non-TIFF: {data[:200]!r}")
        except Exception as e:
            last = e
        time.sleep(5 * (k + 1))
    raise last


def fetch_dem(x0, y0, x1, y1, res_m: float = RES_M, timeout: int = 180, tile_px: int = 800) -> Path:
    """3DEP elevation for an EPSG:5070 box, as a GeoTIFF on disk (cached by box).

    Requested in tiles of at most `tile_px` square and mosaicked: single large exportImage requests
    time out at the gateway (HTTP 504) well before the server's own size limit.
    """
    import io, rasterio
    from rasterio.merge import merge
    CACHE.mkdir(parents=True, exist_ok=True)
    box = f"{x0:.0f},{y0:.0f},{x1:.0f},{y1:.0f},{res_m:g}"
    path = CACHE / f"dem_{hashlib.sha1(box.encode()).hexdigest()[:12]}.tif"
    if path.exists() and path.stat().st_size > 1000:
        return path
    W = int(round((x1 - x0) / res_m)); H = int(round((y1 - y0) / res_m))
    if W * H > 16_000_000:
        raise ValueError(f"DEM window too large ({W}x{H})")
    srcs, mems = [], []      # keep the MemoryFiles referenced: if one is garbage-collected while its
                             # dataset is open, rasterio.merge reads freed memory and segfaults
    for j in range(0, H, tile_px):
        for i in range(0, W, tile_px):
            w = min(tile_px, W - i); h = min(tile_px, H - j)
            tx0 = x0 + i * res_m; tx1 = tx0 + w * res_m
            ty1 = y1 - j * res_m; ty0 = ty1 - h * res_m
            mf = rasterio.MemoryFile(_fetch_tile(tx0, ty0, tx1, ty1, w, h, timeout))
            mems.append(mf)
            srcs.append(mf.open())
    mosaic, tr = merge(srcs)
    prof = srcs[0].profile.copy()
    prof.update(height=mosaic.shape[1], width=mosaic.shape[2], transform=tr, driver="GTiff",
                count=1, compress="deflate")
    with rasterio.open(path, "w", **prof) as dst:
        dst.write(mosaic[0], 1)
    for s in srcs:
        s.close()
    for mf in mems:
        mf.close()
    return path