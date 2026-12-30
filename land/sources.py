"""The sources of the sharp Earth (tiles.py): NASA Blue Marble Next Generation, August 2004, 500 m, without shading (Reto Stöckli, NASA Earth Observatory), and NOAA ETOPO 2022, 15 seconds of arc, top of the ice. Both on the same grid: 240 dots a degree, 86,400 x 43,200. Public domain.
piece(lon, lat, w, h): colours (uint8) and metres (float32) of w x h dots, the corner at lon, lat (left, top); it may lie over the edge of the map in longitude"""
import os, subprocess, numpy as np
from PIL import Image
Image.MAX_IMAGE_PIXELS = None; D = os.environ.get("LAND_SRC", "src"); os.makedirs(D, exist_ok=True)
BM = "https://assets.science.nasa.gov/content/dam/science/esd/eo/images/bmng/bmng-base/august/world.200408.3x21600x21600.%s.jpg"; ET = "https://www.ngdc.noaa.gov/mgg/global/relief/ETOPO2022/data/15s/15s_surface_elev_gtif/ETOPO_2022_v1_15s_%s%02d%s%03d_surface.tif"; keep = {}
def get(u):
    f = f"{D}/{u.rsplit('/', 1)[1]}"
    if not os.path.exists(f): subprocess.run(["curl", "-sSf", "--retry", "5", "--retry-delay", "10", "-m", "1800", "-o", f + ".part", u], check=True); os.rename(f + ".part", f)
    return f
def photo(c, r):      # 90 x 90 degrees
    k = f"{'ABCD'[c]}{r + 1}"
    if k not in keep:
        for q in [q for q in keep if len(q) == 2]: del keep[q]
        keep[k] = np.asarray(Image.open(get(BM % k)).convert("RGB"))
    return keep[k]
def height(c, r):      # 15 x 15 degrees
    import rasterio
    lo, la = c * 15 - 180, 90 - r * 15; k = (c, r)
    if k not in keep:
        old = [q for q in keep if isinstance(q, tuple)]
        for q in old[:-30]: del keep[q]
        with rasterio.open(get(ET % ("N" if la >= 0 else "S", abs(la), "W" if lo < 0 else "E", abs(lo)))) as t: keep[k] = t.read(1).astype(np.float32)
        assert keep[k].shape == (3600, 3600), keep[k].shape
    return keep[k]
def cut(f, n, x0, y0, w, h, out):      # x0, y0: dots from -180, 90; n: dots of one file
    y0c, y1c = max(0, y0), min(43200, y0 + h)
    for r in range(y0c // n, (y1c - 1) // n + 1):
        for c in range(x0 // n, (x0 + w - 1) // n + 1):
            a, b = max(x0, c * n), min(x0 + w, (c + 1) * n); p, q = max(y0c, r * n), min(y1c, (r + 1) * n); out[p - y0:q - y0, a - x0:b - x0] = f(c % (86400 // n), r)[p - r * n:q - r * n, a - c * n:b - c * n]
    if y0 < 0: out[:-y0] = out[-y0]
    if y0 + h > 43200: out[43200 - y0:] = out[43200 - y0 - 1]
    return out
def piece(lon, lat, w, h):
    x0, y0 = round((lon + 180) * 240), round((90 - lat) * 240); return cut(photo, 21600, x0, y0, w, h, np.zeros((h, w, 3), np.uint8)), cut(height, 3600, x0, y0, w, h, np.zeros((h, w), np.float32))
