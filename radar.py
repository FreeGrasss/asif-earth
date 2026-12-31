"""Radar pictures of a few fixed places, for the page "Radar close-up" of ASIF Charts (Danny, 27 December 2026: "Why don't we have them?", "build it").
Sentinel-1 of the European Copernicus programme: radar, so clouds and the polar night don't matter. Free and open, the source must be named:
"Contains modified Copernicus Sentinel data <year>". Read through Microsoft's Planetary Computer, which keeps a copy and needs no login.
Runs inside site/, writes radar/<place>/<date and time>.webp (100 m a pixel or so), the small one in radar/<place>/s/ and radar/radar.json.
Kept: every good pass of the last DAYS days (one a day), and about one a week for the year before. A picture is made once; the rest comes from the cache.
Our own work on the numbers: made comparable between satellites with the calibration in the file, and the side of the strip that lies far from the
satellite, which is always darker, made brighter by SLOPE dB for every degree. Then always the same grey scale, so two dates can be laid side by side."""
import json, os, re, sys, time, math, collections, datetime as dt, urllib.request as U
from pathlib import Path
import numpy as np, cv2, rasterio
from PIL import Image
from pyproj import Transformer
from scipy.interpolate import griddata
from scipy import ndimage

STAC = "https://planetarycomputer.microsoft.com/api/"; OUT = Path("radar"); N, SMALL = 2400, 1000; DAYS, WEEKS, GOOD = 21, 53, .85; SLOPE = .2; TONE = ([-27, -20, -9, 0, 6], [0, .2, .76, .95, 1])      # dB to grey: most of the greys go to the sea ice, the land ice stays just below white
BUDGET = float(os.environ.get("RADAR", "14")) * 60; START = time.time()
#        key: name, longitude, latitude of the middle, projection, km across. In the Arctic Greenland is at the bottom of the map, as everywhere on the site
PLACES = {"thwaites": ("Thwaites and Pine Island", -104.5, -74.75, 3031, 240), "fram": ("Fram Strait", -5, 79.3, 3413, 320), "nares": ("Nares Strait", -67, 80.3, 3413, 260),
          "petermann": ("Petermann Glacier", -61, 80.9, 3413, 180), "north": ("North of Greenland", -35, 84, 3413, 320),
          "shackleton": ("Shackleton Ice Shelf", 99.7, -65.75, 3031, 200)}      # since 31 December 2026, when iceberg C-41 broke off the tongue of Scott Glacier: north is to the right here
ONLY = [a for a in sys.argv[1:] if a in PLACES] or list(PLACES)

def ask(url, data=None, raw=False):
    for t in range(4):
        try:
            b = U.urlopen(U.Request(url, data=json.dumps(data).encode() if data else None, headers={"User-Agent": "ASIF-Charts/1.0 (https://asif-charts.github.io/)", "Content-Type": "application/json"}), timeout=90).read(); return b if raw else json.loads(b)
        except Exception as e: err = e; time.sleep(4 * (t + 1))
    raise err
TOKEN = [0, ""]
def key():                                                              # an open key that works for about an hour
    if time.time() - TOKEN[0] > 1500: TOKEN[:] = [time.time(), ask(STAC + "sas/v1/token/sentinel1euwest/s1-grd")["token"]]
    return TOKEN[1]

def passes(place, a, b):
    """Every pass over the place between two days: {(satellite, take): [the pieces of the strip]}, newest first."""
    _, lon, lat, epsg, km = PLACES[place]; T = Transformer.from_crs(epsg, 4326, always_xy=True); x, y = Transformer.from_crs(4326, epsg, always_xy=True).transform(lon, lat); h = km * 500
    ring = [T.transform(x + h * u, y + h * v) for u, v in ((-1, -1), (0, -1), (1, -1), (1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0))]; ring += ring[:1]
    q = {"collections": ["sentinel-1-grd"], "intersects": {"type": "Polygon", "coordinates": [ring]}, "datetime": f"{a}T00:00:00Z/{b}T23:59:59Z", "limit": 250}; F = []; url = STAC + "stac/v1/search"
    while True:
        r = ask(url, q); F += r["features"]; more = [l for l in r.get("links", []) if l["rel"] == "next"]
        if not more or len(F) > 1500: break
        q = {**q, **more[0].get("body", {})}
    P = collections.defaultdict(dict)
    for f in F:
        n = f["id"].split("_")
        if n[1] in ("IW", "EW") and "hh" in f["assets"]: P[(n[0], n[7])][f["properties"]["datetime"][:19]] = f
    return sorted(([p[k] for k in sorted(p)] for p in P.values()), key=lambda L: L[0]["properties"]["datetime"], reverse=True)

def cover(place, L):
    """Roughly how much of the picture a pass fills, from the outlines alone, so nothing is downloaded for nothing."""
    _, lon, lat, epsg, km = PLACES[place]; T = Transformer.from_crs(4326, epsg, always_xy=True); x, y = T.transform(lon, lat); m = np.zeros((100, 100), np.uint8)
    for f in L:
        g = f["geometry"]; R = [g["coordinates"][0]] if g["type"] == "Polygon" else [p[0] for p in g["coordinates"]]
        for r in R:
            r = np.array(r); r = np.concatenate([np.linspace(p, q, 12, endpoint=False) for p, q in zip(r, r[1:]) if abs(p[0] - q[0]) < 90] or [r]); X, Y = T.transform(r[:, 0], r[:, 1]); c = np.stack([(np.array(X) - x) / (km * 10) + 50, 50 - (np.array(Y) - y) / (km * 10)], 1)
            cv2.fillPoly(m, [np.round(c).astype(np.int32)], 1)
    return float(m.mean())

def piece(f, place):
    """One piece of the strip on our own map, in dB."""
    _, lon, lat, epsg, km = PLACES[place]; T = Transformer.from_crs(4326, epsg, always_xy=True); x0, y0 = T.transform(lon, lat); P = km * 1000 / N; ew = "_EW_" in f["id"]
    with rasterio.open(f["assets"]["hh"]["href"] + "?" + key()) as s:
        d = max(1, round(P * .9 / (40 if ew else 10))); z = s.read(1, out_shape=(s.height // d, s.width // d)).astype(np.float32); G = s.gcps[0]; H, W = s.height, s.width
    cal = next((a["href"] for k, a in f["assets"].items() if "calibration" in k and k.endswith("hh")), None); A = 480.
    if cal: A = float(re.search(r"<sigmaNought[^>]*>\s*([\d.eE+]+)", ask(cal + "?" + key(), raw=True).decode())[1])
    ok = z > 0; look = np.linspace(0, 1, z.shape[1], dtype=np.float32) * (28 if ew else 17); db = 20 * np.log10(np.maximum(z, 1)) - 20 * math.log10(A) + SLOPE * (look - look.mean())
    X, Y = T.transform([g.x for g in G], [g.y for g in G]); X, Y = (np.array(X) - x0) / P + N / 2, N / 2 - (np.array(Y) - y0) / P; r, c = np.array([g.row for g in G]) / d, np.array([g.col for g in G]) / d
    u = np.linspace(0, N, 121); U_, V_ = np.meshgrid(u, u); B = lambda x, y: np.stack([(x / N - .5) ** i * (y / N - .5) ** j for i in range(4) for j in range(4 - i)], -1); grid = []      # where every point of our map lies in the strip, from the file's own points: a smooth curve through all of them, and what is left over on top
    for q in (c, r):
        k = np.linalg.lstsq(B(X, Y), q, rcond=None)[0]; rest = griddata((X, Y), q - B(X, Y) @ k, (U_, V_), method="cubic"); near = ndimage.distance_transform_edt(~np.isfinite(rest), return_distances=False, return_indices=True); grid.append(B(U_, V_) @ k + rest[tuple(near)])
    up = lambda a: cv2.warpAffine(a.astype(np.float32), np.float32([[120 / N, 0, 60 / N], [0, 120 / N, 60 / N]]), (N, N), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)
    mx, my = map(up, grid); inside = (mx > -1) & (my > -1) & (mx < z.shape[1]) & (my < z.shape[0])
    out = cv2.remap(db, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE); has = cv2.remap(ok.astype(np.uint8) * 255, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE) > 250; out[~(has & inside)] = -99; return out

def make(place, L, name):
    best = np.full((N, N), -99, np.float32)
    for f in L: best = np.maximum(best, piece(f, place))
    ok = best > -90; thin = cv2.morphologyEx(ok.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((13, 13), np.uint8)).astype(bool) & ~ok      # the thin seam between two pieces: filled from beside it
    if thin.any(): i = ndimage.distance_transform_edt(~ok, return_distances=False, return_indices=True); best[thin] = best[tuple(q[thin] for q in i)]; ok |= thin
    im = (np.interp(best, *TONE) * 254 + 1); im[~ok] = 0; im = Image.fromarray(im.astype(np.uint8)); d = OUT / place; (d / "s").mkdir(parents=True, exist_ok=True)
    im.convert("RGB").resize((SMALL, SMALL), Image.LANCZOS).save(d / "s" / f"{name}.webp", quality=62, method=5); im.convert("RGB").save(d / f"{name}.webp", quality=68, method=5); return float(ok.mean())

def main():
    OUT.mkdir(exist_ok=True); J = OUT / "radar.json"; book = json.loads(J.read_text()) if J.exists() else {}; have = {p: {q[0]: q for q in book.get("places", {}).get(p, {}).get("list", [])} for p in PLACES}; bad = set(book.get("bad", []))
    today = dt.date.today(); todo = []; keep = {p: set() for p in PLACES}
    for p in ONLY:
        try: new = passes(p, today - dt.timedelta(days=DAYS), today)
        except Exception as e: print("no list", p, repr(e)[:160], flush=True); keep[p] = set(have[p]); continue
        name = lambda L: re.sub(r"\D", "", L[0]["properties"]["datetime"])[:12]; days = {}
        for L in new:
            c = cover(p, L); d = name(L)[:8]
            if c >= GOOD and name(L) + p not in bad and (d not in days or c > days[d][0] + .04): days[d] = c, L
        for k, (d, (c, L)) in enumerate(sorted(days.items(), reverse=True)): keep[p].add(name(L)); todo.append((k * .3 if k else -9, p, name(L), L))
        for w in range(DAYS // 7, WEEKS):                                 # one a week for the year before; a week that was made stays
            mid = today - dt.timedelta(days=today.weekday() + 7 * w); old = [n for n in have[p] if abs((dt.datetime.strptime(n[:8], "%Y%m%d").date() - mid).days) <= 3]
            if old: keep[p].add(min(old, key=lambda n: abs((dt.datetime.strptime(n[:8], "%Y%m%d").date() - mid).days))); continue
            todo.append(((-5 if w == 52 else 2 + w * .5), p, mid, None))
    made = 0
    for _, p, n, L in sorted(todo, key=lambda q: (q[0], ONLY.index(q[1]))):
        if time.time() - START > BUDGET: print("time is up,", "the rest follows in the next run", flush=True); break
        try:
            if L is None:
                c = [(cover(p, l), l) for l in passes(p, n - dt.timedelta(days=3), n + dt.timedelta(days=3))]; c = [q for q in c if q[0] >= GOOD and re.sub(r"\D", "", q[1][0]["properties"]["datetime"])[:12] + p not in bad]
                if not c: print("nothing", p, n); continue
                L = max(c, key=lambda q: round(q[0], 1) - .01 * abs((dt.date.fromisoformat(q[1][0]["properties"]["datetime"][:10]) - n).days))[1]; n = re.sub(r"\D", "", L[0]["properties"]["datetime"])[:12]; keep[p].add(n)
            if n in have[p] and (OUT / p / f"{n}.webp").exists(): continue
            t = time.time(); c = make(p, L, n)
            if c < .7: bad.add(n + p); print("too little", p, n, round(c, 2)); continue
            have[p][n] = [n, L[0]["id"][:3], "IW" if "_IW_" in L[0]["id"] else "EW"]; made += 1; print(p, n, have[p][n][1:], len(L), "pieces", round(c, 2), round((OUT / p / f"{n}.webp").stat().st_size / 1e6, 2), "MB", round(time.time() - t), "s", flush=True)
        except Exception as e: print("left out", p, n, repr(e)[:200], flush=True)
    for p in ONLY:
        for f in list((OUT / p).glob("*.webp")) + list((OUT / p / "s").glob("*.webp")):
            if f.stem not in keep[p] and f.stem in have[p] and (dt.date.today() - dt.datetime.strptime(f.stem[:8], "%Y%m%d").date()).days > DAYS: f.unlink(); 
        have[p] = {n: q for n, q in have[p].items() if (OUT / p / f"{n}.webp").exists()}
    J.write_text(json.dumps({"made": f"{dt.datetime.now(dt.timezone.utc):%Y-%m-%dT%H:%MZ}", "size": N, "small": SMALL, "bad": sorted(bad)[-300:], "places": {p: {"name": PLACES[p][0], "lon": PLACES[p][1], "lat": PLACES[p][2], "epsg": PLACES[p][3], "km": PLACES[p][4], "list": [have[p][n] for n in sorted(have[p])]} for p in PLACES}}, separators=(",", ":")))
    print("made", made, {p: len(have[p]) for p in PLACES}, flush=True)
if __name__ == "__main__": main()
