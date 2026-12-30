"""The sharp Earth for the globe (Freegrass, 30 December 2026: "How good can we let people study the globe? Only the best we can find will do. Just as long as it doesn't slow down the globe"): the whole Earth in squares of 540 x 540 dots, in three steps: 1 (one minute of arc, 1.9 km), 2 (930 m) and 3 (460 m, only where there is land, as step 2). The globe loads only the squares that you look at (test/globe.js in asif-globe, fine()).
Every square has 2 dots more on every side, so that no line shows between two of them. The fourth number of a dot says how much land there is: 128 is sea, 255 is land. Towards the poles a square is wider (WIDE), because the degrees lie closer together there.
python land/tiles.py <0-7> <out>: one eighth of the Earth; python land/tiles.py join <out>: fine.json, the list of what there is. Workflow "The sharp Earth (by hand)": it stands in the release "land", and earth.yml puts it on the website"""
import sys, os, json, time, numpy as np
from pathlib import Path
from PIL import Image
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import look, sources
N, G = 540, 2; WIDE = lambda r: {0: 8, 1: 4, 2: 2}.get(min(r, 19 - r), 1)      # r: one of the 20 rows of 9 degrees
def block(r, lo, out):
    k = WIDE(r); top = 90 - 9 * r; w, h = 2160 * k, 2160; cos = max(.08, min(np.cos(np.radians(top)), np.cos(np.radians(top - 9)))); my, mx = 120, int(np.ceil(100 / cos / k) * k); c, z = sources.piece(lo - mx / 240, top + my / 240, w + 2 * mx, h + 2 * my); lat = np.clip(top + my / 240 - (np.arange(h + 2 * my) + .5) / 240, -89.999, 89.999)
    E, s = look.render(c, z, lat); A = np.dstack([E, s]).astype(np.float32); n = 0
    for step, f in ((3, 1), (2, 2), (1, 4)):
        fx = f * k; g = G; B = A[my - g * f:my + h + g * f, mx - g * fx:mx + w + g * fx]; B = B.reshape(B.shape[0] // f, f, B.shape[1] // fx, fx, 4).mean((1, 3)); m = 4 // f
        for j in range(m):
            for i in range(m):
                t = B[j * N:j * N + N + 2 * g, i * N:i * N + N + 2 * g]
                if step > 1 and (t[..., 3] > .5).mean() < .0004: continue
                t = t.copy(); t[..., 3] = .5 + .5 * t[..., 3]; d = out / str(step); d.mkdir(parents=True, exist_ok=True); col = round((lo + 180) / (9 * k)) * m + i; Image.fromarray(np.round(t * 255).astype(np.uint8), "RGBA").save(d / f"{r * m + j}_{col}.webp", quality=80, alpha_quality=70, method=6); n += 1
    return n
if __name__ == "__main__":
    if sys.argv[1] == "join":
        O = Path(sys.argv[2]); L = {}
        for step in (1, 2, 3):
            m = 2 ** (step - 1); rows = []
            for r in range(20 * m): cols = {int(f.stem.split("_")[1]) for f in (O / str(step)).glob(f"{r}_*.webp")}; n = 40 // WIDE(r // m) * m; rows.append("".join("1" if c in cols else "0" for c in range(n)))
            L[step] = rows; print(step, sum(q.count("1") for q in rows), "squares", round(sum(f.stat().st_size for f in (O / str(step)).iterdir()) / 1e6), "MB"); assert step > 1 or all("0" not in q for q in rows)
        (O / "fine.json").write_text(json.dumps({"n": N, "gutter": G, "steps": L, "source": "NASA Blue Marble Next Generation, August 2004 · NOAA ETOPO 2022"}, separators=(",", ":")))
    else:
        p, out = int(sys.argv[1]), Path(sys.argv[2]); c, half = p % 4, p // 4; t = time.time()
        for r in range(10 * half, 10 * half + 10):
            for lo in range(-180, 180, 9 * WIDE(r)):
                if (lo + 180) // 90 == c: n = block(r, lo, out); print(r, lo, n, "squares", round(time.time() - t), "s", flush=True)
