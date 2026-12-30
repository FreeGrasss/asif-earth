"""The look of the sharp Earth: the same recipe as the picture of the whole Earth (tools/atlas/earth.py in the repository asif-charts.github.io), at 500 metres a dot. render(c, z, lat): colours of the Blue Marble, metres of ETOPO and the latitude of every row, in; colour (0..1) and how much land there is (0..1), out"""
import numpy as np
from scipy.ndimage import gaussian_filter, gaussian_filter1d, distance_transform_edt, median_filter
from scipy.fft import rfft, irfft, rfftfreq, next_fast_len
DOT = 111195 / 240      # metres from row to row
ROCK = ((500, 1.7, .34), (1600, 3.2, .26), (6000, 13, .20), (16000, 30, .20)); CAP = ((500, 2.2, .22), (1600, 5, .24), (6000, 20, .22), (20000, 70, .32)); FLOOR = ((900, 1.6, .25), (4000, 4.5, .35), (14000, 11, .40))
def smooth(a, s, cos):      # a gaussian of s metres; along the row for every latitude its own, because further north a dot is narrower
    g = gaussian_filter1d(a, s / DOT, axis=0, mode="nearest", truncate=3); n = next_fast_len(a.shape[1] + 2, real=True); f = rfftfreq(n) * 2 * np.pi; F = rfft(g - g.mean(), n, axis=1, workers=-1); F *= np.exp(-.5 * (f[None] * (s / DOT / cos)[:, None]) ** 2).astype(np.float32); return irfft(F, n, axis=1, workers=-1)[:, :a.shape[1]].astype(np.float32) + g.mean()
def light(a, cos, scales):
    out = 0
    for s, k, w in scales:
        g = smooth(a, s * .7, cos); y, x = np.gradient(g, DOT); x = x / cos[:, None]; nx, ny = -x * k, -y * k; out = out + w * (-.55 * nx - .55 * ny + .63) / np.sqrt(nx * nx + ny * ny + 1) / .63
    return out
def render(c, z, lat):
    c = c.astype(np.float32) / 255; cos = np.maximum(np.cos(np.radians(lat)), .08); La = lat[:, None]
    dark = (c[..., 2] > c[..., 0] * 1.3) & (c.mean(-1) < .19); white = c.min(-1) > .5
    land = ((z > 0) | (c[..., 0] >= c[..., 2] * .95) & (z > -60)) & ~dark | white & ((La < -60) | (z > 0)); land = median_filter(land.astype(np.uint8), 3).astype(bool)
    if land.any():
        ii = distance_transform_edt(~land, return_distances=False, return_indices=True); C = c[tuple(ii)]; Z = np.where(land, z, 0); C = np.clip(C + .55 * (C - gaussian_filter(C, (1.1, 1.1, 0))), 0, 1)      # the photo is a little soft
        rock = np.clip(light(Z, cos, ROCK), .42, 1.6)[..., None]; cap = np.clip(light(Z, cos, CAP), .4, 1.2)[..., None]; ice = np.clip((C.min(-1) - .42) / .2, 0, 1); ice = gaussian_filter(ice, .8)[..., None]
        g = np.clip(C, 0, 1) ** .62; grey = g.mean(-1, keepdims=True); L = (grey + (g - grey) * .78) * np.array([1.04, 1.0, .93], np.float32) * rock; L = L * (1 - ice) + np.array([.82, .86, .895], np.float32) * (.42 + .58 * cap) * ice
    else: L = np.zeros_like(c)
    depth = np.clip(-np.where(land, 0, z), 0, 6500); a = np.array([[0, .150, .330, .455], [200, .098, .258, .385], [1500, .066, .190, .305], [3500, .046, .143, .245], [6500, .030, .100, .185]]); S = np.stack([np.interp(depth, a[:, 0], a[:, k]) for k in (1, 2, 3)], -1).astype(np.float32)
    S *= np.clip(light(np.minimum(z, 0), cos, FLOOR), .66, 1.42)[..., None]; soft = gaussian_filter(land.astype(np.float32), .55); return np.clip(L * soft[..., None] + S * (1 - soft[..., None]), 0, 1), soft
