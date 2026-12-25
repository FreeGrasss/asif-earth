"""Drought, fire and floods for ASIF Charts (drought.html in FreeGrasss/asif-charts-demo).

Runs a few times a day, writes everything into the folder it is started in (the website of this repository), and keeps what it had when a source
does not answer. Nothing is kept in git. Writes:
  earth.json              what the page reads: rivers, burnt area, the list of warnings, and the day of every map
  fires-world.png, fires-north.png        hot spots of the last seven days (NASA FIRMS, MODIS)
  drought-<key>.png       maps of the Copernicus drought observatories, with coasts and a scale
Sources and their terms:
  Rivers: GloFAS (Copernicus), through Open-Meteo, CC BY 4.0. A model, not a gauge.
  Burnt area: Global Wildfire Information System, through Our World in Data, CC BY 4.0
  Hot spots: NASA FIRMS, free to use
  Drought: European and Global Drought Observatories, Copernicus Emergency Management Service, CC BY 4.0
  Warnings: GDACS (EU and UN). Its robots.txt asks for one visit a minute, between 04:00 and 06:45 UTC: we ask once a day, in those hours.
"""
import datetime as dt
import io
import json
import os
import re
import time
import urllib.request
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LogNorm
from matplotlib.path import Path as MPath
from PIL import Image

HERE = Path(__file__).resolve().parent
AGENT = "ASIF Charts (forum.arctic-sea-ice.net companion site)"
INK, SEA, LAND, RED = "#13293d", "#eaf3f8", "#d9dfe3", "#e10600"
NOW = dt.datetime.now(dt.timezone.utc)
TODAY = NOW.date()

# the largest rivers that end in the Arctic Ocean or bring their water there; the point is on the river near its mouth, where the model has its water
RIVERS = {
    "Ob": (66.575, 67.075, "Kara Sea"), "Yenisei": (67.425, 86.525, "Kara Sea"), "Lena": (70.775, 127.525, "Laptev Sea"),
    "Kolyma": (68.725, 158.675, "East Siberian Sea"), "Mackenzie": (67.525, -133.875, "Beaufort Sea"), "Yukon": (61.925, -162.875, "Bering Sea"),
}
PLACES = ["World", "Russia", "Canada", "United States", "Europe (excl. Russia)", "European Union (27)", "Asia", "Africa", "South America", "Oceania", "Australia", "Brazil", "Indonesia", "Kazakhstan", "Mongolia", "Spain", "Portugal", "Greece", "Italy", "France"]
WMS = "https://drought.emergency.copernicus.eu/api/wms?SERVICE=WMS&VERSION=1.1.1"
WORLD, EUROPE = (-180, -58, 180, 84), (-25, 27, 45, 72)
# key: layers, layer of the legend, extra, area, name, what it says
DROUGHT = {
    "soil": ("smang", "smang", "", WORLD, "Soil moisture", "How wet the soil is, against normal for the time of year"),
    "rain3": ("spaST", "spaST", "&SELECTED_TIMESCALE=03", WORLD, "Rain, 3 months", "Rain and snow of the last three months, against normal"),
    "rain12": ("spaLT", "spaLT", "&SELECTED_TIMESCALE=12", WORLD, "Rain, 12 months", "Rain and snow of the last twelve months, against normal"),
    "water": ("twsan", "twsan", "", WORLD, "All water on land", "Snow, soil, lakes and groundwater together, weighed from space (GRACE), against normal"),
    "europe": ("cdiad,cdirc", "cdinx", "", EUROPE, "Europe", "Rain, soil and plants together: from watch to alert"),
}


def get(url, tries=4, wait=8, timeout=120):
    for i in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": AGENT}), timeout=timeout) as r:
                return r.read()
        except Exception as e:
            err = e
            time.sleep(wait * (i + 1))
    raise RuntimeError(f"{url.split('?')[0]}: {err}")


# ---------------------------------------------------------------- rivers
def rivers():
    out = []
    for name, (lat, lon, sea) in RIVERS.items():
        d = json.loads(get(f"https://flood-api.open-meteo.com/v1/flood?latitude={lat}&longitude={lon}&daily=river_discharge&start_date=1997-01-01&end_date={TODAY + dt.timedelta(days=30)}", tries=5, wait=4, timeout=40))["daily"]
        s = pd.Series(d["river_discharge"], index=pd.to_datetime(d["time"]), dtype=float).dropna()
        if len(s) < 9000:
            raise RuntimeError(f"{name}: too few days")
        q = s[~((s.index.month == 2) & (s.index.day == 29))]
        doy = q.index.day_of_year - ((q.index.is_leap_year) & (q.index.month > 2)).astype(int)
        t = pd.DataFrame({"y": q.index.year, "d": doy, "v": q.values}).pivot(index="d", columns="y", values="v")
        if t.max().max() < 1000:
            raise RuntimeError(f"{name}: the point is not on the river any more")
        base = t.loc[:, 1997:2020]
        ring = lambda x: pd.concat([x.iloc[-10:], x, x.iloc[:10]]).rolling(11, center=True).mean().iloc[10:-10]
        low, mid, high = (ring(base.quantile(p, axis=1)) for p in (.1, .5, .9))
        year = TODAY.year; day = min((dt.date(2001, TODAY.month, 28 if (TODAY.month, TODAY.day) == (2, 29) else TODAY.day) - dt.date(2001, 1, 1)).days + 1, 365)
        km3 = lambda v: round(float(v) * 86400 / 1e9, 1)
        so_far = t.loc[:day].sum()
        whole = {int(y): km3(t[y].sum()) for y in t if y < year and t[y].notna().sum() > 360}
        n = lambda v: [None if pd.isna(x) else int(round(x, -1 if x < 1000 else -2)) for x in v]
        out.append({"name": name, "sea": sea, "now": int(round(t.loc[day, year], -1)), "normal": int(round(mid[day], -1)), "low": int(round(low[day], -1)), "high": int(round(high[day], -1)),
                    "so_far": km3(so_far[year]), "so_far_all": {int(y): km3(v) for y, v in so_far.items() if y <= year and t.loc[:day, y].notna().sum() > day - 5}, "years": whole,
                    "band": [n(low), n(mid), n(high)], "this": n(t[year]), "last": n(t[year - 1]), "day": day, "next": n(t.loc[:, year + 1]) if year + 1 in t else None})
        print("[rivers]", name, out[-1]["now"], out[-1]["normal"], out[-1]["so_far"])
        time.sleep(2)
    return {"year": TODAY.year, "date": str(TODAY), "list": out}


# ---------------------------------------------------------------- burnt area
OWID = {}


def weeks_of(d, p, year, week):
    t = d[(d.place == p) & (d.w <= 52)].pivot_table(index="w", columns="y", values="ha", aggfunc="sum").reindex(range(1, 53))
    return None if t.empty or year not in t else {int(y): [None if pd.isna(v) or (y == year and i > week) else int(v) for i, v in t[y].items()] for y in t}


def burnt():
    d = pd.read_csv(io.BytesIO(get("https://ourworldindata.org/grapher/weekly-area-burnt-by-wildfires.csv", timeout=200)))
    d.columns = ["place", "code", "week", "ha"]
    d["y"], d["w"] = d.week.str[:4].astype(int), d.week.str[-2:].astype(int)
    newest = d[d.place == "World"].sort_values(["y", "w"]).iloc[-1]
    year, week = int(newest.y), int(newest.w)
    out = []
    for p in PLACES:
        w = weeks_of(d, p, year, week)
        if w: out.append({"name": p.replace(" (27)", "").replace("Europe (excl. Russia)", "Europe without Russia"), "weeks": w})
    OWID.update(d=d, year=year, week=week)
    print("[fire]", len(out), "places, to week", week, "of", year)
    return {"year": year, "week": week, "to": str(dt.date.fromisocalendar(year, week, 7)), "list": out}


# ---------------------------------------------------------------- maps
def land():
    out = []
    for f in json.loads((HERE / "land.json").read_text())["features"]:
        g = f["geometry"]
        for poly in ([g["coordinates"]] if g["type"] == "Polygon" else g["coordinates"]):
            out.append(np.array(poly[0], float))
    return out


def polar(lon, lat):
    r, a = np.tan(np.radians(90 - np.asarray(lat, float)) / 2), np.radians(np.asarray(lon, float))
    return r * np.sin(a), -r * np.cos(a)


def countries():
    """[(name, box, path)], from Natural Earth (1:110 million): good enough to say in which country a fire is, not to the kilometre."""
    out = []
    for c in json.loads((HERE / "countries.json").read_text()):
        for ring in c["g"]:
            a = np.array(ring, float); out.append((c["n"], a.min(0), a.max(0), MPath(a)))
    return out


def report(f, burnt):
    """The fire report of the last whole day (UTC), in fixed sentences: every number is counted from the list of hot spots."""
    f = f.copy(); f["country"] = ""
    xy = f[["longitude", "latitude"]].values; name = np.array([""] * len(f), dtype=object)
    for n, lo, hi, path in countries():
        i = np.where((xy >= lo - .1).all(1) & (xy <= hi + .1).all(1) & (name == ""))[0]
        if len(i): name[i[path.contains_points(xy[i])]] = n
    shapes = [(n, path.vertices) for n, _, _, path in countries()]
    for i in np.where(name == "")[0]:                                                          # small islands are not on this map: the nearest coast within 3 degrees
        best = min(((((v - xy[i]) ** 2).sum(1).min(), n) for n, v in shapes), key=lambda z: z[0])
        if best[0] < 9: name[i] = best[1]
    f["country"] = name; the = lambda n: {"United States of America": "the United States", "Democratic Republic of the Congo": "the DR Congo", "Central African Republic": "the Central African Republic", "Philippines": "the Philippines", "People's Republic of China": "China"}.get(n, n)
    days = sorted(f.acq_date.unique()); day = max(d for d in days if d < str(TODAY)); before = [d for d in days if d < day][-6:]
    q, w = f[f.acq_date == day], f[f.acq_date.isin(before)]; n, m = len(q), len(w) / max(1, len(before)); d = dt.date.fromisoformat(day)
    num = lambda v: f"{int(v):,}"; listed = lambda l: ", ".join(l[:-1]) + " and " + l[-1] if len(l) > 1 else l[0] if l else "nowhere"
    top = q[q.country != ""].country.value_counts().head(5); power = q[q.country != ""].groupby("country").frp.sum().sort_values(ascending=False); last = w.country.value_counts() / max(1, len(before))
    change = (n / m - 1) * 100; parts = []
    parts.append(["The last day", f"A satellite saw {num(n)} hot spots on {d.day} {d:%B}, {'about as many as' if abs(change) < 10 else f'{abs(change):.0f}% ' + ('more than' if change > 0 else 'fewer than')} on an average day of the week before. Most were in {listed([f'{the(c)} ({num(v)})' for c, v in top.items()])}."])
    up = [(c, v, last.get(c, 0)) for c, v in q[q.country != ""].country.value_counts().items() if v >= 40 and v > 2 * last.get(c, 0)]
    if up: parts.append(["Growing", "Much more than in the days before: " + listed([f"{the(c)} ({num(v)}, was {num(round(b))} a day)" for c, v, b in up[:3]]) + "."])
    s = q.sort_values("frp").iloc[-1]; where = the(s.country) if s.country else "no country on our map"
    parts.append(["The strongest", f"The strongest single hot spot gave {num(s.frp)} megawatt of heat, in {where}, near {abs(s.latitude):.1f}° {'N' if s.latitude >= 0 else 'S'}, {abs(s.longitude):.1f}° {'E' if s.longitude >= 0 else 'W'}." + (f" All fires together gave most heat in {the(power.index[0])}." if len(power) else "")])
    a, b = int((q.latitude > 66.56).sum()), int((q.latitude > 50).sum()); a7 = int((f.latitude > 66.56).sum())
    parts.append(["The north", ((f"North of 50° N there {'was 1 hot spot' if b == 1 else f'were {num(b)} hot spots'}, " + (f"{num(a)} of them inside the Arctic Circle." if a and b > 1 else "inside the Arctic Circle." if a else "none of them inside the Arctic Circle." if b > 1 else "not inside the Arctic Circle.")) if b else "No hot spots at all north of 50° N.") + (f" In the whole week {num(a7)} inside the Arctic Circle." if a7 else " In the whole week none inside the Arctic Circle.") + (" It is winter there: the big fires of the north come from May to September." if d.month in (11, 12, 1, 2, 3) else "")])
    if burnt:
        y, k = burnt["year"], burnt["week"]; line = []
        for p in ("World", "Russia", "Canada"):
            v = next((x["weeks"] for x in burnt["list"] if x["name"] == p), None)
            if v:
                c = {int(z): sum(u or 0 for u in ws[:k]) for z, ws in v.items()}; now = c.pop(y); mean = sum(c.values()) / len(c); rank = sum(o > now for o in c.values()) + 1
                line.append((p, now, (now / mean - 1) * 100, rank, len(c) + 1))
        if line:
            p = line[0]; txt = f"So far {y} counts {p[1] / 1e6:.0f} million burnt hectares in the whole world, {abs(p[2]):.0f}% {'less' if p[2] < 0 else 'more'} than the mean since 2012" + (", the least of all those years" if p[3] == p[4] else ", the most of all those years" if p[3] == 1 else "") + "."
            for p in line[1:]: txt += f" {p[0]}: {p[1] / 1e6:.1f} million, " + ("about the mean." if abs(p[2]) < 3 else f"{abs(p[2]):.0f}% {'less' if p[2] < 0 else 'more'}.")
            parts.append(["This year", txt])
    # what the page draws: every day of the week, the countries of the day, and for the twelve countries with the most fires the story behind a click
    whole = [x for x in days if x <= day]; per = f[f.acq_date.isin(whole)]; other = {"United States of America": "United States", "Democratic Republic of the Congo": "Democratic Republic of Congo", "United Republic of Tanzania": "Tanzania", "Republic of the Congo": "Congo", "Ivory Coast": "Cote d'Ivoire", "Côte d'Ivoire": "Cote d'Ivoire", "People's Republic of China": "China", "Republic of Serbia": "Serbia", "Czech Republic": "Czechia", "Dem. Rep. Congo": "Democratic Republic of Congo", "Central African Rep.": "Central African Republic", "S. Sudan": "South Sudan"}
    rings = {}
    for z in json.loads((HERE / "countries.json").read_text()): rings.setdefault(z["n"], []).extend(z["g"])
    places = []
    for c, v in f[f.country != ""].country.value_counts().head(12).items():
        g = f[f.country == c]; s_ = g.sort_values("frp").iloc[-1]; m_ = g if len(g) <= 1500 else g.sort_values("frp").iloc[::-1].iloc[:1500]
        places.append({"name": the(c), "n": int(v), "days": [int((g.acq_date == x).sum()) for x in whole], "heat": int(q[q.country == c].frp.sum()), "strong": [int(s_.frp), round(float(s_.latitude), 1), round(float(s_.longitude), 1), s_.acq_date],
                       "xy": [z for a_, b_, d_ in zip(m_.longitude, m_.latitude, m_.acq_date) for z in (round(float(a_), 2), round(float(b_), 2), days.index(d_))], "line": [[round(u, 1) for p_ in ring for u in p_] for ring in rings.get(c, [])], "weeks": weeks_of(OWID["d"], other.get(c, c), OWID["year"], OWID["week"]) if OWID else None})
    draw = {"dates": whole, "all": [int((per.acq_date == x).sum()) for x in whole], "north": [int(((per.acq_date == x) & (per.latitude > 50)).sum()) for x in whole], "arctic": [int(((per.acq_date == x) & (per.latitude > 66.56)).sum()) for x in whole], "top": [[the(c), int(v), round(float(last.get(c, 0)))] for c, v in q[q.country != ""].country.value_counts().head(8).items()], "places": places, "every": days}
    title = f"Fire report, {d.day} {d:%B %Y}"
    text = f"[b]{title}[/b]\n\n" + "\n\n".join(f"[b]{h}[/b]\n{x}" for h, x in parts) + "\n\n[i]Hot spots: NASA FIRMS (MODIS). One large fire gives many hot spots, clouds hide some. Burnt area: GWIS.[/i]\n[url=https://freegrasss.github.io/asif-charts-demo/drought.html#fires]Maps and tables on ASIF Charts[/url]"
    print("[report]", text)
    return {"day": day, "title": title, "parts": parts, "text": text, "draw": draw, "week": [[the(c), int(v)] for c, v in f[f.country != ""].country.value_counts().head(12).items()]}


def fires(burnt=None, past=None):
    past = dict(past or {})
    f = pd.read_csv(io.BytesIO(get("https://firms.modaps.eosdis.nasa.gov/data/active_fire/modis-c6.1/csv/MODIS_C6_1_Global_7d.csv")))
    f = f[f.confidence >= 50]
    if len(f) < 1000:
        raise RuntimeError("too few hot spots")
    a, b = pd.Timestamp(f.acq_date.min()), pd.Timestamp(f.acq_date.max())
    when = f"{a.day} {a:%B} to {b.day} {b:%B %Y}" if a.month != b.month else f"{a.day} to {b.day} {b:%B %Y}"
    coast = land(); f = f.sort_values("frp"); size, norm = 1.2 + np.sqrt(f.frp.clip(1, 900)) * .32, LogNorm(5, 500)
    credit = "Data: NASA FIRMS, MODIS on Terra and Aqua, collection 6.1. Map: ASIF Charts"
    fig, ax = plt.subplots(figsize=(14, 6.9)); ax.set_facecolor(SEA)
    for c in coast: ax.fill(c[:, 0], c[:, 1], fc=LAND, ec="#9aa9b4", lw=.4)
    p = ax.scatter(f.longitude, f.latitude, s=size, c=f.frp.clip(5, 500), cmap="YlOrRd", norm=norm, lw=0, zorder=3)
    ax.set_xlim(-180, 180); ax.set_ylim(-58, 84); ax.set_aspect(1.15); ax.set_xticks([]); ax.set_yticks([])
    cb = fig.colorbar(p, ax=ax, fraction=.022, pad=.012); cb.set_label("Strength of the fire, megawatt", fontsize=11); cb.set_ticks([5, 20, 50, 100, 200, 500]); cb.set_ticklabels(["5", "20", "50", "100", "200", "500+"])
    ax.set_title(f"Fires seen from space, {when}", fontsize=16, fontweight="bold", color=INK, loc="left"); fig.text(.5, .025, credit, ha="center", fontsize=9, style="italic", color="#555")
    fig.tight_layout(rect=(0, .04, 1, 1)); fig.savefig("fires-world.png", dpi=130, facecolor="white"); plt.close(fig)
    n = f[f.latitude > 45]; fig, ax = plt.subplots(figsize=(9, 9.6)); ax.set_facecolor(SEA); R = polar(0, 45)[1] * -1
    for c in coast:
        if c[:, 1].max() < 40: continue
        q = np.concatenate([np.linspace(c[i], c[i + 1], max(2, int(np.abs(c[i + 1] - c[i]).max() / 2))) for i in range(len(c) - 1)]); q[:, 1] = q[:, 1].clip(38, 90)
        x, y = polar(q[:, 0], q[:, 1]); ax.fill(x, y, fc=LAND, ec="#9aa9b4", lw=.5)
    for lat in (50, 66.56, 80): x, y = polar(np.linspace(0, 360, 361), np.full(361, lat)); ax.plot(x, y, color="#6d8798", lw=1.1 if lat == 66.56 else .5, ls="--" if lat == 66.56 else ":")
    x, y = polar(n.longitude, n.latitude); ax.scatter(x, y, s=size[n.index] * 2.4, c=n.frp.clip(5, 500), cmap="YlOrRd", norm=norm, lw=.2, ec="#7a1b00", zorder=3)
    ax.set_xlim(-R, R); ax.set_ylim(-R, R); ax.set_aspect(1); ax.set_xticks([]); ax.set_yticks([])
    ax.set_title(f"Fires in the north, {when}", fontsize=16, fontweight="bold", color=INK, loc="left")
    fig.text(.5, .018, f"{len(n):,} hot spots north of 45° N, {int((f.latitude > 66.56).sum())} of them inside the Arctic Circle (thick broken line).\nSome gas flares and volcanoes count too. {credit}", ha="center", fontsize=9, style="italic", color="#555")
    fig.tight_layout(rect=(0, .055, 1, .985)); fig.savefig("fires-north.png", dpi=130, facecolor="white"); plt.close(fig)
    print("[fires]", len(f), "hot spots,", when)
    try:
        said = report(f, burnt)
    except Exception as e:
        print(f"::warning::fire report: {e}"); said = None
    if said:
        g = said["draw"]
        for x, a_, b_, c_ in zip(g["dates"], g["all"], g["north"], g["arctic"]): past[x] = [a_, b_, c_]
        g["long"] = [[x, *past[x]] for x in sorted(past)[-400:]]
    return {"past": {x: past[x] for x in sorted(past)[-400:]}, "report": said, "when": when, "to": str(b.date()), "all": int(len(f)), "north": int((f.latitude > 50).sum()), "arctic": int((f.latitude > 66.56).sum())}


def drought(old):
    page, coast, out = get("https://drought.emergency.copernicus.eu/data/wms-service").decode("utf-8", "replace"), land(), []
    for key, (layers, legend, extra, box, name, says) in DROUGHT.items():
        had = next((x for x in old or [] if x["key"] == key), None); file = f"drought-{key}.png"
        try:
            day = re.search(rf"LAYERS={re.escape(layers)}&[^\"]*?TIME=(\d{{4}}-\d\d-\d\d)", page)[1]
            if had and had["day"] == day and Path(file).exists():
                out.append(had); continue
            wide = box is WORLD; w, h = (2000, round(2000 * (box[3] - box[1]) / (box[2] - box[0]))) if wide else (1500, round(1500 * (box[3] - box[1]) / (box[2] - box[0])))
            m = Image.open(io.BytesIO(get(f"{WMS}&REQUEST=GetMap&LAYERS={layers}&SRS=EPSG:4326&BBOX={','.join(map(str, box))}&WIDTH={w}&HEIGHT={h}&STYLE=&FORMAT=image/png&TIME={day}{extra}"))).convert("RGBA")
            if np.asarray(m)[..., :3].std() < 2:
                raise RuntimeError("an empty map")
            g = Image.open(io.BytesIO(get(f"{WMS}&REQUEST=GetLegendGraphic&LAYER={legend}&FORMAT=image/png"))).convert("RGBA")
            x = np.asarray(m).copy(); x[(x[..., :3] > 250).all(-1), 3] = 0                    # white is 'normal': let the land show
            asp = 1.15 if wide else 1.55; fig, ax = plt.subplots(figsize=(14, 6.95) if wide else (11, 11.4)); ax.set_facecolor(SEA)
            for c in coast: ax.fill(c[:, 0], c[:, 1], fc="#f4f5f4", ec="none")
            im = ax.imshow(x, extent=(box[0], box[2], box[1], box[3]), aspect=asp, zorder=2, interpolation="nearest")
            if wide and key != "soil":                                                          # rain is measured over the sea too: only the land counts here
                im.set_clip_path(MPath.make_compound_path(*[MPath(c) for c in coast]), ax.transData)
            for c in coast: ax.plot(c[:, 0], c[:, 1], color="#5c6b76", lw=.6, zorder=3)
            ax.set_xlim(box[0], box[2]); ax.set_ylim(box[1], box[3]); ax.set_xticks([]); ax.set_yticks([])
            iw = .125 if wide else .27; at = ax.inset_axes([.008, .02, iw, iw * g.height / g.width * (2.2 if wide else .98)], zorder=5); at.imshow(g); at.axis("off")
            d = dt.date.fromisoformat(day); ax.set_title(f"{name}: {says[0].lower() + says[1:]}. {d.day} {d:%B %Y}", fontsize=14.5 if wide else 13, fontweight="bold", color=INK, loc="left")
            fig.text(.5, .02, f"© European Union, Copernicus Emergency Management Service, {'European' if key == 'europe' else 'Global'} Drought Observatory, CC BY 4.0. Coasts: Natural Earth. Map: ASIF Charts", ha="center", fontsize=9, style="italic", color="#555")
            fig.tight_layout(rect=(0, .035, 1, 1)); fig.savefig(file, dpi=130, facecolor="white"); plt.close(fig)
            out.append({"key": key, "name": name, "says": says, "day": day, "file": file}); print("[drought]", key, day)
        except Exception as e:
            print(f"[drought] {key}: {e}")
            if had: out.append(had)
    return out


# ---------------------------------------------------------------- warnings
def warnings():
    a = TODAY - dt.timedelta(days=30); rows = []
    d = json.loads(get(f"https://www.gdacs.org/gdacsapi/api/events/geteventlist/SEARCH?eventlist=FL;DR;WF&fromdate={a}&todate={TODAY}&alertlevel=Orange;Red;Green", tries=1))
    for f in d["features"]:
        p = f["properties"]
        if p["alertlevel"] == "Green" and p["eventtype"] != "FL":
            continue
        rows.append({"type": p["eventtype"], "level": p["alertlevel"], "name": re.sub(r"^(Drought|Flood|Forest fires?|Wildfires?) in ", "", p.get("name") or p.get("country") or ""), "from": p["fromdate"][:10], "to": p["todate"][:10],
                     "how": re.sub(r"\s+", " ", str((p.get("severitydata") or {}).get("severitytext") or "")).strip(), "url": p["url"]["report"], "countries": [c["countryname"] for c in p.get("affectedcountries") or []]})
    print("[warnings]", len(rows))
    return {"asked": str(TODAY), "list": rows}


def main():
    try:
        data = json.loads(Path("earth.json").read_text())
    except Exception:
        data = {}
    def do(key, fn):
        try:
            data[key] = fn()
        except Exception as e:
            print(f"::warning::{key}: {e}")
    do("rivers", rivers); do("burnt", burnt); do("fires", lambda: fires(data.get("burnt"), data.get("fires", {}).get("past"))); do("drought", lambda: drought(data.get("drought")))
    minute = NOW.hour * 60 + NOW.minute
    if 240 <= minute <= 400 and data.get("warnings", {}).get("asked") != str(TODAY):          # the hours that GDACS asks for
        do("warnings", warnings)
    for f in Path(".").glob("*.png"):                                                        # 256 colours: about three times lighter
        i = Image.open(f)
        if i.mode != "P":
            i.convert("RGB").quantize(256, dither=Image.Dither.NONE).save(f, optimize=True)
    data["updated"] = NOW.strftime("%Y-%m-%d %H:%M UTC")
    Path("earth.json").write_text(json.dumps(data, separators=(",", ":")))
    print("done", {k: os.path.getsize(k) // 1000 for k in os.listdir(".") if "." in k})


if __name__ == "__main__":
    main()
