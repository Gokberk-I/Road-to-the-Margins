#!/usr/bin/env python3
"""ll30_harita.py — makale haritası: örneklem ilçeleri, ilçedeki Alevi köyü payına göre (yalnız ilçe düzeyinde toplam) (2026-11-19)
İlçe sınırları: geoBoundaries TUR ADM2 (gbOpen, sadeleştirilmiş; CC BY 4.0) -> argv[2]. İl sınırları: scripts/outcome/access_time/tr_il.geojson.
Eşleme: ilçe merkezi koordinatı (ilce_merkezleri_genis.csv) hangi ADM2 poligonunun içindeyse o ilçe. Köy koordinatı kullanılmaz ve haritaya yazılmaz.
Renk: ilçedeki örneklem köylerinde Alevi payı, 5 sınıf, tek tonlu mavi (dataviz paletinin sıralı rampası). Örneklem dışı ilçeler nötr gri.
Envanter illeri (Tokat, Sivas, Erzincan, Amasya) koyu çerçeve.
Çıktı: cikti/figures/map_districts_alevi_share.png ve .pdf ; cikti/tam/harita_ilce_ozet.csv (ilçe, Alevi köyü, karşılaştırma köyü, pay)
Kullanım: LL_ORNEKLEM=A PYTHONPATH=/tmp/pylib python3 ll30_harita.py <repo kökü> <adm2.geojson>
"""
import sys, os, json
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from shapely.geometry import shape, Point
from shapely.ops import unary_union
REPO = os.path.abspath(sys.argv[1]); HK = os.path.join(REPO, "analysis"); sys.path.insert(0, HK)
from ll_ortak import yukle
d = yukle(REPO); S = d.groupby("ilce_key").agg(n=("alevi", "size"), a=("alevi", "sum")).reset_index(); S["pay"] = S.a / S.n
ic = pd.read_csv(os.path.join(REPO, "scripts/outcome/access_time/ilce_merkezleri_genis.csv")); ic["ilce_key"] = ic.k_il.astype(str) + "|" + ic.k_ilce.astype(str); S = S.merge(ic[["ilce_key", "ilce_lat", "ilce_lon"]].drop_duplicates("ilce_key"), on="ilce_key", how="left")
F = json.load(open(sys.argv[2]))["features"]; G = [shape(f["geometry"]) for f in F]
def bul(lat, lon):
    p = Point(lon, lat)
    for i, g in enumerate(G):
        if g.contains(p): return i
    dd = [g.distance(p) for g in G]; return int(np.argmin(dd))
S["poly"] = [bul(r.ilce_lat, r.ilce_lon) if pd.notna(r.ilce_lat) else -1 for r in S.itertuples()]
dup = S[S.poly.duplicated(keep=False) & (S.poly >= 0)]; print(f"örneklem ilçesi {len(S)}, koordinatsız {int((S.poly < 0).sum())}, aynı poligona düşen {len(dup)}")
if len(dup): print(dup[["ilce_key", "poly"]].to_string())
P = S.groupby("poly").agg(n=("n", "sum"), a=("a", "sum")).reset_index(); P["pay"] = P.a / P.n
IL = json.load(open(os.path.join(REPO, "scripts/outcome/access_time/tr_il.geojson")))["features"]
INV = {"Tokat", "Sivas", "Erzincan", "Amasya"}
BINS = [(-0.001, 0.0, "0"), (0.0, 0.10, "1–10"), (0.10, 0.25, "10–25"), (0.25, 0.50, "25–50"), (0.50, 1.0, "50–100")]
COL = ["#cde2fb", "#9ec5f4", "#5598e7", "#256abf", "#0d366b"]   # sıralı mavi rampa: 100, 200, 350, 500, 700
GRI, INK, SURF = "#f1f0ed", "#222220", "#ffffff"
def renk(p):
    for (lo, hi, _), c in zip(BINS, COL):
        if lo < p <= hi or (hi == 0.0 and p == 0.0): return c
    return COL[-1]
fig, ax = plt.subplots(figsize=(10.5, 5.2), dpi=300); fig.patch.set_facecolor(SURF); ax.set_facecolor(SURF)
def ciz(g, **kw):
    for poly in (g.geoms if g.geom_type == "MultiPolygon" else [g]):
        x, y = poly.exterior.xy; ax.fill(x, y, **kw)
pay = dict(zip(P.poly, P.pay))
import unicodedata, re
def nzl(x): x = unicodedata.normalize("NFKD", str(x).replace("İ", "I").replace("ı", "i")); return re.sub(r"[^a-z]", "", "".join(c for c in x if not unicodedata.combining(c)).lower())
METRO = {nzl(x) for x in ["Adana", "Ankara", "Antalya", "Aydın", "Balıkesir", "Bursa", "Denizli", "Diyarbakır", "Erzurum", "Eskişehir", "Gaziantep", "Hatay", "İstanbul", "İzmir", "Kahramanmaraş", "Kayseri", "Kocaeli", "Konya", "Malatya", "Manisa", "Mardin", "Mersin", "Muğla", "Ordu", "Sakarya", "Samsun", "Şanlıurfa", "Tekirdağ", "Trabzon", "Van"]}
ILG = [(nzl(f["properties"]["name"]), shape(f["geometry"])) for f in IL]; bulunan = {n for n, _ in ILG} & METRO; print("büyükşehir eşleşen:", len(bulunan), "/ 30; eksik:", METRO - bulunan)
def il_of(g):
    p = g.representative_point()
    for n, h in ILG:
        if h.contains(p): return n
    return None
GRI_M = "#d2d1cc"; uyari = 0
for i, g in enumerate(G):
    m = il_of(g) in METRO
    if i in pay:
        uyari += m; ciz(g, facecolor=renk(pay[i]), edgecolor=SURF, linewidth=0.25)
    else: ciz(g, facecolor=GRI_M if m else GRI, edgecolor=SURF, linewidth=0.25)
print("büyükşehir ilinde kalan örneklem ilçesi (0 olmalı):", uyari)
for f in IL:
    g = shape(f["geometry"]); lw, c, z = (1.4, INK, 5) if f["properties"]["name"] in INV else (0.35, "#8a8984", 4)
    for poly in (g.geoms if g.geom_type == "MultiPolygon" else [g]):
        x, y = poly.exterior.xy; ax.plot(x, y, color=c, linewidth=lw, zorder=z, solid_joinstyle="round")
    if f["properties"]["name"] in INV:
        c0 = g.representative_point(); nm = f["properties"]["name"]; xy = {"Amasya": (34.4, 41.55), "Tokat": (36.9, 41.55), "Sivas": (35.6, 38.35), "Erzincan": (40.2, 40.75)}[nm]
        ax.annotate(nm, (c0.x, c0.y), xytext=xy, textcoords="data", fontsize=8.5, color=INK, zorder=6, ha="center", va="center", arrowprops=dict(arrowstyle="-", color=INK, lw=0.6, shrinkA=2, shrinkB=0))
ax.set_aspect(1 / np.cos(np.radians(39))); ax.set_xlim(25.6, 44.9); ax.set_ylim(35.8, 42.2); ax.axis("off")
h = [Patch(facecolor=c, edgecolor="none", label=l) for c, (_, _, l) in zip(COL, BINS)] + [Patch(facecolor=GRI, edgecolor="none", label="Not in sample"), Patch(facecolor="#d2d1cc", edgecolor="none", label="Metropolitan province (outside main sample)")] + [Patch(facecolor=SURF, edgecolor=INK, linewidth=1.4, label="Road inventory provinces")]
lg = ax.legend(handles=h, title="Alevi villages as a share of sample villages in the district (%)", loc="lower left", fontsize=7.5, title_fontsize=8, frameon=False, ncol=4, bbox_to_anchor=(0.0, -0.13), handlelength=1.6, columnspacing=1.2)
plt.tight_layout(); out = os.path.join(REPO, "cikti/figures/map_districts_alevi_share"); fig.savefig(out + ".png", bbox_inches="tight", facecolor=SURF); fig.savefig(out + ".pdf", bbox_inches="tight", facecolor=SURF)
S[["ilce_key", "a", "n", "pay"]].rename(columns={"a": "alevi_koy", "n": "koy"}).to_csv(os.path.join(REPO, "cikti/tam/harita_ilce_ozet.csv"), index=False, float_format="%.3f")
print("sınıf dağılımı (ilçe):", pd.cut(P.pay, [-0.001, 0, .10, .25, .5, 1]).value_counts().sort_index().to_dict()); print("yazıldı:", out + ".png/.pdf")
