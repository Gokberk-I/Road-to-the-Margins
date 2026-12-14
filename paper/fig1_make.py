"""Şekil 1: ilçe merkezinde nokta, boyut = ilçedeki teyitli Alevi köyü sayısı (make_fig1_district_tekrenk.py tasarımı).
Değişiklik: dört envanter ili (Tokat, Sivas, Erzincan, Amasya) kalın sınırla; enlem/boylam eksenleri yok.
Girdi: fig1_ilce_sayilari.csv (yalnız ilçe toplamı ve ilçe merkezi), tr_cities_utf8.geojson. Köy konumu kullanılmaz."""
import json, numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
plt.rcParams.update({"font.family": "serif", "font.serif": ["Latin Modern Roman", "DejaVu Serif"], "font.size": 11, "legend.fontsize": 9})
d = pd.read_csv("fig1_ilce_sayilari.csv"); INV = {"Tokat", "Sivas", "Erzincan", "Amasya"}; C = "#2b6f8f"; INK = "#222222"
fig, ax = plt.subplots(figsize=(9.2, 4.5))
for f in json.load(open("tr_cities_utf8.geojson"))["features"]:
    g = f["geometry"]; polys = g["coordinates"] if g["type"] == "MultiPolygon" else [g["coordinates"]]; inv = f["properties"]["name"] in INV
    for poly in polys:
        for ring in poly:
            a = np.array(ring); ax.plot(a[:, 0], a[:, 1], color=INK if inv else "#b7bcc1", lw=1.3 if inv else 0.45, zorder=3 if inv else 0, solid_joinstyle="round")
def sz(n): return 12 + 9 * np.sqrt(n)
ax.scatter(d.ilce_lon, d.ilce_lat, s=sz(d.n.values), c=C, alpha=.70, lw=.4, edgecolor="white", zorder=2)
ax.set_xlim(25.5, 45.2); ax.set_ylim(35.6, 42.3); ax.set_aspect(1.25); ax.axis("off")
leg = [Line2D([0], [0], marker="o", color="w", mfc=C, alpha=.70, mec="white", ms=np.sqrt(sz(k)), label=f"{k} villages") for k in [5, 20, 50]]
leg += [Line2D([0], [0], color=INK, lw=1.3, label="Road inventory provinces")]
ax.legend(handles=leg, loc="lower right", fontsize=9, framealpha=.92, title="Alevi villages in district", title_fontsize=9, labelspacing=1.2, borderpad=0.9)
fig.tight_layout(); fig.savefig("figs/fig1_district_map.pdf", bbox_inches="tight"); fig.savefig("figs/fig1_district_map_v2.png", dpi=175, bbox_inches="tight")
print(len(d), int(d.n.sum()))
