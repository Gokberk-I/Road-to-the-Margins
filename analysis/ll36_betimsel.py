"""ll36 — betimsel/denge tablosu (örneklem A) + il listesi. Kullanım: LL_ORNEKLEM=A PYTHONPATH=/tmp/pylib python3 ll36_betimsel.py <repo> > A/ll36_betimsel_A.txt"""
import sys, os
import numpy as np, pandas as pd
REPO = os.path.abspath(sys.argv[1]); sys.path.insert(0, os.path.join(REPO, "analysis"))
from ll_ortak import *
d = yukle(REPO); d["il"] = d.ilce_key.str.split("|").str[0]
print("chp11 aralığı", d.chp11.min(), d.chp11.max(), "| gec11", d.gec11.min(), d.gec11.max())
d["chp_sh"] = d.chp11  # zaten yüzde (0-100)
d["lpop100"] = 100 * d.log_pop
d["dk"] = d.duration_s / 60; d["gainpk"] = d.elev_gain_m / d.km
rows = [("Population, 2024 (median)", "pop", "med"), ("Travel time to district centre (min)", "dk", "mean"), ("Route length (km)", "km", "mean"), ("Straight-line distance (km)", "gc_km", "mean"),
        ("Circuity (route / straight line)", "circuity", "mean"), ("Elevation gain (m per km)", "gainpk", "mean"), ("Steepest grade (%)", "max_grade_pct", "mean"), ("Turning (degrees per km)", "turn_deg_per_km", "mean"),
        ("Village elevation (m)", "village_elev_m", "mean"), ("Terrain slope at village (deg)", "dem_slope", "mean"), ("CHP vote share, 2011 (%)", "chp_sh", "mean")]
print("\n=== betimsel (örneklem A) | Alevi | karşılaştırma | ilçe içi fark (SE) | N ===")
for lab, c, how in rows:
    D = d.dropna(subset=[c]); a = D[D.alevi == 1][c]; k = D[D.alevi == 0][c]
    va, vk = (a.median(), k.median()) if how == "med" else (a.mean(), k.mean())
    b, V = feV(D, ["alevi"], "lpop100" if c == "pop" else c); print(f"  {lab:40s} | {va:9.2f} | {vk:9.2f} | {b[0]:+8.2f} ({np.sqrt(V[0,0]):.2f}) | {len(D)}")
print("\nil listesi (34):", ", ".join(sorted(d.il.unique())))
print("il başına Alevi köy:", d.groupby("il").alevi.sum().astype(int).sort_values(ascending=False).to_dict())
