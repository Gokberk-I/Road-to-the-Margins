#!/usr/bin/env python3
"""ll45a_arazi47.py — 47 karşılaştırma köyünün site arazisi (2026-11-23).
Sorun: bu 47 köyün rotası (Google) önceki geokodlama turunun koordinatlarıyla alınmış (control_reuse_coords_stratumA.csv);
scripts/scope/dem_terrain_srtm_tiles.py yalnız koyler_control_stratumA.csv + koyler_treatment_relaxed.csv okuduğu için
bu köyler koy_terrain_panel_srtm.csv'ye girmemiş ve SITE eksikliğiyle örneklemden düşmüştü. Koordinatlar rota başlangıç
noktasıyla örtüşüyor (medyan 0.01 km, en çok 0.12 km).
Yapılan: aynı algoritmayla (dem_terrain_srtm_tiles.py'den birebir) 47 köyün arazisi hesaplanır; eski dosya
koy_terrain_panel_srtm_pre47.csv olarak saklanır, koy_terrain_panel_srtm.csv'ye 47 satır eklenir (mevcut satırlar değişmez).
SONUÇ (aynı gün): koordinat kazanınca 47 köyün 46'sının listeli bir Alevi köyüyle AYNI noktada olduğu görüldü (koordinat ve rota
listeli köyden devralınmış). Bunlar 100 m kuralıyla çıkar (16b'ye panel düzeyinde eklendi); yalnız 1 köy (Yozgat, en yakın listeli köye 4.7 km)
karşılaştırma köyü olarak girer. A örneklemi 7.478 -> 7.479 (karşılaştırma 5.674 -> 5.675). Yeniden koşulan çıktılar: A47/.
Kullanım: PYTHONPATH=/tmp/pylib python3 ll45a_arazi47.py <repo> <srtm_dizini>"""
import os, sys, gzip, math, subprocess, shutil
import numpy as np, pandas as pd
REPO, TD = os.path.abspath(sys.argv[1]), sys.argv[2]; AT = os.path.join(REPO, "scripts/outcome/access_time"); os.makedirs(TD, exist_ok=True)
TF = os.path.join(REPO, "cikti/tam/koy_terrain_panel_srtm.csv"); BK = os.path.join(REPO, "cikti/tam/koy_terrain_panel_srtm_pre47.csv")
T0 = pd.read_csv(BK if os.path.exists(BK) else TF); T0["koy_id"] = T0.koy_id.astype(str)
if not os.path.exists(BK): shutil.copyfile(TF, BK)
pan = pd.read_parquet(os.path.join(AT, "allvillage_stratumA_panel.parquet"))[["koy_id"]]; pan["koy_id"] = pan.koy_id.astype(str)
r = pd.read_csv(os.path.join(AT, "control_reuse_coords_stratumA.csv"), dtype=str)[["ctrl_koy_id", "koy_lat", "koy_lon"]].rename(columns={"ctrl_koy_id": "koy_id"})
v = pan[~pan.koy_id.isin(T0.koy_id)].merge(r, on="koy_id", how="inner").drop_duplicates("koy_id"); v["koy_lat"] = v.koy_lat.astype(float); v["koy_lon"] = v.koy_lon.astype(float)
print("panelde olup arazi dosyasında olmayan, yeniden kullanılan koordinatı olan köy:", len(v), "| panelde arazisi olmayan toplam:", int((~pan.koy_id.isin(T0.koy_id)).sum()))
v["tla"] = np.floor(v.koy_lat).astype(int); v["tlo"] = np.floor(v.koy_lon).astype(int)
def tname(la, lo): return f"N{la:02d}E{lo:03d}"
for t in sorted(set(zip(v.tla, v.tlo))):
    n = tname(*t); p = os.path.join(TD, n + ".hgt.gz")
    if not (os.path.exists(p) and os.path.getsize(p) > 1000):
        subprocess.run(["curl", "-sS", "-m", "180", "--retry", "2", "-f", "-o", p, f"https://elevation-tiles-prod.s3.amazonaws.com/skadi/N{t[0]:02d}/{n}.hgt.gz"])
    print("  karo", n, "var" if os.path.exists(p) and os.path.getsize(p) > 1000 else "YOK")
out = []; W1 = 16; W2 = 33
for (la, lo), g in v.groupby(["tla", "tlo"]):
    p = os.path.join(TD, tname(la, lo) + ".hgt.gz")
    if not os.path.exists(p): continue
    z = np.frombuffer(gzip.open(p).read(), dtype=">i2").reshape(3601, 3601).astype(np.float32); z[z < -1000] = np.nan
    dy = 30.87
    for r_ in g.itertuples():
        i = int(round((la + 1 - r_.koy_lat) * 3600)); j = int(round((r_.koy_lon - lo) * 3600))
        i = min(max(i, 1), 3599); j = min(max(j, 1), 3599); dx = 30.87 * math.cos(math.radians(r_.koy_lat))
        w = z[i-1:i+2, j-1:j+2]
        gx = (z[i, j+1] - z[i, j-1]) / (2 * dx); gy = (z[i-1, j] - z[i+1, j]) / (2 * dy)
        i0, i1, j0, j1 = max(i-W1, 1), min(i+W1+1, 3600), max(j-W1, 1), min(j+W1+1, 3600)
        blk = z[i0-1:i1+1, j0-1:j1+1]
        bx = (blk[1:-1, 2:] - blk[1:-1, :-2]) / (2 * dx); by = (blk[:-2, 1:-1] - blk[2:, 1:-1]) / (2 * dy)
        sl500 = float(np.nanmean(np.degrees(np.arctan(np.hypot(bx, by)))))
        k0, k1, l0, l1 = max(i-W2, 0), min(i+W2+1, 3601), max(j-W2, 0), min(j+W2+1, 3601); big = z[k0:k1, l0:l1]
        out.append(dict(koy_id=r_.koy_id, dem_elev=float(z[i, j]), dem_slope=float(np.degrees(np.arctan(np.hypot(gx, gy)))), dem_tri=float(np.nanstd(w)),
                        slope_500m=sl500, relief_1km=float(np.nanmax(big) - np.nanmin(big)), tpi_1km=float(z[i, j] - np.nanmean(big)),
                        valley_depth_1km=float(z[i, j] - np.nanmin(big))))
N = pd.DataFrame(out); print("hesaplanan:", len(N), "eksik değer:", int(N.isna().sum().sum()))
print(N.describe().T[["mean", "min", "max"]].round(1).to_string())
pd.concat([T0, N], ignore_index=True).to_csv(TF, index=False); print("yazıldı", TF, len(T0) + len(N), "satır (önce", len(T0), ")")
