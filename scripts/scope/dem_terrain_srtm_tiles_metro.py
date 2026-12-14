#!/usr/bin/env python3
"""Köy sitesi arazisi — METRO (Stratum B) paneli için. dem_terrain_srtm_tiles.py ile AYNI hesap (SRTM 1-arcsec, AWS 'skadi'):
yükseklik, eğim (derece), TRI = 3x3 std; + 500 m eğim, 1 km relief/TPI/vadi derinliği. Tek fark girdi: stratumB paneli +
koordinatlar (stratumB_control_fetch.csv, stratumB_treated.csv).
Run: python3 dem_terrain_srtm_tiles_metro.py /path/to/repo /path/to/tiles_dir /path/to/out.csv [indirme_bütçesi_sn]
Yeniden başlatılabilir: inen karolar tiles_dir'de kalır; bütçe dolarsa çıkar, tekrar çalıştırınca kaldığı yerden sürer."""
import os, sys, gzip, math, subprocess, time
import numpy as np, pandas as pd
from concurrent.futures import ThreadPoolExecutor
REPO, TD, OUT = sys.argv[1], sys.argv[2], sys.argv[3]; BUDGET = float(sys.argv[4]) if len(sys.argv) > 4 else 1e9; T0 = time.time()
AT = os.path.join(REPO, "scripts/outcome/access_time"); os.makedirs(TD, exist_ok=True)
co = pd.concat([pd.read_csv(os.path.join(AT, "stratumB_control_fetch.csv")), pd.read_csv(os.path.join(AT, "stratumB_treated.csv"))], ignore_index=True)
co = co[["koy_id", "koy_lat", "koy_lon"]].drop_duplicates("koy_id").dropna()
pan = pd.read_parquet(os.path.join(AT, "stratumB_panel.parquet"))[["koy_id"]]
v = pan.merge(co, on="koy_id", how="inner"); print("metro panel villages with coordinates:", len(v), "of", len(pan))
v["tla"] = np.floor(v.koy_lat).astype(int); v["tlo"] = np.floor(v.koy_lon).astype(int)
tiles = sorted(set(zip(v.tla, v.tlo))); print("tiles needed:", len(tiles))
def tname(la, lo): return f"N{la:02d}E{lo:03d}"
def have(t):
    p = os.path.join(TD, tname(*t) + ".hgt.gz"); return os.path.exists(p) and os.path.getsize(p) > 1000
def fetch(t):
    n = tname(*t); p = os.path.join(TD, n + ".hgt.gz")
    if have(t): return n, True
    if time.time() - T0 > BUDGET: return n, None
    url = f"https://elevation-tiles-prod.s3.amazonaws.com/skadi/N{t[0]:02d}/{n}.hgt.gz"
    r = subprocess.run(["curl", "-sS", "-m", "120", "--retry", "2", "-f", "-o", p + ".part", url], capture_output=True)
    if r.returncode == 0 and os.path.exists(p + ".part") and os.path.getsize(p + ".part") > 1000:
        os.replace(p + ".part", p); return n, True
    return n, False
with ThreadPoolExecutor(8) as ex: res = list(ex.map(fetch, tiles))
bad = [n for n, ok in res if ok is False]; pend = [n for n, ok in res if ok is None]
print("have:", sum(ok is True for _, ok in res), "failed:", bad, "pending (budget):", len(pend))
if pend or bad: sys.exit(2)
out = []
W1 = 16      # ~500 m half-window (pixels)
W2 = 33      # ~1 km half-window
for (la, lo), g in v.groupby(["tla", "tlo"]):
    p = os.path.join(TD, tname(la, lo) + ".hgt.gz")
    if not os.path.exists(p): continue
    z = np.frombuffer(gzip.open(p).read(), dtype=">i2").reshape(3601, 3601).astype(np.float32); z[z < -1000] = np.nan
    dy = 30.87;
    for r in g.itertuples():
        i = int(round((la + 1 - r.koy_lat) * 3600)); j = int(round((r.koy_lon - lo) * 3600))
        i = min(max(i, 1), 3599); j = min(max(j, 1), 3599); dx = 30.87 * math.cos(math.radians(r.koy_lat))
        w = z[i-1:i+2, j-1:j+2]
        gx = (z[i, j+1] - z[i, j-1]) / (2 * dx); gy = (z[i-1, j] - z[i+1, j]) / (2 * dy)
        i0, i1, j0, j1 = max(i-W1, 1), min(i+W1+1, 3600), max(j-W1, 1), min(j+W1+1, 3600)
        blk = z[i0-1:i1+1, j0-1:j1+1]
        bx = (blk[1:-1, 2:] - blk[1:-1, :-2]) / (2 * dx); by = (blk[:-2, 1:-1] - blk[2:, 1:-1]) / (2 * dy)
        sl500 = float(np.nanmean(np.degrees(np.arctan(np.hypot(bx, by)))))
        k0, k1, l0, l1 = max(i-W2, 0), min(i+W2+1, 3601), max(j-W2, 0), min(j+W2+1, 3601); big = z[k0:k1, l0:l1]
        out.append(dict(koy_id=r.koy_id, dem_elev=float(z[i, j]), dem_slope=float(np.degrees(np.arctan(np.hypot(gx, gy)))), dem_tri=float(np.nanstd(w)),
                        slope_500m=sl500, relief_1km=float(np.nanmax(big) - np.nanmin(big)), tpi_1km=float(z[i, j] - np.nanmean(big)),
                        valley_depth_1km=float(z[i, j] - np.nanmin(big))))
T = pd.DataFrame(out); T.to_csv(OUT, index=False); print("written", OUT, len(T), "rows; missing values:", T.isna().sum().to_dict())
print(T.describe().T[["mean", "std", "min", "max"]].round(2))
