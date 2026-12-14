"""ll34 — fark ilçe bileşimine göre değişiyor mu; daha ince mekânsal sabit etki (ilçe x ızgara hücresi).
1. İlçedeki Alevi köy payının (örneklem A) üçte birlikleri: Alevi x üçte birlik; ilçe FE. Süre (log x100, 34 il) ve asfalt (en yakın 5 km, 4 il).
2. İlçe x 10/15/20 km ızgara hücresi FE (aynı ilçe ve aynı hücredeki köyler kıyaslanır).
Kullanım: LL_ORNEKLEM=A PYTHONPATH=/tmp/pylib python3 ll34_ilce_bilesimi.py <repo> > A/ll34_ilce_bilesimi_A.txt"""
import sys, os, math
import numpy as np, pandas as pd
REPO = os.path.abspath(sys.argv[1]); sys.path.insert(0, os.path.join(REPO, "analysis"))
from ll_ortak import *
d = yukle(REPO); d["il"] = d.ilce_key.str.split("|").str[0]
R = pd.read_csv(os.path.join(REPO, "cikti/tam/koy_asfalt_rota_4il.csv"), dtype={"koy_id": str})[["koy_id", "pct5_100", "pct_100"]]; d = d.merge(R, on="koy_id", how="left")
d["y_t"] = 100 * d.ly
def n(D): return f"[N={len(D)}, Alevi={int(D.alevi.sum())}, ilçe={D.ilce_key.nunique()}]"
def s(b, V, i=0): se = float(np.sqrt(V[i, i])); return f"{b[i]:+.2f} (SE {se:.2f}, p={pz(b[i], se):.3f})"
def tert(D):
    sh = D.groupby("ilce_key").alevi.mean(); both = sh[(sh > 0) & (sh < 1)]; q = both.quantile([1/3, 2/3]).values
    t = pd.cut(sh, [-0.01, q[0], q[1], 1.01], labels=[1, 2, 3]).astype(float); return D.ilce_key.map(t), both, q
print("=== 1. ilçedeki Alevi köy payının üçte birlikleri (iki gruplu ilçeler üzerinden kesim) ===")
for lab, y, D0 in [("süre (log x100), 34 il", "y_t", d), ("asfalt, en yakın 5 km (puan), 4 il", "pct5_100", d.dropna(subset=["pct5_100"]))]:
    D = D0.copy(); D["T"], both, q = tert(D); D = D[D.ilce_key.isin(both.index)].copy()
    for k in (1, 2, 3): D[f"a{k}"] = D.alevi * (D["T"] == k)
    b, V = feV(D, ["a1", "a2", "a3"] + LL, y)
    print(f"\n  {lab} {n(D)} | kesim noktaları Alevi payı {q[0]:.2f} / {q[1]:.2f}")
    for k in (1, 2, 3):
        x = D[D["T"] == k]; print(f"    üçte birlik {k}: ilçe {x.ilce_key.nunique():3d}, Alevi {int(x.alevi.sum()):4d}, diğer {int((1-x.alevi).sum()):4d}, ilçe Alevi payı ort. {x.groupby('ilce_key').alevi.mean().mean():.2f} | Alevi {s(b, V, k-1)}")
    c1, se1, p1 = fark(b, V, 2, 0, 1); print(f"    üst - alt: {c1:+.2f} (SE {se1:.2f}, p={p1:.3f})")
    D["shc"] = D.alevi * (D.ilce_key.map(D.groupby("ilce_key").alevi.mean()) - 0.5)
    b2, V2 = feV(D, ["alevi", "shc"] + LL, y); print(f"    sürekli: Alevi (pay=0.5'te) {s(b2, V2, 0)} | Alevi x (ilçe Alevi payı - 0.5) {s(b2, V2, 1)}")
print("\n=== 2. ilçe x ızgara hücresi sabit etkisi ===")
for lab, y, D0 in [("süre (log x100), 34 il", "y_t", d), ("asfalt, en yakın 5 km (puan), 4 il", "pct5_100", d.dropna(subset=["pct5_100"]))]:
    b, V = feV(D0, ["alevi"] + LL, y); print(f"\n  {lab}: ilçe FE {n(D0)}: {s(b, V)}")
    for c in (20, 15, 10):
        D = D0.copy(); kx = 111.32 * np.cos(np.radians(39.5)); D["cell"] = D.ilce_key + "#" + (np.floor(D.lon * kx / c)).astype(int).astype(str) + "_" + (np.floor(D.lat * 110.574 / c)).astype(int).astype(str)
        mix = D.groupby("cell").alevi.agg(["min", "max"]); keep = mix[(mix["min"] == 0) & (mix["max"] == 1)].index; DD = D[D.cell.isin(keep)]
        b, V = feV(DD, ["alevi"] + LL, y, cl="ilce_key", fe="cell"); print(f"    ilçe x {c:2d} km hücre FE (iki gruplu hücreler {len(keep)}) {n(DD)}: {s(b, V)}")
