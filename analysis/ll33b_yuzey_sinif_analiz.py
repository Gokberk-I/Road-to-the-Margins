"""ll33b — ll33 sınıflarıyla ilçe içi Alevi farkı (LL kontrolleri, ilçe FE, ilçe kümeli SE). Kullanım: LL_ORNEKLEM=A PYTHONPATH=/tmp/pylib python3 ll33b_yuzey_sinif_analiz.py <repo> > A/ll33_yuzey_sinif_A.txt"""
import sys, os
import numpy as np, pandas as pd
REPO = os.path.abspath(sys.argv[1]); sys.path.insert(0, os.path.join(REPO, "analysis"))
from ll_ortak import *
d = yukle(REPO); S = pd.read_csv(os.path.join(REPO, "cikti/tam/koy_yuzey_sinif_rota_4il.csv"), dtype={"koy_id": str}); X = d.merge(S, on="koy_id", how="inner")
def n(D): return f"[N={len(D)}, Alevi={int(D.alevi.sum())}, ilçe={D.ilce_key.nunique()}]"
def s(b, V, i=0): se = float(np.sqrt(V[i, i])); return f"{b[i]:+.2f} (SE {se:.2f}, p={pz(b[i], se):.3f})"
for lab, Q0 in [("dört il", X), ("Sivas hariç (Sivas envanterinde BSK/beton yok denecek kadar az)", X[X.il != "SIVAS"])]:
    print(f"\n=== {lab} ===")
    for suf, w in [("5", "köye en yakın 5 km"), ("", "rota tamamı")]:
        for y, yl in [("unp", "kaplamasız %"), ("sathi", "sathi %"), ("mod", "BSK/beton %"), ("oth", "diğer kaplamalı %"), ("modpav", "kaplamalının BSK/beton payı %")]:
            Q = Q0.dropna(subset=[y + suf])
            if Q.ilce_key.nunique() < 4: continue
            b, V = feV(Q, ["alevi"] + LL, y + suf)
            print(f"  {w:20s} {yl:32s} {n(Q)}: Alevi {s(b, V)} | ham ort. Alevi {Q[Q.alevi==1][y+suf].mean():5.1f} / diğer {Q[Q.alevi==0][y+suf].mean():5.1f}")
print("\n=== il il, köye en yakın 5 km, BSK/beton % ===")
for il, Q in X.dropna(subset=["mod5"]).groupby("il"):
    if Q.ilce_key.nunique() < 4: print(f"  {il}: ilçe az"); continue
    b, V = feV(Q, ["alevi"] + LL, "mod5"); print(f"  {il:9s} {n(Q)}: {s(b, V)} | ham Alevi {Q[Q.alevi==1].mod5.mean():.1f} / diğer {Q[Q.alevi==0].mod5.mean():.1f}")
