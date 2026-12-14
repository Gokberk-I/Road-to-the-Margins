"""ll37 — yüzey tahminleri için wild cluster bootstrap (WCR, Webb 6 noktalı ağırlık, B=9999, ilçe kümesi) + il kümeli gösterim.
Kullanım: LL_ORNEKLEM=A PYTHONPATH=/tmp/pylib python3 ll37_yuzey_wild.py <repo> > A/ll37_yuzey_wild_A.txt"""
import sys, os
import numpy as np, pandas as pd
REPO = os.path.abspath(sys.argv[1]); sys.path.insert(0, os.path.join(REPO, "analysis"))
from ll_ortak import *
d = yukle(REPO); d["il"] = d.ilce_key.str.split("|").str[0]
R = pd.read_csv(os.path.join(REPO, "cikti/tam/koy_asfalt_rota_4il.csv"), dtype={"koy_id": str})[["koy_id", "pct_100", "pct5_100"]]
S = pd.read_csv(os.path.join(REPO, "cikti/tam/koy_yuzey_sinif_rota_4il.csv"), dtype={"koy_id": str})[["koy_id", "mod5", "mod"]]
T = pd.read_csv(os.path.join(REPO, "cikti/tam/koy_yol_talebi.csv"), dtype={"koy_id": str})[["koy_id", "n5", "pop5"]]
d = d.merge(R, on="koy_id", how="left").merge(S, on="koy_id", how="left").merge(T, on="koy_id", how="left"); d["ln5"] = np.log(d.n5); d["lpop5"] = np.log(d.pop5.clip(lower=1))
W6 = np.array([-np.sqrt(1.5), -1, -np.sqrt(0.5), np.sqrt(0.5), 1, np.sqrt(1.5)]); rng = np.random.default_rng(20261119)
def dm(D, c, g): return (D[c] - D.groupby(g)[c].transform("mean")).values
def wild(D, cols, y, B=9999, cl="ilce_key"):
    D = D.reset_index(drop=True); X = np.column_stack([dm(D, c, "ilce_key") for c in cols]); Y = dm(D, y, "ilce_key"); g = pd.factorize(D[cl])[0]; G = g.max() + 1; N, K = X.shape
    A = np.linalg.pinv(X.T @ X); c = (G / (G - 1)) * ((N - 1) / (N - K))
    def tstat(Yv):
        b = A @ X.T @ Yv; u = Yv - X @ b; sc = np.zeros((G, K)); np.add.at(sc, g, X * u[:, None]); V = c * A @ (sc.T @ sc) @ A; return b[0], b[0] / np.sqrt(V[0, 0]), np.sqrt(V[0, 0])
    b0, t0, se0 = tstat(Y); Xr = X[:, 1:]; br = np.linalg.lstsq(Xr, Y, rcond=None)[0]; fr = Xr @ br; ur = Y - fr
    ts = np.empty(B)
    for i in range(B): w = W6[rng.integers(0, 6, G)][g]; ts[i] = tstat(fr + ur * w)[1]
    return b0, se0, t0, float((np.abs(ts) >= abs(t0)).mean()), G
for lab, y, ek in [("rota tamamı", "pct_100", []), ("köye en yakın 5 km", "pct5_100", []), ("en yakın 5 km + yol kullanıcıları", "pct5_100", ["lpop5", "ln5"]), ("en yakın 5 km, BSK/beton payı", "mod5", [])]:
    D = d.dropna(subset=[y] + ek + (["log_pop"] if ek else []))
    b, se, t, p, G = wild(D, ["alevi"] + ek + LL, y); bp, Vp = feV(D, ["alevi"] + ek + LL, y, cl="il")
    print(f"  {lab:36s} N={len(D)} Alevi={int(D.alevi.sum())} ilçe={G}: {b:+.2f} (ilçe kümeli SE {se:.2f}, t={t:.2f}) | wild cluster bootstrap p={p:.4f} | il kümeli SE {np.sqrt(Vp[0,0]):.2f} (4 küme, yalnız gösterim)")
