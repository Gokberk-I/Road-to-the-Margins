"""ll50 — Alevi köyleri içinde fark CHP payıyla değişiyor mu (grup mu, oy yoğunluğu mu).
Kullanım: LL_ORNEKLEM=A MPLCONFIGDIR=/tmp/mpl PYTHONPATH=/tmp/pylib python3 ll50_alevi_ici_chp.py <repo> > A/ll50_alevi_ici_chp_A.txt"""
import sys, numpy as np, pandas as pd
sys.path.insert(0, '.')
from ll_ortak import *
d = yukle(sys.argv[1]); d["y"] = 100 * d.ly
D = d.dropna(subset=["chp11"]).copy().reset_index(drop=True)
mix = [c for c in D.columns if "mix" in c.lower() or "karma" in c.lower()]; print("karma sütunları:", mix)
B = [(0, 30), (30, 50), (50, 70), (70, 80), (80, 90), (90, 101)]
cs = []
for lo, hi in B:
    c = f"a{lo}"; D[c] = ((D.alevi == 1) & (D.chp11 >= lo) & (D.chp11 < hi)).astype(float); cs.append(c)
b, V = feV(D, cs + LL, "y")
print(f"N={len(D)} | referans: tüm Alevi olmayan köyler ({int((D.alevi==0).sum())})")
for i, (lo, hi) in enumerate(B):
    m = D[cs[i]] == 1; se = float(np.sqrt(V[i, i])); print(f"Alevi, CHP {lo}-{min(hi,100)}: {int(m.sum())} köy | {b[i]:+.2f} (SE {se:.2f}, p={pz(b[i], se):.3f})")
c, se, p = fark(b, V, 5, 2, k=1); print(f"90+ eksi 50-70: {c:+.2f} (SE {se:.2f}, p={p:.3f})")
c, se, p = fark(b, V, 5, 4, k=1); print(f"90+ eksi 80-90: {c:+.2f} (SE {se:.2f}, p={p:.3f})")
A = D[D.alevi == 1].copy()
for lo in (0, 50):
    X = A[A.chp11 >= lo].copy().reset_index(drop=True); X["chp10"] = X.chp11 / 10
    b2, V2 = feV(X, ["chp10"] + LL, "y"); print(f"yalnız Alevi köyleri, CHP>={lo} (N={len(X)}, {X.ilce_key.nunique()} ilçe): CHP +10 puan başına {b2[0]:+.2f} (SE {np.sqrt(V2[0,0]):.2f}, p={pz(b2[0], np.sqrt(V2[0,0])):.3f})")
# --- aynı oy bandında iki grup: CHP 50-70 (ortak desteğin olduğu en yüksek band)
print("\n== Aynı CHP bandında Alevi ve Alevi olmayan (referans: Alevi olmayan, CHP<30) ==")
BB = [(30, 50), (50, 70)]; cols = []
for lo, hi in BB:
    for g, lab in [(1, "A"), (0, "N")]:
        c = f"{lab}{lo}"; D[c] = ((D.alevi == g) & (D.chp11 >= lo) & (D.chp11 < hi)).astype(float); cols.append(c)
D["A70"] = ((D.alevi == 1) & (D.chp11 >= 70)).astype(float); D["N70"] = ((D.alevi == 0) & (D.chp11 >= 70)).astype(float); D["A0"] = ((D.alevi == 1) & (D.chp11 < 30)).astype(float)
allc = ["A0"] + cols + ["A70", "N70"]
b, V = feV(D, allc + LL, "y")
for i, c in enumerate(allc): print(f"{c}: {int(D[c].sum())} köy | {b[i]:+.2f} (SE {np.sqrt(V[i,i]):.2f})")
for lo in (30, 50):
    i, j = allc.index(f"A{lo}"), allc.index(f"N{lo}"); c, se, p = fark(b, V, i, j, k=1); print(f"band {lo}-{lo+20}: Alevi − Alevi olmayan {c:+.2f} (SE {se:.2f}, p={p:.3f})")
# doğrudan: yalnız 50-70 bandındaki köyler, kontroller tam örneklemden, ilçe FE
b0, _ = feV(D, allc + LL, "y"); D["r"] = D.y - D[LL].values @ b0[len(allc):]
U = D[(D.chp11 >= 50) & (D.chp11 < 70)]; g = U.groupby("ilce_key").alevi.agg(["min", "max"]); ids = g[(g["min"] == 0) & (g["max"] == 1)].index
U = U[U.ilce_key.isin(ids)].reset_index(drop=True)
b, V = feV(U, ["alevi"], "r"); print(f"doğrudan, yalnız CHP 50-70 köyler, iki grubun olduğu {len(ids)} ilçe (N={len(U)}, Alevi {int(U.alevi.sum())}): {b[0]:+.2f} (SE {np.sqrt(V[0,0]):.2f})")
