"""ll48 — Benzer CHP payındaki Alevi ve Alevi olmayan köyler (ortak destek + oy sabitken Alevi farkı).
Kullanım: LL_ORNEKLEM=A MPLCONFIGDIR=/tmp/mpl PYTHONPATH=/tmp/pylib python3 ll48_chp_ortak_destek.py <repo> > A/ll48_chp_ortak_destek_A.txt"""
import sys, numpy as np, pandas as pd
sys.path.insert(0, '.')
from ll_ortak import *
d = yukle(sys.argv[1]); d["y"] = 100 * d.ly
D = d.dropna(subset=["chp11"]).copy().reset_index(drop=True)
E = list(range(0, 100, 10)) + [100.01]
D["bin"] = pd.cut(D.chp11, E, right=False, labels=[f"{a}-{a+10}" for a in range(0, 100, 10)])
print(f"N={len(D)} | Alevi {int(D.alevi.sum())} | ilçe {D.ilce_key.nunique()}")
t = pd.crosstab(D.bin, D.alevi).rename(columns={0: "AleviDegil", 1: "Alevi"}); print("\n== ortak destek: CHP 2011 dilimi x grup ==\n" + t.to_string())
def bins(X, lo):
    cs = []
    for a in range(lo, 100, 10):
        if a == lo: continue
        c = f"b{a}"; X[c] = (X.chp11 >= a).astype(float) * (X.chp11 < a + 10).astype(float); cs.append(c)
    return cs
def run(X, lab, lo):
    X = X.copy().reset_index(drop=True); cs = bins(X, lo)
    both = X.groupby("ilce_key").alevi.agg(["min", "max"]); nb = int(((both["min"] == 0) & (both["max"] == 1)).sum())
    b, V = feV(X, ["alevi"] + cs + LL, "y"); se = float(np.sqrt(V[0, 0]))
    print(f"{lab}: N={len(X)} (Alevi {int(X.alevi.sum())}, Alevi olmayan {int((X.alevi==0).sum())}), iki grubun olduğu ilçe {nb} | Alevi {b[0]:+.2f} (SE {se:.2f}, p={pz(b[0], se):.3f})")
print("\n== Alevi farkı, CHP payı 10 puanlık dilim kuklalarıyla sabit (dilimler iki grupta ortak) ==")
b, V = feV(D, ["alevi"] + LL, "y"); print(f"oy kontrolsüz (aynı örneklem): Alevi {b[0]:+.2f} (SE {np.sqrt(V[0,0]):.2f})")
run(D, "tüm köyler, CHP dilimleri sabit", 0)
run(D[D.chp11 >= 30], "CHP >= 30", 30)
run(D[D.chp11 >= 50], "CHP >= 50", 50)
run(D[D.chp11 >= 70], "CHP >= 70", 70)
# doğrusal CHP kontrolü + alevi
D["chp10"] = D.chp11 / 10; b, V = feV(D, ["alevi", "chp10"] + LL, "y"); print(f"doğrusal CHP kontrolü: Alevi {b[0]:+.2f} (SE {np.sqrt(V[0,0]):.2f}) | CHP/10 {b[1]:+.2f} (SE {np.sqrt(V[1,1]):.2f})")
# --- doğrudan ve dolaylı karşılaştırma: CHP>=30 Alevi olmayan köy bulunan 61 ilçe
print("\n== 61 ilçe (CHP>=30 köyler arasında iki grup da var) ==")
D["c30"] = ((D.alevi == 0) & (D.chp11 >= 30)).astype(float)
H = D[D.chp11 >= 30]; g = H.groupby("ilce_key").alevi.agg(["min", "max"]); ids = g[(g["min"] == 0) & (g["max"] == 1)].index
S = D[D.ilce_key.isin(ids)].reset_index(drop=True)
b, V = feV(S, ["alevi", "c30"] + LL, "y"); c, se, p = fark(b, V, 0, 1, k=1)
print(f"dolaylı (her grup ilçenin düşük-CHP köylerine göre): N={len(S)} | Alevi {b[0]:+.2f} (SE {np.sqrt(V[0,0]):.2f}) | CHP'li Alevi olmayan {b[1]:+.2f} (SE {np.sqrt(V[1,1]):.2f}) | fark {c:+.2f} (SE {se:.2f}, p={p:.3f})")
b0, _ = feV(D, ["alevi", "c30"] + LL, "y")
S2 = S[S.chp11 >= 30].copy(); S2["r"] = S2.y - S2[LL].values @ b0[2:]
b, V = feV(S2, ["alevi"], "r"); print(f"doğrudan (yalnız CHP>=30 köyler, kontrol katsayıları tam örneklemden): N={len(S2)} | Alevi {b[0]:+.2f} (SE {np.sqrt(V[0,0]):.2f})")
