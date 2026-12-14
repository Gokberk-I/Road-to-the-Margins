"""ll49 — 61 ilçede dolaylı (+1,87) ile doğrudan (+0,70) CHP karşılaştırması neden farklı: kontrol katsayıları mı, örneklem/ağırlık mı.
Kullanım: LL_ORNEKLEM=A MPLCONFIGDIR=/tmp/mpl PYTHONPATH=/tmp/pylib python3 ll49_dolayli_dogrudan.py <repo> > A/ll49_dolayli_dogrudan_A.txt"""
import sys, numpy as np, pandas as pd
sys.path.insert(0, '.')
from ll_ortak import *
d = yukle(sys.argv[1]); d["y"] = 100 * d.ly
D = d.dropna(subset=["chp11"]).copy().reset_index(drop=True)
D["c30"] = ((D.alevi == 0) & (D.chp11 >= 30)).astype(float); D["hi"] = (D.chp11 >= 30).astype(int)
H = D[D.hi == 1]; g = H.groupby("ilce_key").alevi.agg(["min", "max"]); ids = g[(g["min"] == 0) & (g["max"] == 1)].index
b0, _ = feV(D, ["alevi", "c30"] + LL, "y"); D["r"] = D.y - D[LL].values @ b0[2:]      # kontroller tam örneklemden (159 ilçe)
S = D[D.ilce_key.isin(ids)].reset_index(drop=True)
def rep(lab, b, V, i=0, j=None):
    if j is None: print(f"{lab}: {b[i]:+.2f} (SE {np.sqrt(V[i,i]):.2f})")
    else: c, se, p = fark(b, V, i, j, k=1); print(f"{lab}: fark {c:+.2f} (SE {se:.2f})")
print(f"61 ilçe | köy {len(S)} | Alevi {int(S.alevi.sum())} (CHP>=30: {int((S.alevi*S.hi).sum())}) | CHP>=30 Alevi olmayan {int(S.c30.sum())} | düşük-CHP Alevi olmayan {int(((S.alevi==0)&(S.hi==0)).sum())}")
print("\n== Adım adım ==")
b, V = feV(S, ["alevi", "c30"] + LL, "y"); rep("1 dolaylı, kontroller 61 ilçeden", b, V, 0, 1)
b, V = feV(S, ["alevi", "c30"], "r"); rep("2 dolaylı, kontroller 159 ilçeden", b, V, 0, 1)
T = S[(S.alevi == 0) | (S.hi == 1)].reset_index(drop=True); b, V = feV(T, ["alevi", "c30"], "r"); rep("3 dolaylı, düşük-CHP Alevi köyleri çıkınca", b, V, 0, 1)
U = S[S.hi == 1].reset_index(drop=True); b, V = feV(U, ["alevi"], "r"); rep("4 doğrudan (düşük-CHP karşılaştırma köyleri de çıkınca), kontroller 159 ilçeden", b, V)
b, V = feV(U, ["alevi"] + LL, "y"); rep("5 doğrudan, kontroller yalnız bu köylerden", b, V)
# ilçe ilçe: aynı artıklarla ilçe içi farklar ve ağırlıklar
rows = []
for k, G_ in S.groupby("ilce_key"):
    a = G_[(G_.alevi == 1) & (G_.hi == 1)].r; n = G_[G_.c30 == 1].r; l = G_[(G_.alevi == 0) & (G_.hi == 0)].r
    rows.append(dict(ilce=k, il=k.split("|")[0], nA=len(a), nN=len(n), nL=len(l), dAN=a.mean() - n.mean(), dAL=(a.mean() - l.mean()) if len(l) else np.nan, dNL=(n.mean() - l.mean()) if len(l) else np.nan))
R = pd.DataFrame(rows); R["w_dir"] = R.nA * R.nN / (R.nA + R.nN)
wa = lambda x, w: np.average(x, weights=w)
print("\n== İlçe içi ortalama farklar (aynı artıklar), farklı ağırlıklarla ==")
print(f"Alevi − CHP'li Alevi olmayan: doğrudan ağırlık {wa(R.dAN, R.w_dir):+.2f} | Alevi sayısı ağırlığı {wa(R.dAN, R.nA):+.2f} | eşit {R.dAN.mean():+.2f}")
r2 = R.dropna(subset=["dAL"])
print(f"Alevi − düşük-CHP: Alevi sayısı ağırlığı {wa(r2.dAL, r2.nA):+.2f} | doğrudan ağırlık {wa(r2.dAL, r2.w_dir):+.2f}")
print(f"CHP'li Alevi olmayan − düşük-CHP: CHP'li sayısı ağırlığı {wa(r2.dNL, r2.nN):+.2f} | doğrudan ağırlık {wa(r2.dNL, r2.w_dir):+.2f}")
R["agirlik_payi"] = R.w_dir / R.w_dir.sum()
print("\n== Doğrudan karşılaştırmada ağırlığın il dağılımı (ilk 10) ==")
print(R.groupby("il").agg(ilce=("ilce", "size"), nA=("nA", "sum"), nN=("nN", "sum"), pay=("agirlik_payi", "sum")).sort_values("pay", ascending=False).head(10).round(2).to_string())
top = R.sort_values("w_dir", ascending=False)
print("\nağırlıkça en büyük 10 ilçe:\n" + top.head(10)[["ilce", "nA", "nN", "nL", "dAN", "dAL", "dNL", "agirlik_payi"]].round(2).to_string(index=False))
# ilçe bootstrap'ı (ilçe içi farklar ilçe olarak yeniden örneklenir)
rng = np.random.default_rng(20261130); B = 2000; out = {"dir": [], "nA": []}
for _ in range(B):
    s = R.sample(len(R), replace=True, random_state=rng.integers(1e9))
    out["dir"].append(wa(s.dAN, s.w_dir)); out["nA"].append(wa(s.dAN, s.nA))
print("\n== Bootstrap (ilçe, 2000) ==")
for k, lab in [("dir", "doğrudan ağırlık"), ("nA", "Alevi sayısı ağırlığı")]:
    x = np.array(out[k]); print(f"Alevi − CHP'li Alevi olmayan, {lab}: SE {x.std():.2f}, %95 [{np.percentile(x, 2.5):+.2f}, {np.percentile(x, 97.5):+.2f}]")
