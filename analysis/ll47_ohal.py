"""ll47 — dipnot 5: OHAL (285 sayılı KHK, 1987; bölge + mücavir iller) kapsamındaki örneklem illeri birlikte çıkarılınca Alevi farkı ve yüksek-BDP Alevi olmayan köyler. Etnisite etiketi kullanılmaz; il listesi hukuki tanımdan.
Kullanım: LL_ORNEKLEM=A PYTHONPATH=/tmp/pylib python3 ll47_ohal.py <repo>"""
import sys, numpy as np, pandas as pd
sys.path.insert(0, '.')
from ll_ortak import *
d = yukle(sys.argv[1]); d["y"] = 100 * d.ly; d["il"] = d.ilce_key.str.split("|").str[0]
OHAL = {"BINGOL","DIYARBAKIR","ELAZIG","HAKKARI","MARDIN","SIIRT","TUNCELI","VAN","ADIYAMAN","BITLIS","MUS","BATMAN","SIRNAK"}
print("örneklemdeki OHAL illeri:", sorted(set(d.il) & OHAL), "| il adları örneği:", sorted(d.il.unique())[:6])
def s(b, V, i): se = float(np.sqrt(V[i, i])); return f"{b[i]:+.2f} (SE {se:.2f}, p={pz(b[i], se):.3f})"
def n(D): return f"[N={len(D)}, Alevi={int(D.alevi.sum())}, ilçe={D.ilce_key.nunique()}, il={D.il.nunique()}]"
for lab, D in [("tam", d), ("OHAL illeri hariç", d[~d.il.isin(OHAL)]), ("yalnız OHAL illeri", d[d.il.isin(OHAL)])]:
    D = D.reset_index(drop=True); b, V = feV(D, ["alevi"] + LL, "y"); print(f"{lab:22s} {n(D)} Alevi {s(b, V, 0)}")
    E = D.dropna(subset=["ind11"]).reset_index(drop=True); E["h"] = ((E.alevi == 0) & (E.ind11 >= 30)).astype(float)
    if E.h.sum() > 0:
        b, V = feV(E, ["alevi", "h"] + LL, "y"); print(f"   + BDP>=30 Alevi olmayan {int(E.h.sum())} köy ({E[E.h==1].ilce_key.nunique()} ilçe): Alevi {s(b, V, 0)} | BDP {s(b, V, 1)}")
print("BDP>=30 Alevi olmayan köylerin il dağılımı:", d[(d.alevi==0)&(d.ind11>=30)].il.value_counts().to_dict())
