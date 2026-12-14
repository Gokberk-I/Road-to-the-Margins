"""ll41 — dört envanter ili (Tokat, Sivas, Erzincan, Amasya) birlikte çıkarılınca süre farkı. Ana spec (LL + site), örneklem A, ilçe kümeli.
Kullanım: LL_ORNEKLEM=A PYTHONPATH=/tmp/pylib python3 ll41_envanter_illeri_disi.py <repo> > A/ll41_envanter_illeri_disi_A.txt"""
import sys, os, numpy as np
sys.path.insert(0, os.path.join(os.path.abspath(sys.argv[1]), "analysis"))
from ll_ortak import *
d = yukle(sys.argv[1]); d["il"] = d.ilce_key.str.split("|").str[0]; d["y"] = 100 * d.ly
IL4 = ["TOKAT", "SIVAS", "ERZINCAN", "AMASYA"]
def r(D, lab, cl="ilce_key"):
    b, V = feV(D, ["alevi"] + LL, "y", cl=cl); se = np.sqrt(V[0, 0])
    both = D.groupby("ilce_key").alevi.agg(["min", "max"]); nb = int(((both["min"] == 0) & (both["max"] == 1)).sum())
    print(f"  {lab:38s} N={len(D)} Alevi={int(D.alevi.sum())} ilçe={D.ilce_key.nunique()} (iki gruplu {nb}) il={D.il.nunique()}: {b[0]:+.2f} (SE {se:.2f}, p={pz(b[0], se):.4f})")
r(d, "tümü")
r(d[d.il.isin(IL4)], "yalnız dört envanter ili")
o = d[~d.il.isin(IL4)]; r(o, "dört envanter ili hariç (30 il)"); r(o, "  aynı, il kümeli", cl="il")
