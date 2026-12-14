"""ll39 — HDP/BDP oyu yüksek Alevi olmayan köylerde süre farkı (dipnot için). Kullanım: LL_ORNEKLEM=A PYTHONPATH=/tmp/pylib python3 ll39_hdp_testi.py <repo> > A/ll39_hdp_testi_A.txt"""
import sys, numpy as np, pandas as pd
sys.path.insert(0, '.')
from ll_ortak import *
d = yukle(sys.argv[1]); d["y"] = 100 * d.ly
def s(b, V, i): se = float(np.sqrt(V[i, i])); return f"{b[i]:+.2f} (SE {se:.2f}, p={pz(b[i], se):.3f})"
print("N", len(d), "| Kürt-Sünni (ksd) kontrol köyü:", int(d.ksd.sum()))
b, V = feV(d, ["alevi", "ksd"] + LL, "y"); c, se, p = fark(b, V, 0, 1, 1); print("Alevi", s(b, V, 0), "| Kürt-Sünni", s(b, V, 1), f"| fark {c:+.2f} (SE {se:.2f}, p={p:.3f})")
for yr, col in [("2011 bağımsız (BDP blok)", "ind11"), ("2023 YSP", "ysp23")]:
    D = d.dropna(subset=[col]).copy()
    for t in (30, 50):
        D["h"] = ((D.alevi == 0) & (D[col] >= t)).astype(float)
        if "chp11" in D: D["c"] = ((D.alevi == 0) & (D.chp11 >= 30)).astype(float)
        b, V = feV(D, ["alevi", "h"] + LL, "y"); print(f"  {yr} >= {t}: Alevi olmayan {int(D.h.sum())} köy ({D[D.h==1].ilce_key.nunique()} ilçe) | Alevi {s(b, V, 0)} | yüksek-HDP Alevi olmayan {s(b, V, 1)}")
D = d.dropna(subset=["chp11"]).copy(); D["c"] = ((D.alevi == 0) & (D.chp11 >= 30)).astype(float); D["c50"] = ((D.alevi == 0) & (D.chp11 >= 50)).astype(float)
b, V = feV(D, ["alevi", "c", "ksd"] + LL, "y"); print("  CHP>=30 testi Kürt-Sünni ayrı tutulunca: Alevi", s(b, V, 0), "| CHP'li", s(b, V, 1), "| Kürt-Sünni", s(b, V, 2))
print("  il dağılımı (Kürt-Sünni):", d[d.ksd == 1].ilce_key.str.split("|").str[0].value_counts().head(10).to_dict())
