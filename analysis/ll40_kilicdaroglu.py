"""ll40 — oy testi 2023 CB 1. tur Kılıçdaroğlu oyuyla: Alevi olmayan ve Kılıçdaroğlu oyu yüksek köylerde süre farkı var mı;
Kürt-Sünni olanlar ile olmayanlar ayrı. Kullanım: LL_ORNEKLEM=A PYTHONPATH=/tmp/pylib python3 ll40_kilicdaroglu.py <repo> > A/ll40_kilicdaroglu_A.txt"""
import sys, os
import numpy as np, pandas as pd
REPO = os.path.abspath(sys.argv[1]); sys.path.insert(0, os.path.join(REPO, "analysis"))
from ll_ortak import *
d = yukle(REPO); d["y"] = 100 * d.ly
v = pd.read_csv(os.path.join(REPO, "scripts/outcome/access_time/vote/koy_vote_matched.csv")); v["koy_id"] = v.koy_id.astype(str)
v = v[v.cb_match_method.isin(["exact", "fuzzy"])][["koy_id", "millet_pct"]].drop_duplicates("koy_id")
d = d.merge(v, on="koy_id", how="inner"); print(f"CB eşleşen: N={len(d)}, Alevi {int(d.alevi.sum())}, ilçe {d.ilce_key.nunique()}")
print(f"Kılıçdaroğlu ort.: Alevi {d[d.alevi==1].millet_pct.mean():.1f} | Alevi olmayan {d[d.alevi==0].millet_pct.mean():.1f} | Kürt-Sünni {d[d.ksd==1].millet_pct.mean():.1f} | Alevi olmayan & Kürt-Sünni olmayan {d[(d.alevi==0)&(d.ksd==0)].millet_pct.mean():.1f}")
def s(b, V, i): se = float(np.sqrt(V[i, i])); return f"{b[i]:+.2f} (SE {se:.2f}, p={pz(b[i], se):.3f})"
for t in (30, 50):
    d["k"] = ((d.alevi == 0) & (d.millet_pct >= t)).astype(float); d["kk"] = d.k * d.ksd; d["kn"] = d.k * (1 - d.ksd)
    b, V = feV(d, ["alevi", "k"] + LL, "y")
    print(f"\n  Kılıçdaroğlu >= %{t}: Alevi olmayan {int(d.k.sum())} köy (Kürt-Sünni {int(d.kk.sum())}, diğer {int(d.kn.sum())}) | Alevi {s(b, V, 0)} | yüksek-K. Alevi olmayan {s(b, V, 1)}")
    b, V = feV(d, ["alevi", "kn", "kk"] + LL, "y")
    print(f"     ayrık: Alevi {s(b, V, 0)} | yüksek-K. Kürt-Sünni olmayan {s(b, V, 1)} | yüksek-K. Kürt-Sünni {s(b, V, 2)}")
