"""ll38 — Yalnız Kenanoğlu listesinde olan (Nişanyan teyidi olmayan) köyler: atmak yerine ara kategori.
16b'nin köyleri düşüren satırı (alevi==1 & alevi_nomatch==1) kaldırılmış kopyasıyla panel kurulur; örneklem A kuralı (suspect==0) aynı.
Model: y ~ teyitli Alevi + yalnız Kenanoğlu + LL + ilçe FE. Kullanım: PYTHONPATH=/tmp/pylib python3 ll38_yalniz_kenanoglu.py <repo> > A/ll38_yalniz_kenanoglu_A.txt"""
import sys, os, re
import numpy as np, pandas as pd
REPO = os.path.abspath(sys.argv[1]); HK = os.path.join(REPO, "analysis"); sys.path.insert(0, HK)
src = open(os.path.join(HK, "16b_partizan_placebo.py"), encoding="utf-8").read()
hedef = "d = d[~((d.alevi == 1) & (d.alevi_nomatch == 1))].copy()"; assert src.count(hedef) == 1
open("/tmp/16b_nomatch.py", "w", encoding="utf-8").write(src.replace(hedef, "d = d.copy(); d['km_only'] = ((d.alevi == 1) & (d.alevi_nomatch == 1)).astype(float)"))
lo = open(os.path.join(HK, "ll_ortak.py"), encoding="utf-8").read().replace('os.path.join(HK, "16b_partizan_placebo.py")', '"/tmp/16b_nomatch.py"')
ns = {"__name__": "ll_ortak_nm", "__file__": os.path.join(HK, "ll_ortak.py")}; exec(compile(lo, "ll_ortak_nm", "exec"), ns)
d = ns["_yukle_tam"](REPO, None); feV, LL, pz = ns["feV"], ns["LL"], ns["pz"]
print("panel:", len(d), "| yalnız Kenanoğlu:", int(d.km_only.sum()), "| suspect:", int(d.suspect.sum()), "| km_only & suspect:", int(((d.km_only == 1) & (d.suspect == 1)).sum()))
d = d[d.suspect == 0].copy(); d["alevi_t"] = ((d.alevi == 1) & (d.km_only == 0)).astype(float); d["y_t"] = 100 * d.ly
print(f"örneklem A + ara kategori: N={len(d)} | teyitli Alevi {int(d.alevi_t.sum())} | yalnız Kenanoğlu {int(d.km_only.sum())} | karşılaştırma {int((d.alevi==0).sum())} | ilçe {d.ilce_key.nunique()}")
for c in ["chp23", "chp11"]:
    if c in d: print(f"  {c} ort.: karşılaştırma {d[d.alevi==0][c].mean():.1f} | yalnız Kenanoğlu {d[d.km_only==1][c].mean():.1f} | teyitli {d[d.alevi_t==1][c].mean():.1f}")
R = pd.read_csv(os.path.join(REPO, "cikti/tam/koy_asfalt_rota_4il.csv"), dtype={"koy_id": str})[["koy_id", "pct5_100", "pct_100"]]; d = d.merge(R, on="koy_id", how="left")
def s(b, V, i): se = float(np.sqrt(V[i, i])); return f"{b[i]:+.2f} (SE {se:.2f}, p={pz(b[i], se):.3f})"
for lab, y, D in [("süre (log x100), 34 il", "y_t", d), ("asfalt en yakın 5 km, 4 il", "pct5_100", d.dropna(subset=["pct5_100"])), ("asfalt rota tamamı, 4 il", "pct_100", d.dropna(subset=["pct_100"]))]:
    b, V = feV(D, ["alevi_t", "km_only"] + LL, y)
    print(f"  {lab} [N={len(D)}, teyitli {int(D.alevi_t.sum())}, yalnız K. {int(D.km_only.sum())}, ilçe {D.ilce_key.nunique()}]: teyitli Alevi {s(b, V, 0)} | yalnız Kenanoğlu {s(b, V, 1)}")
