#!/usr/bin/env python3
"""ll43e — Tablo 2 yeniden düzen: sütun 4 = yol kullanıcıları (LL + log kullanıcı nüfus + log kullanıcı köy), sütun 5 = + yol sınıfı karışımı. İlçe içi R^2."""
import sys, os
import numpy as np, pandas as pd
REPO = os.path.abspath(sys.argv[1]); HK = os.path.join(REPO, "analysis"); sys.path.insert(0, HK)
from ll_ortak import *
d = yukle(REPO).reset_index(drop=True)
T = pd.read_csv(os.path.join(REPO, "cikti/tam/koy_yol_talebi.csv"), dtype={"koy_id": str})[["koy_id", "n5", "pop5"]]
d = d.merge(T, on="koy_id", how="left"); d["ln5"] = np.log(d.n5); d["lpop5"] = np.log(d.pop5.clip(lower=1))
def r2w(D, cols, y):
    g = D.groupby("ilce_key"); yd = D[y] - g[y].transform("mean"); X = np.column_stack([(D[c] - g[c].transform("mean")).values for c in cols]); b = np.linalg.lstsq(X, yd.values, rcond=None)[0]; u = yd.values - X @ b; return 1 - (u @ u) / (yd.values @ yd.values)
cls = [c for c in d.columns if c.startswith("osrm_cls_") or c.startswith("cls_")]
print("sınıf sütunları:", cls[:20])
Q = d.dropna(subset=["ln5", "lpop5"]).reset_index(drop=True)
for lab, cols in [("(3) LL", LL), ("(4) LL + kullanıcı", ["lpop5", "ln5"] + LL)]:
    b, V = feV(Q, ["alevi"] + cols, "ly"); print(f"{lab} N={len(Q)}: {yaz(b, V)} | R2 {r2w(Q, ['alevi'] + cols, 'ly'):.3f}")
