#!/usr/bin/env python3
"""ll19_kapsam.py — envanter kapsamı (asfalt payı ölçülen köyler) iki grupta eşit değil: tanı ve düzeltme (2026-11-19)
Dört il (Tokat, Sivas, Erzincan, Amasya), A örneklemi. (1) kapsam kimde eksik, (2) kapsanan / kapsanmayan köylerde süre farkı ve
HERE toprak işareti farkı, (3) kapsam olasılığının tersiyle ağırlıklı asfalt farkı, (4) kapsamı dengeli ilçelerde asfalt farkı.
Kullanım: LL_ORNEKLEM=A PYTHONPATH=/tmp/pylib python3 ll19_kapsam.py <repo kökü> > A/ll19_kapsam_A.txt
"""
import sys, os, math
import numpy as np, pandas as pd
REPO = os.path.abspath(sys.argv[1]); HK = os.path.join(REPO, "analysis"); sys.path.insert(0, HK)
from ll_ortak import *
d = yukle(REPO); d["il"] = d.ilce_key.str.split("|").str[0]
S = pd.read_csv(os.path.join(REPO, "scripts/scope/tokat_surface/surface_panel_multi.csv")); S["koy_id"] = S.koy_id.astype(str)
A = pd.read_csv(os.path.join(REPO, "cikti/ham/amasya_yol_cbs/amasya_village_surface.csv"), dtype={"koy_id": str})[["koy_id", "pct_paved_c"]].rename(columns={"pct_paved_c": "pct_paved"})
PA = pd.concat([S[S.prov.isin(["Tokat", "Sivas", "Erzincan"])][["koy_id", "pct_paved"]], A]).dropna().drop_duplicates("koy_id")
X = d[d.il.isin(["TOKAT", "SIVAS", "ERZINCAN", "AMASYA"])].merge(PA, on="koy_id", how="left").reset_index(drop=True); X["m"] = X.pct_paved.notna().astype(float)
H = pd.read_csv(os.path.join(REPO, "cikti/tam/koy_here_toprak.csv"), dtype={"koy_id": str}).drop_duplicates("koy_id"); X = X.merge(H[["koy_id", "toprak_km"]], on="koy_id", how="left"); X["hv"] = 100 * (X.toprak_km > 0.2)
n = lambda D: f"[N={len(D)}, Alevi={int(D.alevi.sum())}, ilçe={D.ilce_key.nunique()}]"
def wfe(D, cols, y, w=None, fe="ilce_key", cl="ilce_key"):
    w = np.ones(len(D)) if w is None else np.asarray(w, float); g = D[fe].values
    def dmw(v):
        s = pd.Series(v * w).groupby(g).transform("sum").values / pd.Series(w).groupby(g).transform("sum").values; return v - s
    yy = dmw(D[y].values.astype(float)); Z = np.column_stack([dmw(D[c].values.astype(float)) for c in cols]); XtX = np.linalg.inv((Z * w[:, None]).T @ Z); b = XtX @ (Z * w[:, None]).T @ yy; e = yy - Z @ b
    sc = pd.DataFrame(Z * (w * e)[:, None]).groupby(D[cl].values).sum().values; G = len(sc); V = XtX @ (sc.T @ sc) @ XtX * G / (G - 1); return b, V
def s(b, V, i=0, k=1): se = math.sqrt(V[i, i]); return f"{k*b[i]:+.2f} (SE {k*se:.2f}, p={pz(b[i], se):.3f})"
print("=== 1. kapsam ===", n(X), "| kapsanan", int(X.m.sum()))
print(X.groupby(["il", "alevi"]).m.agg(["size", "sum", "mean"]).round(2).to_string())
b, V = wfe(X, ["alevi"], "m"); print("  ilçe içi Alevi farkı, kapsam olasılığı (puan):", s(b, V, k=100)); b, V = wfe(X, ["alevi"] + LL, "m"); print("  LL kontrolleriyle:", s(b, V, k=100))
print("  kapsam ~ köy özellikleri (ilçe içi, tek tek; kapsanan eksi kapsanmayan):")
for c in ["lkm", "lgc", "log_pop", "gain_pk", "turn_deg_per_km", "dem_slope", "hv"]:
    Q = X.dropna(subset=[c]); b, V = wfe(Q, ["m"], c); print(f"    {c:16s} {s(b, V)}")
print("=== 2. kapsanan / kapsanmayan köylerde Alevi farkı ===")
for lbl, Q in [("dört il tümü", X), ("kapsanan", X[X.m == 1]), ("kapsanmayan", X[X.m == 0])]:
    b, V = wfe(Q, ["alevi"] + LL, "ly"); Qh = Q.dropna(subset=["toprak_km"]); b2, V2 = wfe(Qh, ["alevi"] + LL, "hv"); print(f"  {lbl:13s} {n(Q)}: log süre x100 {s(b, V, k=100)} | HERE toprak işareti (puan) {s(b2, V2)}")
X["am"] = X.alevi * X.m; b, V = wfe(X, ["alevi", "am", "m"] + LL, "ly"); print("  etkileşim Alevi x kapsanan (log süre x100):", s(b, V, 1, 100)); Qh = X.dropna(subset=["toprak_km"]); b, V = wfe(Qh, ["alevi", "am", "m"] + LL, "hv"); print("  etkileşim Alevi x kapsanan (HERE puan):", s(b, V, 1))
print("=== 3. kapsam olasılığının tersiyle ağırlıklı asfalt farkı ===")
def logit(Z, y, it=60):
    Z = np.column_stack([np.ones(len(Z)), (Z - Z.mean(0)) / Z.std(0)]); b = np.zeros(Z.shape[1])
    for _ in range(it):
        p = 1 / (1 + np.exp(-Z @ b)); W = p * (1 - p); b = b + np.linalg.solve((Z * W[:, None]).T @ Z + 1e-6 * np.eye(Z.shape[1]), Z.T @ (y - p))
    return 1 / (1 + np.exp(-Z @ b))
P = X.dropna(subset=["log_pop"]).copy(); il_d = pd.get_dummies(P.il, drop_first=True).astype(float); ai = il_d.mul(P.alevi.values, axis=0); ai.columns = ["a_" + c for c in ai.columns]
Zc = np.column_stack([P[["alevi", "log_pop"] + LL].values.astype(float), il_d.values, ai.values]); P["ph"] = logit(Zc, P.m.values).clip(0.05, 1)
print(f"  kapsam modeli (Alevi, log nüfus, LL, il, il x Alevi) {n(P)}: tahmin olasılığı kapsanan ort {P[P.m==1].ph.mean():.2f} / kapsanmayan {P[P.m==0].ph.mean():.2f}; min {P.ph.min():.2f}")
C = P[P.m == 1]; b, V = wfe(C, ["alevi"] + LL, "pct_paved"); print(f"  ağırlıksız {n(C)}: {s(b, V)} puan"); b, V = wfe(C, ["alevi"] + LL, "pct_paved", w=1 / C.ph); print(f"  ağırlıklı (1/olasılık): {s(b, V)} puan"); print(f"  en büyük ağırlık {1/C.ph.min():.1f}; ağırlıkların %99'u < {np.quantile(1/C.ph, .99):.1f}")
print("=== 4. kapsamı dengeli ilçeler ===")
g = X.groupby(["ilce_key", "alevi"]).m.mean().unstack(); g["f"] = (g[1] - g[0]).abs(); M = X[X.m == 1]
for esik in [0.10, 0.20]:
    ok = g.index[g.f <= esik]; Q = M[M.ilce_key.isin(ok)]; b, V = wfe(Q, ["alevi"] + LL, "pct_paved"); print(f"  |kapsam farkı| <= {int(100*esik)} puan olan ilçeler {n(Q)}: {s(b, V)} puan")
ok = g.index[(g[1] >= .9) & (g[0] >= .9)]; Q = M[M.ilce_key.isin(ok)]; b, V = wfe(Q, ["alevi"] + LL, "pct_paved"); print(f"  iki grupta da kapsam >= %90 olan ilçeler {n(Q)}: {s(b, V)} puan")
b, V = wfe(M, ["alevi"] + LL, "pct_paved"); print(f"  referans, tüm kapsanan {n(M)}: {s(b, V)} puan")
print("=== 5. en kötü durum sınırı ===")
for lbl, fa, fo in [("kapsanmayan Alevi = ilçesindeki kapsanan Alevi ort.; kapsanmayan diğer = ilçesindeki kapsanan diğer ort. eksi 10", 0, -10), ("aynı, eksi 20", 0, -20), ("kapsanmayan diğer = ilçesindeki kapsanan Alevi ortalaması", None, None)]:
    Q = X.copy(); mu = Q[Q.m == 1].groupby(["ilce_key", "alevi"]).pct_paved.mean()
    def imp(r):
        if r.m == 1: return r.pct_paved
        if fa is None: return mu.get((r.ilce_key, 1), mu.get((r.ilce_key, 0), np.nan))
        v = mu.get((r.ilce_key, r.alevi), np.nan); return max(0, v + (fa if r.alevi == 1 else fo)) if v == v else np.nan
    Q["pp"] = Q.apply(imp, axis=1); Q = Q.dropna(subset=["pp"]); b, V = wfe(Q, ["alevi"] + LL, "pp"); print(f"  {lbl} {n(Q)}: {b[0]:+.2f} puan")
