#!/usr/bin/env python3
"""ll44_tutarlilik.py — 23 Kasım tutarlılık notu için ek tahminler (2026-11-23).
A. Yüzey için oy testi (2011 CHP>=30 ve >=50, Alevi olmayan köy) — dört il, en yakın 5 km ve rota tamamı
B. Tablo 1 satır 3, seyahat süresiyle aynı kural: nüfus kaydı olmayan köylere il medyanı (2.197 köy) + wild cluster bootstrap
C. Tablo 1 segment satırı (yalnız Alevi segmentleri, kullanıcılar + segment arazisi, km ağırlıklı) için wild cluster bootstrap
D. Tablo 1 ızgara satırı için wild cluster bootstrap
Wild: WCR, Webb 6 noktalı ağırlık, B=9999, ilçe kümesi (ll37 ile aynı). Örneklem: LL_ORNEKLEM=A.
Kullanım: LL_ORNEKLEM=A PYTHONPATH=/tmp/pylib python3 ll44_tutarlilik.py <repo> > A/ll44_tutarlilik_A.txt"""
import sys, os, math
import numpy as np, pandas as pd
REPO = os.path.abspath(sys.argv[1]); HK = os.path.join(REPO, "analysis"); sys.path.insert(0, HK); J = lambda *a: os.path.join(REPO, *a)
from ll_ortak import *
d = yukle(REPO).reset_index(drop=True); d["il"] = d.ilce_key.str.split("|").str[0]
R = pd.read_csv(J("cikti/tam/koy_asfalt_rota_4il.csv"), dtype={"koy_id": str})[["koy_id", "pct5_100", "pct_100"]]
T = pd.read_csv(J("cikti/tam/koy_yol_talebi.csv"), dtype={"koy_id": str})[["koy_id", "n5", "pop5"]]
d = d.merge(R, on="koy_id", how="left").merge(T, on="koy_id", how="left"); d["ln5"] = np.log(d.n5); d["lpop5"] = np.log(d.pop5.clip(lower=1))
n = lambda D: f"[N={len(D)}, Alevi={int(D.alevi.sum())}, ilçe={D.ilce_key.nunique()}]"
def st(b, V, i=0, k=1): se = math.sqrt(V[i, i]); return f"{k*b[i]:+.2f} (SE {k*se:.2f}, p={pz(b[i], se):.3f})"
W6 = np.array([-np.sqrt(1.5), -1, -np.sqrt(0.5), np.sqrt(0.5), 1, np.sqrt(1.5)]); rng = np.random.default_rng(20261123)
def wild_X(X, Y, cl, B=9999):
    g = pd.factorize(cl)[0]; G = g.max() + 1; N, K = X.shape; A = np.linalg.pinv(X.T @ X); c = (G / (G - 1)) * ((N - 1) / (N - K))
    def ts(Yv):
        b = A @ X.T @ Yv; u = Yv - X @ b; sc = np.zeros((G, K)); np.add.at(sc, g, X * u[:, None]); V = c * A @ (sc.T @ sc) @ A; return b[0], math.sqrt(V[0, 0])
    b0, se0 = ts(Y); Xr = X[:, 1:]; fr = Xr @ np.linalg.lstsq(Xr, Y, rcond=None)[0]; ur = Y - fr; t0 = b0 / se0; tb = np.empty(B)
    for i in range(B): w = W6[rng.integers(0, 6, G)][g]; bb, sb = ts(fr + ur * w); tb[i] = bb / sb
    return b0, se0, float((np.abs(tb) >= abs(t0)).mean()), G
def dm(D, c, fe="ilce_key", w=None):
    v = D[c].values.astype(float)
    if w is None: return v - D.groupby(fe)[c].transform("mean").values
    g = D[fe].values; return v - pd.Series(v * w).groupby(g).transform("sum").values / pd.Series(w).groupby(g).transform("sum").values

print(f"örneklem {n(d)}")
print("\n=== A. yüzey için oy testi (2011, Alevi olmayan CHP'li köy) ===")
for y, lab in [("pct5_100", "en yakın 5 km"), ("pct_100", "rota tamamı")]:
    W = d.dropna(subset=[y]).copy(); W = W[pd.to_numeric(W.chp11, errors="coerce").notna()].reset_index(drop=True); W["chp11"] = pd.to_numeric(W.chp11)
    for th in (30, 50):
        W["cs"] = ((W.alevi == 0) & (W.chp11 >= th)).astype(float); b, V = feV(W, ["alevi", "cs"] + LL, y); c, se, p = fark(b, V, 0, 1, 1)
        print(f"  {lab}, CHP>={th}: {n(W)} CHP'li {int(W.cs.sum())} ({W[W.cs==1].ilce_key.nunique()} ilçe) | Alevi {st(b, V, 0)} | CHP'li {st(b, V, 1)} | fark {c:+.2f} (SE {se:.2f}, p={p:.3f})")
print("  karşılaştırma: 34 il süre testinde CHP>=30 köy sayısı", int(((d.alevi == 0) & (pd.to_numeric(d.chp11, errors="coerce") >= 30)).sum()))

print("\n=== B. Tablo 1 satır 3: en yakın 5 km + yol kullanıcıları, il medyanı kuralı ===")
D = d.dropna(subset=["pct5_100", "ln5", "lpop5"]).reset_index(drop=True); cols = ["alevi", "ln5", "lpop5"] + LL
b, V = feV(D, ["alevi"] + LL, "pct5_100"); print(f"  {n(D)} kullanıcısız {st(b, V)}")
X = np.column_stack([dm(D, c) for c in cols]); b0, se0, p, G = wild_X(X, dm(D, "pct5_100"), D.ilce_key.values)
print(f"  {n(D)} kullanıcılı {b0:+.2f} (SE {se0:.2f}) | wild cluster bootstrap p={p:.4f} (G={G})")
print(f"  önceki kısıtlı örneklem (kendi nüfus kaydı olan): N={int(D.log_pop.notna().sum()) if 'log_pop' in D else 'yok'}")

print("\n=== C. segment satırı: wild cluster bootstrap (km ağırlıklı) ===")
SG = pd.read_csv(J("cikti/tam/envanter_segment_4il.csv")); PR = pd.read_csv(J("cikti/tam/envanter_segment_koy_4il.csv"), dtype={"koy_id": str}); pp = pd.read_parquet(J("scripts/outcome/access_time/allvillage_stratumA_logpop_panel.parquet"))[["koy_id", "pop"]]; pp["koy_id"] = pp.koy_id.astype(str)
PR = PR.merge(pp.drop_duplicates("koy_id"), on="koy_id", how="left").merge(d[["koy_id", "alevi", "ilce_key"]], on="koy_id", how="left"); PR["pop"] = PR["pop"].fillna(PR["pop"].median()); PR["sinif"] = PR.alevi.notna()
g = PR.groupby(["il", "sid"]); S = pd.DataFrame({"n_kul": g.size(), "pop_kul": g["pop"].sum(), "n_sinif": g.sinif.sum(), "n_alevi": g.alevi.sum(), "pos": g.pos_km.mean()}).reset_index()
ik = PR[PR.sinif].sort_values("ortak_km", ascending=False).drop_duplicates(["il", "sid"])[["il", "sid", "ilce_key"]]; S = S.merge(ik, on=["il", "sid"]).merge(SG, on=["il", "sid"]); S = S[S.n_sinif > 0].copy(); S["pay"] = S.n_alevi / S.n_sinif; S["y"] = 100 * S.paved; S["lnk"] = np.log(S.n_kul); S["lpk"] = np.log(S.pop_kul.clip(lower=1)); S["lkm"] = np.log(S.km); S["lpos"] = np.log1p(S.pos)
AR = pd.read_csv(J("cikti/tam/envanter_segment_arazi_4il.csv")); S = S.merge(AR[["il", "sid", "oid", "elev_m", "climb_pk", "maxgrade_pct"]], on=["il", "sid", "oid"], how="left"); S["e100"] = S.elev_m / 100; S["c10"] = S.climb_pk / 10
S = S.replace([np.inf, -np.inf], np.nan).dropna(subset=["y", "pay", "lnk", "lpk", "lkm", "lpos", "km", "e100", "c10", "maxgrade_pct"]).reset_index(drop=True)
S["yA"] = (S.pay == 1).astype(float); S["kar"] = ((S.pay > 0) & (S.pay < 1)).astype(float)
w = S.km.values.astype(float); cols = ["yA", "kar", "lnk", "lpk", "lpos", "lkm", "e100", "c10", "maxgrade_pct"]; sw = np.sqrt(w)
X = np.column_stack([dm(S, c, w=w) for c in cols]) * sw[:, None]; Y = dm(S, "y", w=w) * sw
b0, se0, p, G = wild_X(X, Y, S.ilce_key.values)
print(f"  segment {len(S)}, ilçe {G}: yalnız Alevi {b0:+.2f} (SE {se0:.2f}, CR1) | wild cluster bootstrap p={p:.4f}")

print("\n=== D. Tablo 1 ızgara satırı (10 km, ilçe x hücre FE, iki gruplu hücreler): wild cluster bootstrap, ilçe kümesi ===")
kx = 111.32 * np.cos(np.radians(39.5)); D = d.dropna(subset=["pct5_100"]).copy()
D["cell"] = D.ilce_key + "#" + (np.floor(D.lon * kx / 10)).astype(int).astype(str) + "_" + (np.floor(D.lat * 110.574 / 10)).astype(int).astype(str)
mix = D.groupby("cell").alevi.agg(["min", "max"]); D = D[D.cell.isin(mix[(mix["min"] == 0) & (mix["max"] == 1)].index)].reset_index(drop=True)
cols = ["alevi"] + LL; X = np.column_stack([dm(D, c, fe="cell") for c in cols]); b0, se0, p, G = wild_X(X, dm(D, "pct5_100", fe="cell"), D.ilce_key.values)
print(f"  {n(D)} hücre {D.cell.nunique()}: {b0:+.2f} (SE {se0:.2f}) | wild cluster bootstrap p={p:.4f} (G={G})")
