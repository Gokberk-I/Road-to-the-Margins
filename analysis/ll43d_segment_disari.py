#!/usr/bin/env python3
"""ll43d — segment tahmini, arazi kontrollü: örneklem dışı kullanıcısı olan segmentler atılınca (2026-11-23)."""
import sys, os, math
import numpy as np, pandas as pd
REPO = os.path.abspath(sys.argv[1]); SEGAR = sys.argv[2]; HK = os.path.join(REPO, "analysis"); sys.path.insert(0, HK); J = lambda *a: os.path.join(REPO, *a)
from ll_ortak import *
d = yukle(REPO).reset_index(drop=True)
def st(b, V, i=0): se = math.sqrt(V[i, i]); return f"{b[i]:+.2f} (SE {se:.2f}, p={pz(b[i], se):.3f})"
def wfe(D, cols, y, w=None, fe="ilce_key", cl="ilce_key"):
    w = np.ones(len(D)) if w is None else np.asarray(w, float); g = D[fe].values
    def dmw(v): return v - pd.Series(v * w).groupby(g).transform("sum").values / pd.Series(w).groupby(g).transform("sum").values
    yy = dmw(D[y].values.astype(float)); Z = np.column_stack([dmw(D[c].values.astype(float)) for c in cols]); A = np.linalg.pinv((Z * w[:, None]).T @ Z); b = A @ (Z * w[:, None]).T @ yy; e = yy - Z @ b
    sc = pd.DataFrame(Z * (w * e)[:, None]).groupby(D[cl].values).sum().values; G = len(sc); return b, A @ (sc.T @ sc) @ A * G / (G - 1)
SG = pd.read_csv(J("cikti/tam/envanter_segment_4il.csv")); PR = pd.read_csv(J("cikti/tam/envanter_segment_koy_4il.csv"), dtype={"koy_id": str}); pp = pd.read_parquet(J("scripts/outcome/access_time/allvillage_stratumA_logpop_panel.parquet"))[["koy_id", "pop"]]; pp["koy_id"] = pp.koy_id.astype(str)
PR = PR.merge(pp.drop_duplicates("koy_id"), on="koy_id", how="left").merge(d[["koy_id", "alevi", "ilce_key"]], on="koy_id", how="left"); PR["pop"] = PR["pop"].fillna(PR["pop"].median()); PR["sinif"] = PR.alevi.notna()
g = PR.groupby(["il", "sid"]); S = pd.DataFrame({"n_kul": g.size(), "pop_kul": g["pop"].sum(), "n_sinif": g.sinif.sum(), "n_alevi": g.alevi.sum(), "pos": g.pos_km.mean()}).reset_index()
ik = PR[PR.sinif].sort_values("ortak_km", ascending=False).drop_duplicates(["il", "sid"])[["il", "sid", "ilce_key"]]; S = S.merge(ik, on=["il", "sid"]).merge(SG, on=["il", "sid"]); S = S[S.n_sinif > 0].copy(); S["pay"] = S.n_alevi / S.n_sinif; S["y"] = 100 * S.paved; S["lnk"] = np.log(S.n_kul); S["lpk"] = np.log(S.pop_kul.clip(lower=1)); S["lkm"] = np.log(S.km); S["lpos"] = np.log1p(S.pos)
AR = pd.read_csv(SEGAR); S = S.merge(AR[["il", "sid", "oid", "elev_m", "climb_pk", "maxgrade_pct"]], on=["il", "sid", "oid"], how="left"); S["e100"] = S.elev_m / 100; S["c10"] = S.climb_pk / 10
S = S.replace([np.inf, -np.inf], np.nan).dropna(subset=["y", "pay", "lnk", "lpk", "lkm", "lpos", "km", "e100", "c10", "maxgrade_pct"]).reset_index(drop=True)
S["tip"] = np.where(S.pay == 1, "A", np.where(S.pay == 0, "D", "K")); S["yA"] = (S.tip == "A").astype(float); S["kar"] = (S.tip == "K").astype(float)
EK = ["lnk", "lpk", "lpos", "lkm", "e100", "c10", "maxgrade_pct"]
b, V = wfe(S, ["yA", "kar"] + EK, "y", S.km.values); print(f"tümü segment {len(S)}: yalnız Alevi {st(b, V, 0)} | karma {st(b, V, 1)}")
x = S[S.tip == "A"]; dis = x.n_kul > x.n_sinif; print(f"yalnız Alevi segmentlerinde örneklem dışı kullanıcısı olan: %{100*dis.mean():.0f} (km %{100*x[dis].km.sum()/x.km.sum():.0f})")
S2 = S[S.n_kul == S.n_sinif].reset_index(drop=True); b, V = wfe(S2, ["yA", "kar"] + EK, "y", S2.km.values); print(f"örneklem dışı kullanıcısı olan segmentler atılınca ({len(S2)}): yalnız Alevi {st(b, V, 0)} | karma {st(b, V, 1)}")
