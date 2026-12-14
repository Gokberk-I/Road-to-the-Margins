"""ll32 — Segment sınıflaması: 'yalnız Alevi' segmentleri sınıflanmamış köylerce de kullanılıyor mu?
Hakem sorusu: Ek C'de örneklem dışı köyler kullanıcı sayılıyor ama sınıflamaya girmiyor; 'yalnız Alevi' = 'sınıflı kullanıcıları yalnız Alevi'.
1. Her tipte, sınıflanmamış kullanıcısı olan segment payı (adet, km); sınıflanmamışların kaynağı (örneklem dışı şüpheli kontrol / panel dışı).
2. Ana segment modeli (km ağırlıklı, ilçe FE, + log kullanıcı köy + log kullanıcı nüfus) yalnız sınıflanmamış kullanıcısı OLMAYAN segmentlerde.
Kullanım: LL_ORNEKLEM=A PYTHONPATH=/tmp/pylib python3 ll32_segment_sinif.py <repo kökü> > A/ll32_segment_sinif_A.txt
"""
import sys, os, math
import numpy as np, pandas as pd
REPO = os.path.abspath(sys.argv[1]); HK = os.path.join(REPO, "analysis"); sys.path.insert(0, HK); J = lambda *a: os.path.join(REPO, *a)
from ll_ortak import *
import ll_ortak
d = yukle(REPO); tam = ll_ortak._yukle_tam(REPO, "/tmp/ll_ortak_panel_v2.pkl")
SUS = set(tam.loc[tam.suspect == 1, "koy_id"].astype(str)); PANEL = set(tam.koy_id.astype(str))
def wfe(D, cols, y, w=None, fe="ilce_key", cl="ilce_key"):
    w = np.ones(len(D)) if w is None else np.asarray(w, float); g = D[fe].values
    def dmw(v): return v - pd.Series(v * w).groupby(g).transform("sum").values / pd.Series(w).groupby(g).transform("sum").values
    yy = dmw(D[y].values.astype(float)); Z = np.column_stack([dmw(D[c].values.astype(float)) for c in cols]); A = np.linalg.pinv((Z * w[:, None]).T @ Z); b = A @ (Z * w[:, None]).T @ yy; e = yy - Z @ b
    sc = pd.DataFrame(Z * (w * e)[:, None]).groupby(D[cl].values).sum().values; G = len(sc); return b, A @ (sc.T @ sc) @ A * G / (G - 1)
def s(b, V, i=0, k=1): se = math.sqrt(V[i, i]); return f"{k*b[i]:+.2f} (SE {k*se:.2f}, p={pz(b[i], se):.3f})"
SG = pd.read_csv(J("cikti/tam/envanter_segment_4il.csv")); PR = pd.read_csv(J("cikti/tam/envanter_segment_koy_4il.csv"), dtype={"koy_id": str}); pp = pd.read_parquet(J("scripts/outcome/access_time/allvillage_stratumA_logpop_panel.parquet"))[["koy_id", "pop"]]; pp["koy_id"] = pp.koy_id.astype(str)
PR = PR.merge(pp.drop_duplicates("koy_id"), on="koy_id", how="left").merge(d[["koy_id", "alevi", "ilce_key"]], on="koy_id", how="left"); PR["pop"] = PR["pop"].fillna(PR["pop"].median()); PR["sinif"] = PR.alevi.notna()
PR["sus"] = (~PR.sinif) & PR.koy_id.isin(SUS); PR["dis"] = (~PR.sinif) & ~PR.koy_id.isin(PANEL)
g = PR.groupby(["il", "sid"]); S = pd.DataFrame({"n_kul": g.size(), "pop_kul": g["pop"].sum(), "n_sinif": g.sinif.sum(), "n_alevi": g.alevi.sum(), "pos": g.pos_km.mean(), "n_sus": g.sus.sum(), "n_dis": g.dis.sum()}).reset_index()
ik = PR[PR.sinif].sort_values("ortak_km", ascending=False).drop_duplicates(["il", "sid"])[["il", "sid", "ilce_key"]]; S = S.merge(ik, on=["il", "sid"]).merge(SG, on=["il", "sid"]); S = S[S.n_sinif > 0].copy(); S["pay"] = S.n_alevi / S.n_sinif; S["y"] = 100 * S.paved; S["lnk"] = np.log(S.n_kul); S["lpk"] = np.log(S.pop_kul.clip(lower=1)); S["lkm"] = np.log(S.km); S["lpos"] = np.log1p(S.pos)
S = S.replace([np.inf, -np.inf], np.nan).dropna(subset=["y", "pay", "lnk", "lpk", "lkm", "lpos", "km"]).reset_index(drop=True)
S["tip"] = np.where(S.pay == 1, "yalnız Alevi", np.where(S.pay == 0, "yalnız diğer", "karma")); S["yA"] = (S.tip == "yalnız Alevi").astype(float); S["kar"] = (S.tip == "karma").astype(float)
S["n_un"] = S.n_kul - S.n_sinif; S["un"] = S.n_un > 0
print(f"segment {len(S)} ({S.km.sum():.0f} km), ilçe {S.ilce_key.nunique()} | sınıflanmamış kullanıcı-segment çifti: şüpheli kontrol {int(PR.sus.sum())}, panel dışı {int(PR.dis.sum())}, diğer {int(((~PR.sinif) & ~PR.sus & ~PR.dis).sum())}")
print("\n=== 1. sınıflanmamış kullanıcısı olan segment payı ===")
for t, x in S.groupby("tip"):
    print(f"  {t:13s}: segment {len(x):4d} | sınıflanmamış kullanıcılı: adet %{100*x.un.mean():.1f}, km %{100*(x.km*x.un).sum()/x.km.sum():.1f} | bunlarda: şüpheli kontrol olan %{100*(x.n_sus>0).mean():.1f}, panel dışı olan %{100*(x.n_dis>0).mean():.1f} | sınıflanmamış kullanıcı ort. (olanlarda) {x[x.un].n_un.mean() if x.un.any() else 0:.1f}")
x = S[S.tip == "yalnız Alevi"]; print(f"  'yalnız Alevi' segmentlerin km'sinin %{100*(x.km*(~x.un)).sum()/x.km.sum():.1f}'i yalnız sınıflı (Alevi) köylerce kullanılıyor")
print("\n=== 2. ana segment modeli (km ağırlıklı, ilçe FE, + log kullanıcı köy + log kullanıcı nüfus) ===")
for lb, D in [("tüm segmentler", S), ("sınıflanmamış kullanıcısı OLMAYAN segmentler", S[~S.un]), ("yalnız Alevi'den sınıflanmamış kullanıcılıları çıkar", S[~((S.tip == "yalnız Alevi") & S.un)])]:
    D = D.reset_index(drop=True); b2, V2 = wfe(D, ["yA", "kar", "lnk", "lpk"], "y", D.km.values)
    print(f"  {lb:52s} [segment {len(D)}, {D.km.sum():.0f} km, ilçe {D.ilce_key.nunique()}]: yalnız Alevi {s(b2, V2, 0)}, karma {s(b2, V2, 1)}")
