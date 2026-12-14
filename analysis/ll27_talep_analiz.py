#!/usr/bin/env python3
"""ll27_talep_analiz.py — yolun kullanım talebi kontrol edilince asfalt ve süre farkı (2026-11-19)
Girdi: ll26 çıktıları (köyün yolunu kullanan köy sayısı ve nüfusu, yalnız o köyün kullandığı uç, segment x köy tablosu), ll22 rota asfalt ölçüsü.
1. Alevi köylerinin yolları daha mı az kullanılıyor (betimsel + ilçe içi fark)
2. Asfalt farkı (dört il) talep kontrolleriyle
3. Yalnız köyün kendi kullandığı uçta asfalt
4. Her envanter segmenti bir kez: kaplamalı mı ~ kullanıcı köyler içinde Alevi payı + talep
5. Asfalt: illeri sırayla dışarıda bırak
6. Süre farkı (34 il) talep kontrolleriyle
Model: ilçe FE, ilçe kümeli SE; köy düzeyinde LL kontrolleri. Kullanım: LL_ORNEKLEM=A PYTHONPATH=/tmp/pylib python3 ll27_talep_analiz.py <repo kökü> > A/ll27_talep_A.txt
"""
import sys, os, math
import numpy as np, pandas as pd
REPO = os.path.abspath(sys.argv[1]); HK = os.path.join(REPO, "analysis"); sys.path.insert(0, HK); J = lambda *a: os.path.join(REPO, *a)
from ll_ortak import *
d = yukle(REPO); d["il"] = d.ilce_key.str.split("|").str[0]; IL4 = ["TOKAT", "SIVAS", "ERZINCAN", "AMASYA"]; n = lambda D: f"[N={len(D)}, Alevi={int(D.alevi.sum())}, ilçe={D.ilce_key.nunique()}]"
T = pd.read_csv(J("cikti/tam/koy_yol_talebi.csv"), dtype={"koy_id": str}); Rt = pd.read_csv(J("cikti/tam/koy_asfalt_rota_4il.csv"), dtype={"koy_id": str})[["koy_id", "pct_100", "pct5_100", "env_km_100"]]
d = d.merge(T.drop(columns=["il", "rota_km"]), on="koy_id", how="left").merge(Rt, on="koy_id", how="left"); d["ln5"] = np.log(d.n5); d["lpop5"] = np.log(d.pop5.clip(lower=1)); d["loz"] = np.log1p(d.ozel_km); d["gecis"] = 100.0 * (d.ozel_km < 0.1)
def wfe(D, cols, y, w=None, fe="ilce_key", cl="ilce_key"):
    w = np.ones(len(D)) if w is None else np.asarray(w, float); g = D[fe].values
    def dmw(v): return v - pd.Series(v * w).groupby(g).transform("sum").values / pd.Series(w).groupby(g).transform("sum").values
    yy = dmw(D[y].values.astype(float)); Z = np.column_stack([dmw(D[c].values.astype(float)) for c in cols]); A = np.linalg.pinv((Z * w[:, None]).T @ Z); b = A @ (Z * w[:, None]).T @ yy; e = yy - Z @ b
    sc = pd.DataFrame(Z * (w * e)[:, None]).groupby(D[cl].values).sum().values; G = len(sc); return b, A @ (sc.T @ sc) @ A * G / (G - 1)
def s(b, V, i=0, k=1): se = math.sqrt(V[i, i]); return f"{k*b[i]:+.2f} (SE {k*se:.2f}, p={pz(b[i], se):.3f})"
print("=== 1. Alevi köylerinin yolu daha mı az kullanılıyor ===")
for lbl, D in [("34 il", d), ("dört il", d[d.il.isin(IL4)])]:
    D = D.dropna(subset=["n5"]); print(f"  {lbl} {n(D)}")
    for y, l, k in [("n5", "ilk 5 km'yi kullanan köy sayısı", 1), ("pop5", "ilk 5 km'yi kullanan nüfus", 1), ("ozel_km", "yalnız köyün kullandığı uç, km", 1), ("gecis", "başka köyün yolu üzerinde olan köy, %", 1), ("ln5", "log kullanıcı köy", 100), ("lpop5", "log kullanıcı nüfus", 100)]:
        b, V = feV(D, ["alevi"] + LL, y); print(f"    {l:36s} ort. Alevi {D[D.alevi==1][y].mean():8.2f} | diğer {D[D.alevi==0][y].mean():8.2f} | ilçe içi fark (LL) {s(b, V, 0, k)}")
print("\n=== 2. asfalt farkı (dört il, puan) talep kontrolleriyle ===")
X = d[d.il.isin(IL4)]
for y, l in [("pct5_100", "köye en yakın 5 km"), ("pct_100", "rota tamamı")]:
    Q = X.dropna(subset=[y, "ln5", "lpop5", "log_pop"]); print(f"  {l} {n(Q)}")
    for lb, ek in [("LL", []), ("+ log kullanıcı nüfus", ["lpop5"]), ("+ log kullanıcı nüfus + log kullanıcı köy", ["lpop5", "ln5"]), ("+ ... + özel uç km + geçiş köyü", ["lpop5", "ln5", "loz", "gecis"]), ("+ ... + köyün kendi log nüfusu", ["lpop5", "ln5", "loz", "gecis", "log_pop"])]:
        b, V = feV(Q, ["alevi"] + ek + LL, y); ekst = "" if not ek else " | log kullanıcı nüfus katsayısı " + s(b, V, 1)
        print(f"    {lb:44s} Alevi {s(b, V)}{ekst}")
print("\n=== 3. yalnız köyün kendi kullandığı uçta asfalt (uçta envanterle çakışan >= 0.3 km) ===")
Q = X.dropna(subset=["ozel_pct"]); print(f"  ucu ölçülebilen köy {n(Q)} | ortalama asfalt payı Alevi %{Q[Q.alevi==1].ozel_pct.mean():.0f}, diğer %{Q[Q.alevi==0].ozel_pct.mean():.0f} | uç uzunluğu ort. Alevi {Q[Q.alevi==1].ozel_km.mean():.1f} km, diğer {Q[Q.alevi==0].ozel_km.mean():.1f} km")
for lb, ek in [("LL", []), ("+ uç uzunluğu", ["loz"]), ("+ uç uzunluğu + köy nüfusu", ["loz", "log_pop"])]:
    Q2 = Q.dropna(subset=ek); b, V = feV(Q2, ["alevi"] + ek + LL, "ozel_pct"); print(f"    {lb:30s} {n(Q2)}: Alevi {s(b, V)}")
print("\n=== 4. her envanter segmenti bir kez (dört il; sonuç: kaplamalı = 100, değil = 0) ===")
SG = pd.read_csv(J("cikti/tam/envanter_segment_4il.csv")); PR = pd.read_csv(J("cikti/tam/envanter_segment_koy_4il.csv"), dtype={"koy_id": str}); pp = pd.read_parquet(J("scripts/outcome/access_time/allvillage_stratumA_logpop_panel.parquet"))[["koy_id", "pop"]]; pp["koy_id"] = pp.koy_id.astype(str)
PR = PR.merge(pp.drop_duplicates("koy_id"), on="koy_id", how="left").merge(d[["koy_id", "alevi", "ilce_key"]], on="koy_id", how="left"); PR["pop"] = PR["pop"].fillna(PR["pop"].median()); PR["sinif"] = PR.alevi.notna()
g = PR.groupby(["il", "sid"]); S = pd.DataFrame({"n_kul": g.size(), "pop_kul": g["pop"].sum(), "n_sinif": g.sinif.sum(), "n_alevi": g.alevi.sum(), "pos": g.pos_km.mean()}).reset_index()
ik = PR[PR.sinif].sort_values("ortak_km", ascending=False).drop_duplicates(["il", "sid"])[["il", "sid", "ilce_key"]]; S = S.merge(ik, on=["il", "sid"]).merge(SG, on=["il", "sid"]); S = S[S.n_sinif > 0].copy(); S["pay"] = S.n_alevi / S.n_sinif; S["y"] = 100 * S.paved; S["lnk"] = np.log(S.n_kul); S["lpk"] = np.log(S.pop_kul.clip(lower=1)); S["lkm"] = np.log(S.km); S["lpos"] = np.log1p(S.pos)
S = S.replace([np.inf, -np.inf], np.nan).dropna(subset=["y", "pay", "lnk", "lpk", "lkm", "lpos", "km"]).reset_index(drop=True)
S["tip"] = np.where(S.pay == 1, "yalnız Alevi", np.where(S.pay == 0, "yalnız diğer", "karma")); print(f"  rotalarca kullanılan ve en az bir sınıflı köyü olan segment {len(S)} ({S.km.sum():.0f} km), ilçe {S.ilce_key.nunique()}")
for t, x in S.groupby("tip"): print(f"    {t:13s}: segment {len(x):4d}, {x.km.sum():5.0f} km | kaplamalı km payı %{100*(x.km*x.paved).sum()/x.km.sum():.0f} | kullanıcı köy ort. {x.n_kul.mean():.1f}, kullanıcı nüfus ort. {x.pop_kul.mean():.0f} | köylere uzaklık ort. {x.pos.mean():.1f} km")
S["yA"] = (S.tip == "yalnız Alevi").astype(float); S["kar"] = (S.tip == "karma").astype(float)
for wl, w in [("km ağırlıklı", S.km.values), ("ağırlıksız", None)]:
    print(f"  {wl}:")
    for lb, ek in [("ilçe FE", []), ("+ log kullanıcı köy + log kullanıcı nüfus", ["lnk", "lpk"]), ("+ ... + köylere uzaklık + segment uzunluğu", ["lnk", "lpk", "lpos", "lkm"])]:
        b, V = wfe(S, ["pay"] + ek, "y", w); b2, V2 = wfe(S, ["yA", "kar"] + ek, "y", w); print(f"    {lb:44s} Alevi payı (0→1) {s(b, V)} | yalnız Alevi {s(b2, V2, 0)}, karma {s(b2, V2, 1)}  [referans: yalnız diğer]")
Sn = S[S.pos <= 5]; print(f"  köylere 5 km'den yakın segmentler ({len(Sn)}, {Sn.km.sum():.0f} km), km ağırlıklı:")
for lb, ek in [("ilçe FE", []), ("+ talep + uzaklık + uzunluk", ["lnk", "lpk", "lpos", "lkm"])]:
    b, V = wfe(Sn, ["pay"] + ek, "y", Sn.km.values); print(f"    {lb:44s} Alevi payı (0→1) {s(b, V)}")
S1 = S[S.n_kul == 1]; b, V = wfe(S1, ["pay", "lpk", "lpos", "lkm"], "y", S1.km.values); print(f"  tek köyün kullandığı segmentler ({len(S1)}, {S1.km.sum():.0f} km), km ağırlıklı, + köy nüfusu + uzaklık + uzunluk: Alevi {s(b, V)}")
print("\n=== 5. asfalt: illeri sırayla dışarıda bırak (köy düzeyi, LL) ===")
for y, l in [("pct5_100", "köye en yakın 5 km"), ("pct_100", "rota tamamı")]:
    Q = X.dropna(subset=[y]); print(f"  {l}: " + " | ".join(f"{il} hariç {s(*feV(Q[Q.il != il], ['alevi'] + LL, y))}" for il in IL4))
    b, V = feV(Q, ["alevi"] + LL, y, cl="il"); print(f"      il kümeli SE (4 küme, yalnız gösterim): {s(b, V)}")
print("\n=== 6. süre farkı (34 il; log süre x100) talep kontrolleriyle ===")
Q = d.dropna(subset=["ln5", "lpop5"])
for lb, ek in [("LL", []), ("+ log kullanıcı nüfus + log kullanıcı köy", ["lpop5", "ln5"]), ("+ ... + özel uç km + geçiş köyü", ["lpop5", "ln5", "loz", "gecis"])]:
    b, V = feV(Q, ["alevi"] + ek + LL, "ly"); print(f"  {lb:44s} {n(Q)}: Alevi {s(b, V, 0, 100)}" + ("" if not ek else f" | log kullanıcı nüfus {s(b, V, 1, 100)}"))
Q = Q.dropna(subset=["log_pop"]); b, V = feV(Q, ["alevi", "lpop5", "ln5", "loz", "gecis", "log_pop"] + LL, "ly"); print(f"  + ... + köyün kendi log nüfusu               {n(Q)}: Alevi {s(b, V, 0, 100)}")
