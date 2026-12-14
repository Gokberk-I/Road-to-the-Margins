#!/usr/bin/env python3
"""ll23_asfalt_tablolari.py — Tablo 5 ve bağlı sayılar, yeniden kurulan envanter ölçüleriyle (2026-11-19)
Ölçüler (hepsi köy düzeyi, yüzde puan, Alevi bilgisi kullanılmadan kuruldu):
  ROTA   = köyün ilçe merkezine rotası üzerindeki envanter bağlantı yollarının kaplamalı km payı (ll22; tolerans 100 m; 50 ve 150 de)
  ROTA5  = aynı, rotanın köye en yakın 5 km'si
  YAKIN  = köye en yakın köy kuralıyla yazılan bağlantı yolu segmentlerinin kaplamalı km payı (ll21, tam evren)
  YAKIN+ = aynı, köy içi yollar dahil (Tokat, Amasya'da fark eder)
  BEYAN  = envanterin kendi köy bağı (Tokat KOYADI; Erzincan köy kimlikli katman, 24b)
  ESKI   = makalenin önceki Tablo 5'indeki ölçü (surface_panel_multi + Amasya 20)
Model: ölçü ~ Alevi + LL kontrolleri + ilçe FE, ilçe kümeli SE. Örneklem: LL_ORNEKLEM=A.
Kullanım: LL_ORNEKLEM=A PYTHONPATH=/tmp/pylib python3 ll23_asfalt_tablolari.py <repo kökü> > A/ll23_asfalt_A.txt
"""
import sys, os, math, re, unicodedata
import numpy as np, pandas as pd
REPO = os.path.abspath(sys.argv[1]); HK = os.path.join(REPO, "analysis"); sys.path.insert(0, HK)
from ll_ortak import *
d = yukle(REPO); d["il"] = d.ilce_key.str.split("|").str[0]; IL4 = ["TOKAT", "SIVAS", "ERZINCAN", "AMASYA"]
n = lambda D: f"[N={len(D)}, Alevi={int(D.alevi.sum())}, ilçe={D.ilce_key.nunique()}]"
E = pd.read_csv(os.path.join(REPO, "cikti/tam/koy_asfalt_envanter_4il.csv"), dtype={"koy_id": str}); Rt = pd.read_csv(os.path.join(REPO, "cikti/tam/koy_asfalt_rota_4il.csv"), dtype={"koy_id": str})
S = pd.read_csv(os.path.join(REPO, "scripts/scope/tokat_surface/surface_panel_multi.csv")); S["koy_id"] = S.koy_id.astype(str); AM = pd.read_csv(os.path.join(REPO, "cikti/ham/amasya_yol_cbs/amasya_village_surface.csv"), dtype={"koy_id": str})[["koy_id", "pct_paved_c"]].rename(columns={"pct_paved_c": "eski"})
ES = pd.concat([S[S.prov.isin(["Tokat", "Sivas", "Erzincan"])][["koy_id", "pct_paved"]].rename(columns={"pct_paved": "eski"}), AM]).dropna().drop_duplicates("koy_id")
X = d[d.il.isin(IL4)].merge(E.drop(columns="il"), on="koy_id", how="left").merge(Rt.drop(columns="il"), on="koy_id", how="left").merge(ES, on="koy_id", how="left").reset_index(drop=True)
X["env_pay"] = 100 * X.env_km_100 / X.rota_km; X["topr_km"] = X.env_km_100 * (1 - X.pct_100 / 100)
H = pd.read_csv(os.path.join(REPO, "cikti/tam/koy_here_toprak.csv"), dtype={"koy_id": str}).drop_duplicates("koy_id"); X = X.merge(H[["koy_id", "toprak_km", "toprak_pay"]], on="koy_id", how="left")
TR = str.maketrans({"İ": "I", "ı": "I", "i": "I", "Ş": "S", "ş": "S", "Ğ": "G", "ğ": "G", "Ü": "U", "ü": "U", "Ö": "O", "ö": "O", "Ç": "C", "ç": "C", "Â": "A", "â": "A", "Î": "I", "î": "I", "Û": "U", "û": "U"})
def nz(s): s = unicodedata.normalize("NFKD", str(s).translate(TR).upper()); s = "".join(ch for ch in s if not unicodedata.combining(ch)); return re.sub(r"[^A-Z0-9]", "", s)
nv = pd.read_csv(os.path.join(REPO, "cikti/tam/nvi_mahalle_tum.csv"), dtype=str); nv = nv[nv.koy_adi.notna() & (nv.koy_adi != "MERKEZ")].copy(); nv["k"] = nv.il_adi.map(nz) + "|" + nv.ilce_adi.map(nz) + "|" + nv.koy_adi.map(nz)
T = pd.DataFrame({"n_koy": nv[nv.birim_tip == "KÖY"].groupby("k").size()}).join(nv[nv.birim_tip != "KÖY"].groupby("k").size().rename("n_bag")).fillna(0); T = T[T.n_koy == 1]
X["k"] = X.ilce_key.map(lambda s: "|".join(nz(p) for p in s.split("|"))) + "|" + X["name"].map(nz); X = X.merge(T[["n_bag"]], left_on="k", right_index=True, how="left"); X["l_bag"] = np.log1p(X.n_bag)
def sat(lbl, D, y, ek=[], birim=" puan"):
    D = D.dropna(subset=[y] + ek)
    if D.alevi.sum() < 15 or (D.alevi == 0).sum() < 15 or D.ilce_key.nunique() < 4: print(f"  {lbl:34s} {n(D)}: yetersiz"); return
    b, V = feV(D, ["alevi"] + ek + LL, y); print(f"  {lbl:34s} {n(D)}: {yaz(b, V, k=1, birim=birim)} | ham ort. Alevi {D[D.alevi==1][y].mean():.1f} / diğer {D[D.alevi==0][y].mean():.1f}")
def kapsam(y):
    m = X[y].notna().astype(float); Z = X.assign(m=m); b, V = feV(Z, ["alevi"] + LL, "m"); return f"kapsam {int(m.sum())}/{len(X)} (Alevi %{100*Z[Z.alevi==1].m.mean():.0f}, diğer %{100*Z[Z.alevi==0].m.mean():.0f}; ilçe içi fark {yaz(b, V, k=100, birim=' puan')})"
print("dört il, A örneklemi:", n(X))
OLC = [("ROTA (tol 100 m)", "pct_100"), ("ROTA (tol 50 m)", "pct_50"), ("ROTA (tol 150 m)", "pct_150"), ("ROTA5 (köye en yakın 5 km)", "pct5_100"), ("YAKIN (bağlantı yolları)", "pct_paved_c"), ("YAKIN+ (köy içi dahil)", "pct_paved_a"), ("BEYAN (Tokat ad, Erzincan kimlik)", "pct_paved_beyan"), ("ESKI (önceki Tablo 5)", "eski")]
print("\n=== 1. dört il havuzu ===")
for l, y in OLC: sat(l, X, y); print("      " + kapsam(y))
print("\n=== 2. il il ===")
for l, y in OLC:
    print(f" {l}")
    for il in IL4: sat("   " + il, X[X.il == il], y)
print("\n=== 3. nüfus ve dağınıklık ===")
for l, y in [("ROTA", "pct_100"), ("ROTA5", "pct5_100"), ("YAKIN", "pct_paved_c")]:
    Q = X.dropna(subset=[y, "log_pop", "n_bag"]); sat(f"{l}: aynı alt örneklem, kontrolsüz", Q, y); sat(f"{l}: + log nüfus", Q, y, ["log_pop"]); sat(f"{l}: + log nüfus + bağlı", Q, y, ["log_pop", "l_bag"])
print("\n=== 4. rota üzerindeki envanter yolu: miktar ===")
sat("rota km'sinin envanter yolu payı (%)", X, "env_pay"); sat("rotadaki envanter km", X, "env_km_100", birim=" km"); sat("rotadaki kaplamasız envanter km", X, "topr_km", birim=" km")
X["tam"] = np.where(X.pct_100.notna(), 100.0 * (X.pct_100 >= 99.5), np.nan); sat("rotadaki envanter yolu tamamen kaplamalı (%)", X, "tam")
print("\n=== 5. ölçüler ve HERE işareti ===")
for l, y in [("ROTA", "pct_100"), ("ROTA5", "pct5_100"), ("YAKIN", "pct_paved_c"), ("ESKI", "eski")]:
    q = X.dropna(subset=[y, "toprak_pay"]); print(f"  {l}: kaplamasız pay ile HERE toprak payı r={(100 - q[y]).corr(q.toprak_pay):.2f} (n={len(q)}) | süre artığı ile:", end=" ")
    q = X.dropna(subset=[y]); b, V = feV(q, [y, "alevi"] + LL, "ly"); print(f"log süre x100, 10 puan asfalt başına {1000*b[0]:+.2f} (SE {1000*math.sqrt(V[0,0]):.2f}); aynı modelde Alevi {yaz(b, V, 1)}")
print("\n=== 6. süre farkı, dört il ===")
b, V = feV(X, ["alevi"] + LL, "ly"); print(f"  tümü {n(X)}: {yaz(b, V)}")
for l, y in [("ROTA ölçüsü olan", "pct_100"), ("YAKIN ölçüsü olan", "pct_paved_c")]:
    for t, Q in [("var", X[X[y].notna()]), ("yok", X[X[y].isna()])]:
        if Q.alevi.sum() >= 15 and (Q.alevi == 0).sum() >= 15: b, V = feV(Q, ["alevi"] + LL, "ly"); print(f"  {l}: {t} {n(Q)}: {yaz(b, V)}")
        else: print(f"  {l}: {t} {n(Q)}: yetersiz")
