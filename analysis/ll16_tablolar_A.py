#!/usr/bin/env python3
"""ll16_tablolar_A.py — makale tablolarının sayıları, simetrik kural örnekleminde (LL_ORNEKLEM=A; 255 olası Alevi kontrol hariç) (2026-11-19)
Tablo 1 ortalamalar, Tablo 2 sütunları (OSRM dahil), kıyaslı duyarlılık, asfalt (genel, il il, nüfus ve dağınıklıkla), HERE işareti,
muhalefet testi (2011 ve 2023), Ek B satırları. Diğer sayılar A/ klasöründeki ll1a–ll4b ve ll10, ll14 çıktılarında.
Kullanım: LL_ORNEKLEM=A PYTHONPATH=/tmp/pylib python3 ll16_tablolar_A.py <repo kökü> > A/ll16_A.txt
"""
import sys, os, math, re, unicodedata
import numpy as np, pandas as pd
REPO = os.path.abspath(sys.argv[1]); HK = os.path.join(REPO, "analysis"); sys.path.insert(0, HK)
from ll_ortak import *
d = yukle(REPO); AT = os.path.join(REPO, "scripts/outcome/access_time"); n = lambda D: f"[N={len(D)}, Alevi={int(D.alevi.sum())}, ilçe={D.ilce_key.nunique()}]"
print("örneklem", n(d), "| iki sınıflı ilçe", int(d.groupby("ilce_key").alevi.nunique().eq(2).sum()), "| il", d.ilce_key.str.split("|").str[0].nunique(), "| nK>=10: Alevi", int(d[d.nK >= 10].alevi.sum()), "| etiketli Kürt-Sünni", int(d.ksd.sum()))
d["dk"] = d.duration_s / 60
print("=== T1 ===")
for c, l in [("dk", "süre dk"), ("km", "rota km"), ("gc_distance_m", "kuş uçuşu m"), ("circuity", "dolambaç"), ("elev_gain_m", "tırmanış m"), ("max_grade_pct", "en dik eğim"), ("turn_deg_per_km", "kıvrım")]:
    print(f"  {l:12s} Alevi {d[d.alevi==1][c].mean():9.2f} | diğer {d[d.alevi==0][c].mean():9.2f} | tümü {d[c].mean():.2f}")
print(f"  nüfus medyan Alevi {d[d.alevi==1]['pop'].median():.0f} | diğer {d[d.alevi==0]['pop'].median():.0f}")
def r2w(D, cols, y):
    g = D.groupby("ilce_key"); yy = (D[y] - g[y].transform("mean")).values; X = np.column_stack([(D[c] - g[c].transform("mean")).values for c in cols]); b = np.linalg.lstsq(X, yy, rcond=None)[0]; return 1 - ((yy - X @ b) ** 2).sum() / (yy ** 2).sum()
print("=== T2 ===")
for l, cols in [("(1) FE", []), ("(2) + mesafe", ["lkm", "lkm2"]), ("(3) + geometri", COV_LL), ("(4) + site = LL", LL)]:
    b, V = feV(d, ["alevi"] + cols, "ly"); print(f"  {l:18s}: {yaz(b, V)} | R² {r2w(d, ['alevi'] + cols, 'ly'):.3f}")
b, V = feV(d, ["alevi"] + LL, "pace"); print(f"  pace: {yaz(b, V, k=1, birim=' sn/km')} | ham ilçe içi exp %{100*(math.exp(feV(d, ['alevi'], 'ly')[0][0])-1):.1f}; ort. süre {d.dk.mean():.1f} dk -> yarım dakika: {d.dk.mean()*60*feV(d, ['alevi'] + LL, 'ly')[0][0]:.0f} sn")
o = pd.read_parquet(os.path.join(AT, "osrm/osrm_headtohead_panel.parquet")); o["koy_id"] = o.koy_id.astype(str)
Y = d.merge(o[["koy_id", "dur_o", "km_o", "circ_o", "turn_o", "sharp_o"]].drop_duplicates("koy_id"), on="koy_id"); Y["lyo"] = np.log(Y.dur_o); Y["lkmo"] = np.log(Y.km_o); Y["lkmo2"] = Y.lkmo ** 2; Y["lcirco"] = np.log(Y.circ_o.clip(lower=1)); Y["lpo"] = Y.lyo - Y.lkmo; Y["lpace"] = Y.ly - Y.lkm; Y["lgc2"] = Y.lgc ** 2
LLO = ["lkmo", "lkmo2", "lcirco", "gain_pk", "max_grade_pct", "turn_o", "sharp_o"] + SITE; EX = ["lgc", "lgc2"] + SITE
b, V = feV(Y, ["alevi"] + LLO, "lyo"); print(f"  (5) OSRM, kendi rota kovaryatları: {yaz(b, V)} | R² {r2w(Y, ['alevi'] + LLO, 'lyo'):.3f} | aynı LL ile: {yaz(*feV(Y, ['alevi'] + LL, 'lyo'))}")
b, V = feV(Y, ["alevi"] + EX, "lpace"); b2, V2 = feV(Y, ["alevi"] + EX, "lpo"); print(f"  dışsal kontrollerle sn/km: Google {yaz(b, V)} | OSRM {yaz(b2, V2)}")
print("=== kıyaslı duyarlılık ===")
def dm(D, c): return (D[c] - D.groupby("ilce_key")[c].transform("mean")).values
def fit(D, cols, y):
    yy = dm(D, y); X = np.column_stack([dm(D, c) for c in cols]); b = np.linalg.lstsq(X, yy, rcond=None)[0]; return b, yy - X @ b
_, uD = fit(d, LL, "alevi"); bF, uY = fit(d, ["alevi"] + LL, "ly")
for lbl, B in [("kıvrım bloğu", ["turn_deg_per_km", "sharp_per_km"]), ("eğim bloğu", ["gain_pk", "max_grade_pct"]), ("site arazisi", SITE), ("rota geometrisi tümü", [c for c in COV_LL if c not in ("lkm", "lkm2")])]:
    X_ = [c for c in LL if c not in B]; r2d = 1 - (fit(d, LL, "alevi")[1] ** 2).sum() / (fit(d, X_, "alevi")[1] ** 2).sum(); r2y = 1 - (fit(d, ["alevi"] + LL, "ly")[1] ** 2).sum() / (fit(d, ["alevi"] + X_, "ly")[1] ** 2).sum()
    bias = math.sqrt(r2y * r2d / (1 - r2d)) * math.sqrt((uY ** 2).sum() / (uD ** 2).sum()); print(f"  {lbl:22s}: -> {100*(bF[0]-bias):+.2f}%")
print("=== asfalt ===")
S = pd.read_csv(os.path.join(REPO, "scripts/scope/tokat_surface/surface_panel_multi.csv")); S["koy_id"] = S.koy_id.astype(str)
A = pd.read_csv(os.path.join(REPO, "cikti/ham/amasya_yol_cbs/amasya_village_surface.csv"), dtype={"koy_id": str})[["koy_id", "pct_paved_c"]].rename(columns={"pct_paved_c": "pct_paved"})
PA = pd.concat([S[S.prov.isin(["Tokat", "Sivas", "Erzincan"])][["koy_id", "pct_paved"]], A]).dropna().drop_duplicates("koy_id"); M = d.merge(PA, on="koy_id"); M["il"] = M.ilce_key.str.split("|").str[0]
b, V = feV(M, ["alevi"] + LL, "pct_paved"); print(f"  dört il {n(M)}: {yaz(b, V, k=1, birim=' puan')} | ham Alevi %{M[M.alevi==1].pct_paved.mean():.0f} / diğer %{M[M.alevi==0].pct_paved.mean():.0f}")
for il, x in M.groupby("il"): b, V = feV(x, ["alevi"] + LL, "pct_paved"); print(f"    {il:9s} {n(x)}: {yaz(b, V, k=1, birim=' puan')}")
TR = str.maketrans({"İ": "I", "ı": "I", "i": "I", "Ş": "S", "ş": "S", "Ğ": "G", "ğ": "G", "Ü": "U", "ü": "U", "Ö": "O", "ö": "O", "Ç": "C", "ç": "C", "Â": "A", "â": "A", "Î": "I", "î": "I", "Û": "U", "û": "U"})
def nz(s): s = unicodedata.normalize("NFKD", str(s).translate(TR).upper()); s = "".join(ch for ch in s if not unicodedata.combining(ch)); return re.sub(r"[^A-Z0-9]", "", s)
nv = pd.read_csv(os.path.join(REPO, "cikti/tam/nvi_mahalle_tum.csv"), dtype=str); nv = nv[nv.koy_adi.notna() & (nv.koy_adi != "MERKEZ")].copy(); nv["k"] = nv.il_adi.map(nz) + "|" + nv.ilce_adi.map(nz) + "|" + nv.koy_adi.map(nz)
T = pd.DataFrame({"n_koy": nv[nv.birim_tip == "KÖY"].groupby("k").size()}).join(nv[nv.birim_tip != "KÖY"].groupby("k").size().rename("n_bag")).fillna(0); T = T[T.n_koy == 1]
M["k"] = M.ilce_key.map(lambda s: "|".join(nz(p) for p in s.split("|"))) + "|" + M["name"].map(nz); M = M.merge(T[["n_bag"]], left_on="k", right_index=True, how="left"); M["l_bag"] = np.log1p(M.n_bag)
Q = M[M.n_bag.notna() & M.log_pop.notna()]; b, V = feV(Q, ["alevi", "log_pop", "l_bag"] + LL, "pct_paved"); print(f"  + log nüfus + bağlı {n(Q)}: {yaz(b, V, k=1, birim=' puan')}")
H = pd.read_csv(os.path.join(REPO, "cikti/tam/koy_here_toprak.csv"), dtype={"koy_id": str}).drop_duplicates("koy_id"); Z = d.merge(H, on="koy_id"); Z["hv"] = 100 * (Z.toprak_km > 0.2)
b, V = feV(Z, ["alevi"] + LL, "hv"); print(f"=== HERE toprak var {n(Z)}: {yaz(b, V, k=1, birim=' puan')} | envanterle r={M.merge(H, on='koy_id').assign(u=lambda x: 100 - x.pct_paved).u.corr(M.merge(H, on='koy_id').toprak_pay):.2f}")
print("=== muhalefet testi ===")
v = pd.read_csv(os.path.join(REPO, "cikti/tam/koy_oy_2011_2023.csv"), dtype={"koy_id": str}).drop_duplicates("koy_id"); need = [c for c in ["chp23"] if c not in d.columns]; W0 = d.merge(v[["koy_id"] + need], on="koy_id", how="left") if need else d.copy()
for yr, col in [("2011", "chp11"), ("2023", "chp23")]:
    W0[col] = pd.to_numeric(W0[col], errors="coerce")
    for th in [30, 20, 40, 50]:
        W = W0[W0[col].notna()].copy(); W["cs"] = ((W.alevi == 0) & (W[col] >= th)).astype(float); b, V = feV(W, ["alevi", "cs"] + LL, "ly"); df, se, p = fark(b, V, 0, 1)
        print(f"  {yr} CHP>={th}: [N={len(W)}, Alevi={int(W.alevi.sum())}, CHP'li={int(W.cs.sum())} ({W[W.cs==1].ilce_key.nunique()} ilçe)] Alevi {yaz(b, V, 0)} | CHP'li {yaz(b, V, 1)} | fark {df:+.2f} (SE {se:.2f}, p={p:.3f})")
print("=== Ek B ==="); b, V = feV(d[d.ksd == 0], ["alevi"] + LL, "ly"); print(f"  etiketli Kürt-Sünni köyler hariç {n(d[d.ksd==0])}: {yaz(b, V)}")
