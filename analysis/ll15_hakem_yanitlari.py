#!/usr/bin/env python3
"""ll15_hakem_yanitlari.py — taslağa gelen iki değerlendirmenin veriyle yoklanması (2026-11-19)

1) OSRM (OSM yol sınıfına göre hız atayan router) süresiyle aynı spec: Alevi farkı sınıf-varsayılan sürede de var mı; Google süresi
   OSRM süresi kontrol edilince ne kalıyor. Kaynak: scripts/outcome/access_time/osrm/osrm_headtohead_panel.parquet (dur_o, km_o, …).
2) Oster δ* log sn/km üzerinde (mesafenin mekanik R²'si olmadan); yaklaşık formül, ilçe-içi R².
3) Cinelli–Hazlett gayriresmî kıyas: gözlenen kovaryat blokları kadar güçlü bir karıştırıcının yanlılığı (kD=kY=1; resmî sınır değil).
4) Kürt karşılaştırması Nişanyan etiketi yerine oy ile: 2011 bağımsız (BDP destekli) ve 2023 YSP payı; suspect kontroller hariç.
5) Az kontrollü ilçeler (nK<10). 6) OSM bağlantı yolu sınıfı (osm_surface/osm_connectors.csv) ve süre farkıyla ilişkisi.
Tahmin: log-log (LL), ilçe FE, ilçe-kümeli CR1 SE. Kullanım: PYTHONPATH=/tmp/pylib python3 ll15_hakem_yanitlari.py <repo kökü>
"""
import sys, os, math
import numpy as np, pandas as pd
REPO = os.path.abspath(sys.argv[1]); HK = os.path.join(REPO, "analysis"); sys.path.insert(0, HK)
from ll_ortak import *
d = yukle(REPO); AT = os.path.join(REPO, "scripts/outcome/access_time")
o = pd.read_parquet(os.path.join(AT, "osrm/osrm_headtohead_panel.parquet")); o["koy_id"] = o.koy_id.astype(str)
Y = d.merge(o[["koy_id", "dur_o", "km_o", "circ_o", "turn_o", "sharp_o"]].drop_duplicates("koy_id"), on="koy_id"); Y = Y[(Y.dur_o > 0) & (Y.km_o > 0)].copy()
Y["lyo"] = np.log(Y.dur_o); Y["lkmo"] = np.log(Y.km_o); Y["lkmo2"] = Y.lkmo ** 2; Y["lcirco"] = np.log(Y.circ_o.clip(lower=1)); Y["lpo"] = Y.lyo - Y.lkmo; Y["lpace"] = Y.ly - Y.lkm
LLO = ["lkmo", "lkmo2", "lcirco", "gain_pk", "max_grade_pct", "turn_o", "sharp_o"] + SITE
n = lambda D: f"[N={len(D)}, Alevi={int(D.alevi.sum())}, ilçe={D.ilce_key.nunique()}]"
print("=== 1. OSRM (sınıf-varsayılan hız) ile aynı test ===", n(Y), f"| r(log Google süre, log OSRM süre)={Y.ly.corr(Y.lyo):.3f}; rota km oranı OSRM/Google medyan {(Y.km_o/Y.km).median():.3f}, |fark|<%2 olan %{100*((Y.km_o/Y.km-1).abs()<0.02).mean():.0f}")
b, V = feV(Y, ["alevi"] + LL, "ly"); print(f"  Google süresi, LL                                   : Alevi {yaz(b, V)}")
b, V = feV(Y, ["alevi"] + LL, "lyo"); print(f"  OSRM süresi, aynı LL (Google rota kovaryatları)     : Alevi {yaz(b, V)}")
b, V = feV(Y, ["alevi"] + LLO, "lyo"); print(f"  OSRM süresi, OSRM'in kendi rota kovaryatları        : Alevi {yaz(b, V)}")
b, V = feV(Y, ["alevi", "lyo"] + LL, "ly"); print(f"  Google süresi, log OSRM süresi kontrol edilince     : Alevi {yaz(b, V)} | log OSRM süresi {yaz(b, V, 1, k=1, birim='')}")
b, V = feV(Y, ["alevi", "lyo"] + LL + ["lkmo", "lkmo2"], "ly"); print(f"  Google süresi, log OSRM süresi + OSRM km            : Alevi {yaz(b, V)}")
Y["dly"] = Y.ly - Y.lyo; b, V = feV(Y, ["alevi"] + LL, "dly"); print(f"  log(Google süre / OSRM süre), LL                    : Alevi {yaz(b, V)}")
S = Y[(Y.km_o / Y.km - 1).abs() < 0.02]; b, V = feV(S, ["alevi"] + LL, "ly"); b2, V2 = feV(S, ["alevi"] + LL, "lyo"); b3, V3 = feV(S, ["alevi"] + LL, "dly"); print(f"  rotası aynı olan köyler (km farkı <%2) {n(S)}: Google {yaz(b, V)} | OSRM {yaz(b2, V2)} | Google/OSRM {yaz(b3, V3)}")
EX = ["lgc", "lgc2"] + SITE; Y["lgc2"] = Y.lgc ** 2
b, V = feV(Y, ["alevi"] + EX, "lpace"); b2, V2 = feV(Y, ["alevi"] + EX, "lpo"); print(f"  yalnız dışsal kontrollerle log sn/km: Google {yaz(b, V)} | OSRM {yaz(b2, V2)}")
def dm(D, c): return (D[c] - D.groupby("ilce_key")[c].transform("mean")).values
def fit(D, cols, y):
    yy = dm(D, y); X = np.column_stack([dm(D, c) for c in cols]) if cols else np.zeros((len(D), 0)); 
    if X.shape[1] == 0: return np.array([]), yy, 0.0
    b = np.linalg.lstsq(X, yy, rcond=None)[0]; u = yy - X @ b; return b, u, 1 - (u ** 2).sum() / (yy ** 2).sum()
print("\n=== 2. Oster δ* (yaklaşık formül, ilçe-içi R²): mesafenin mekanik R²'si olmadan ===")
for lbl, y, base, full in [("log süre, taban yalnız FE", "ly", [], LL), ("log sn/km, taban yalnız FE", "lpace", [], LL), ("log sn/km, taban FE + log km", "lpace", ["lkm", "lkm2"], LL)]:
    b0, _, r0 = fit(d.assign(lpace=d.ly - d.lkm), ["alevi"] + base, y); b1, _, r1 = fit(d.assign(lpace=d.ly - d.lkm), ["alevi"] + full, y)
    for rm in [1.0, min(1.0, 1.3 * r1)]:
        dl = b1[0] * (r1 - r0) / ((b0[0] - b1[0]) * (rm - r1)) if (b0[0] - b1[0]) * (rm - r1) != 0 else float("nan"); print(f"  {lbl:30s}: β° {100*b0[0]:+.2f} → β~ {100*b1[0]:+.2f} | R° {r0:.3f} → R~ {r1:.3f} | Rmax {rm:.3f}: δ* ≈ {dl:+.2f}")
print("\n=== 3. Cinelli–Hazlett kıyas: gözlenen kovaryat blokları kadar güçlü bir karıştırıcı (gayriresmî kıyas, kD=kY=1) ===")
_, uD, _ = fit(d, LL, "alevi"); bF, uY, _ = fit(d, ["alevi"] + LL, "ly"); N = len(d); G = d.ilce_key.nunique(); K = len(LL) + 1; sdr = math.sqrt((uY ** 2).sum() / (N - G - K)) / math.sqrt((uD ** 2).sum()); print(f"  tahmin {100*bF[0]:+.2f}%; Alevi'nin sonuçla kısmi R² %{100*(1 - (uY**2).sum() / (fit(d, LL, 'ly')[1]**2).sum()):.2f}")
for lbl, B in [("kıvrım bloğu (kıvrım, keskin viraj)", ["turn_deg_per_km", "sharp_per_km"]), ("eğim bloğu (tırmanış/km, en dik eğim)", ["gain_pk", "max_grade_pct"]), ("köy sitesi arazisi (4 değişken)", SITE), ("dolambaç", ["lcirc"]), ("rota geometrisi tümü (mesafe hariç)", [c for c in COV_LL if c not in ("lkm", "lkm2")]), ("mesafe (log km, karesi)", ["lkm", "lkm2"])]:
    X_ = [c for c in LL if c not in B]; _, u0, _ = fit(d, X_, "alevi"); _, u1, _ = fit(d, LL, "alevi"); r2d = 1 - (u1 ** 2).sum() / (u0 ** 2).sum()
    _, v0, _ = fit(d, ["alevi"] + X_, "ly"); _, v1, _ = fit(d, ["alevi"] + LL, "ly"); r2y = 1 - (v1 ** 2).sum() / (v0 ** 2).sum()
    bias = math.sqrt(r2y * r2d / (1 - r2d)) * math.sqrt((uY ** 2).sum() / (uD ** 2).sum()); bx, _, _ = fit(d, ["alevi"] + X_, "ly")
    print(f"  {lbl:38s}: Alevi ile kısmi R² %{100*r2d:5.2f} | sonuçla kısmi R² %{100*r2y:5.1f} | aynı güçte karıştırıcının yanlılığı ±{100*bias:.2f} puan → {100*(bF[0]-bias):+.2f}% | bu blok çıkarılınca tahmin {100*bx[0]:+.2f}%")
print("\n=== 4. Kürt karşılaştırması oy ile (2011 bağımsız = BDP destekli; 2023 YSP), suspect olmayan köyler ===")
v = pd.read_csv(os.path.join(REPO, "cikti/tam/koy_oy_2011_2023.csv"), dtype={"koy_id": str}).drop_duplicates("koy_id")
need = [c for c in ["ind11", "ysp23", "gec11", "gec23"] if c not in d.columns]
Z = d.merge(v[["koy_id"] + need], on="koy_id", how="left") if need else d.copy(); Z = Z[Z.suspect == 0].copy()
for c in ["ind11", "ysp23", "gec11", "gec23", "chp11"]: Z[c] = pd.to_numeric(Z[c], errors="coerce")
print(f"  ölçek: chp11 ort {Z.chp11.mean():.1f} max {Z.chp11.max():.1f} | ind11 ort {Z.ind11.mean():.2f} max {Z.ind11.max():.1f} | ysp23 ort {Z.ysp23.mean():.2f} max {Z.ysp23.max():.1f} | gec11 ort {Z.gec11.mean():.0f}")
Z["pi11"] = Z.ind11 if Z.ind11.max() <= 100.5 else 100 * Z.ind11 / Z.gec11; Z["py23"] = Z.ysp23 if Z.ysp23.max() <= 100.5 else 100 * Z.ysp23 / Z.gec23
for lbl, col, th in [("2011 bağımsız >= %30", "pi11", 30), ("2011 bağımsız >= %50", "pi11", 50), ("2023 YSP >= %30", "py23", 30), ("2023 YSP >= %50", "py23", 50)]:
    W = Z[Z[col].notna()].copy(); W["kv"] = ((W.alevi == 0) & (W[col] >= th)).astype(float)
    b, V = feV(W, ["alevi", "kv"] + LL, "ly"); df, se, p = fark(b, V, 0, 1); print(f"  {lbl:22s} [N={len(W)}; Alevi {int(W.alevi.sum())}; Kürt-oylu Alevi olmayan {int(W.kv.sum())} ({W[W.kv==1].ilce_key.nunique()} ilçe); Nişanyan KS ile örtüşme %{100*W[W.kv==1].ksd.mean():.0f}]: Alevi {yaz(b, V, 0)} | Kürt-oylu {yaz(b, V, 1)} | fark {df:+.2f} (SE {se:.2f}, p={p:.3f})")
print("\n=== 5. Az kontrollü ilçeler (nK<10) ==="); L = d[d.nK < 10]; L2 = L[L.groupby("ilce_key").alevi.transform("nunique") > 1]
b, V = feV(L2, ["alevi"] + LL, "ly"); print(f"  ilçe FE tahmini, nK<10 ve iki sınıflı ilçeler {n(L2)}: Alevi {yaz(b, V)} | nK<10 ilçelerdeki Alevi köyü {int(L.alevi.sum())}, bunların E3'te olanı {int(L[L.ilce_key.str.split('|').str[0].isin(E3)].alevi.sum())}")
print("\n=== 6. OSM bağlantı yolu sınıfı (osm_connectors.csv) ===")
oc = pd.read_csv(os.path.join(AT, "osm_surface/osm_connectors.csv")); oc["koy_id"] = oc.koy_id.astype(str); hc = [c for c in ["connector_highway_class", "connector_highway", "highway"] if c in oc.columns]
print("  sütunlar:", list(oc.columns)[:14])
if hc:
    Q = d.merge(oc.drop_duplicates("koy_id")[["koy_id", hc[0]]], on="koy_id", how="left"); Q = Q[Q[hc[0]].notna()].copy(); print("  sınıf dağılımı:", Q[hc[0]].value_counts().head(8).to_dict(), n(Q))
    Q["dusuk"] = 100 * Q[hc[0]].isin(["track", "unclassified", "residential", "service", "path", "living_street", "road"]).astype(float); Q["track"] = 100 * (Q[hc[0]] == "track").astype(float)
    for lbl, y in [("bağlantı yolu düşük sınıf (track/unclassified/residential…)", "dusuk"), ("bağlantı yolu 'track'", "track")]:
        b, V = feV(Q, ["alevi"] + LL, y); print(f"  {lbl}: Alevi {yaz(b, V, k=1, birim=' puan')} [ort. Alevi %{Q[Q.alevi==1][y].mean():.0f} / kontrol %{Q[Q.alevi==0][y].mean():.0f}]")
    Q["ust"] = 100 * Q[hc[0]].isin(["tertiary", "secondary", "primary", "trunk", "motorway", "tertiary_link", "secondary_link", "primary_link"]).astype(float)
    b, V = feV(Q, ["alevi"] + LL, "ust"); print(f"  bağlantı yolu tertiary ve üstü: Alevi {yaz(b, V, k=1, birim=' puan')} [ort. Alevi %{Q[Q.alevi==1].ust.mean():.0f} / kontrol %{Q[Q.alevi==0].ust.mean():.0f}]")
    Q2 = Q.merge(o[["koy_id", "dur_o"]].drop_duplicates("koy_id"), on="koy_id"); Q2["lyo"] = np.log(Q2.dur_o); Q2["dusukf"] = Q2.dusuk / 100
    b0, V0 = feV(Q2, ["alevi"] + LL, "ly"); b1, V1 = feV(Q2, ["alevi", "dusukf"] + LL, "ly"); print(f"  Google süresi, bağlantı sınıfı eklenince {n(Q2)}: Alevi {yaz(b0, V0)} -> {yaz(b1, V1)} | düşük sınıf katsayısı {yaz(b1, V1, 1)}")
    b0, V0 = feV(Q2, ["alevi"] + LL, "lyo"); b1, V1 = feV(Q2, ["alevi", "dusukf"] + LL, "lyo"); print(f"  OSRM süresi, bağlantı sınıfı eklenince: Alevi {yaz(b0, V0)} -> {yaz(b1, V1)} | düşük sınıf katsayısı {yaz(b1, V1, 1)}")
