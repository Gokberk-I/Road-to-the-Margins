#!/usr/bin/env python3
"""ll4c_eslestirme.py — ilçe içi bire bir eşleştirme (39'un kuralı) + komşu çiftleri (45'in kuralı), sonuç = log süre / pace (2026-11-19).
Eşleştirme (39): eşleme değişkenleri log kuş uçuşu km ve köy − ilçe merkezi yüksekliği; her biri örneklem içi ilçe-içi SD'ye bölünür, Öklid uzaklık;
  yalnız aynı ilçe içinde, her kontrol bir kez; atama problemi (scipy YOK: kendi Macar algoritması, maliyet = uzaklık eşik içinde, 1e4 dışında
  -> önce eşik içi çift sayısı en çok, sonra toplam uzaklık en az). Eşikler 0.25 / 0.5 (ana) / 1.0 SD ve eşiksiz. Süre eşlemede kullanılmaz.
Tahmin: çift farkı (Alevi − kontrol) ~ sabit [+ çift farkları], sabit = Alevi farkı; SE ilçe-kümeli CR1; p normal yaklaşımı.
  ham | dışsal düz. (lgc, up, down, dem_slope, dem_tri farkları; 39'daki EXO2) | SN düz. (39'un 'ana spec düz.': SN kovaryat farkları) | LL düz. (LL kovaryat farkları)
  Sonuçlar: log süre (x100, %) ve pace (sn/km). TEYİT için duration_s (sn) SN düzeltmeli de.
Örneklem (39 gibi): ll_ortak paneli, köy−merkez yüksekliği eksik olanlar ve gc_km<=0 olanlar çıkarılmış.
Komşu çiftleri (45): her Alevi köyü için aynı ilçede kuş uçuşu (köyden köye) en yakın kontrol; atama problemi; eşik <=2/3/5/10 km; örneklem = ll_ortak paneli (N başlıkta).
Kullanım: PYTHONPATH=/tmp/pylib python3 ll4c_eslestirme.py <repo kökü> > ll4c_cikti.txt"""
import sys, os, math, time
REPO = os.path.abspath(sys.argv[1]); HK = os.path.join(REPO, "analysis"); sys.path.insert(0, HK)
from ll_ortak import *
import numpy as np, pandas as pd
t0 = time.time()

def lsa(cost):
    """dikdörtgen atama (Macar, O(n^2 m), satır başı vektörleştirilmiş). Döner (satırlar, sütunlar) en küçük toplam maliyet, min(n,m) atama."""
    cost = np.asarray(cost, float); n, m = cost.shape; tr = False
    if n > m: cost = cost.T; n, m = m, n; tr = True
    u = np.zeros(n + 1); v = np.zeros(m + 1); p = np.zeros(m + 1, int); way = np.zeros(m + 1, int)
    for i in range(1, n + 1):
        p[0] = i; j0 = 0; minv = np.full(m + 1, np.inf); used = np.zeros(m + 1, bool)
        while True:
            used[j0] = True; i0 = p[j0]; cur = cost[i0 - 1] - u[i0] - v[1:]; free = ~used[1:]
            upd = free & (cur < minv[1:]); mv_ = minv[1:]; mv_[upd] = cur[upd]; wv = way[1:]; wv[upd] = j0
            mv = np.where(free, minv[1:], np.inf); j1 = int(np.argmin(mv)) + 1; delta = mv[j1 - 1]
            u[p[used]] += delta; v[used] -= delta; mv_[free] -= delta; j0 = j1
            if p[j0] == 0: break
        while j0:
            j1 = way[j0]; p[j0] = p[j1]; j0 = j1
    r = np.array([p[j] - 1 for j in range(1, m + 1) if p[j]]); c = np.array([j - 1 for j in range(1, m + 1) if p[j]])
    return (c, r) if tr else (r, c)

d0 = yukle(REPO); d = d0.copy(); d["rel"] = d.village_elev_m - d.district_elev_m
d = d.dropna(subset=["rel"]); d = d[d.gc_km > 0].reset_index(drop=True)
s1 = (d.lgc - d.groupby("ilce_key").lgc.transform("mean")).std(); s2 = (d.rel - d.groupby("ilce_key").rel.transform("mean")).std()
EXO2 = ["lgc", "up", "down", "dem_slope", "dem_tri"]
def match(D, cal, pool=None):
    pairs = []
    for key, ix in D.groupby("ilce_key").indices.items():
        x = D.iloc[ix]; a = x[x.alevi == 1]; c = x[x.alevi == 0]
        if pool is not None: c = c[pool.loc[c.index]]
        if len(a) == 0 or len(c) == 0: continue
        dist = np.sqrt(((a.lgc.values[:, None] - c.lgc.values[None, :]) / s1) ** 2 + ((a.rel.values[:, None] - c.rel.values[None, :]) / s2) ** 2)
        r, k = lsa(np.where(dist <= cal, dist, 1e4) if np.isfinite(cal) else dist)
        for i, j in zip(r, k):
            if dist[i, j] <= cal: pairs.append((a.index[i], c.index[j], dist[i, j], key))
    return pd.DataFrame(pairs, columns=["ia", "ic", "dist", "ilce_key"])
def est(P, D, y, adj):
    dy = D.loc[P.ia, y].values - D.loc[P.ic, y].values; X = np.column_stack([np.ones(len(P))] + [D.loc[P.ia, c].values - D.loc[P.ic, c].values for c in adj])
    XtXi = np.linalg.pinv(X.T @ X); b = XtXi @ (X.T @ dy); u = dy - X @ b; M = np.zeros((X.shape[1],) * 2)
    for _, ix in P.groupby("ilce_key").indices.items():
        s = X[ix].T @ u[ix]; M += np.outer(s, s)
    G, N, K = P.ilce_key.nunique(), len(P), X.shape[1]; V = (G / (G - 1)) * ((N - 1) / (N - K)) * XtXi @ M @ XtXi
    return b[0], math.sqrt(V[0, 0])
def f(t, k=1): return f"{k*t[0]:+7.2f} ({k*t[1]:5.2f}) p={pz(*t):.3f}"
def rapor(lbl, P, D=None, uz=True):
    D = d if D is None else D
    if len(P) < 30: print(f"  {lbl:34s} çift {len(P)} — yetersiz (<30), ölçülmedi"); return
    print(f"  {lbl:34s} çift {len(P):4d}, ilçe {P.ilce_key.nunique():3d}, Alevi köyü {len(P)}, ort. uzaklık {P.dist.mean():.2f}")
    for y, k, u in [("ly", 100, "log süre %"), ("pace", 1, "pace sn/km")]:
        print(f"      {u:11s}: ham {f(est(P, D, y, []), k)} | dışsal düz. {f(est(P, D, y, EXO2), k)} | SN düz. {f(est(P, D, y, SN), k)} | LL düz. {f(est(P, D, y, LL), k)}")
def smd(P, D, c):
    a, k = D.loc[P.ia, c].values, D.loc[P.ic, c].values; return (a.mean() - k.mean()) / math.sqrt((a.var() + k.var()) / 2)
def smd_all(D, c):
    r = D[c] - D.groupby("ilce_key")[c].transform("mean"); a, k = r[D.alevi == 1], r[D.alevi == 0]; return (a.mean() - k.mean()) / math.sqrt((a.var() + k.var()) / 2)

b, V = feV(d0, ["alevi"] + LL, "ly"); b2, V2 = feV(d0, ["alevi"] + LL, "pace"); b3, V3 = feV(d0, ["alevi"] + SN, "duration_s")
print(f"ll4c — eşleştirme | ll_ortak paneli N={len(d0)} (Alevi {int(d0.alevi.sum())}, ilçe {d0.ilce_key.nunique()}); eşleştirme örneklemi (köy−merkez yüksekliği olan, kuş uçuşu>0): N={len(d)} (Alevi {int(d.alevi.sum())}, kontrol {int((d.alevi==0).sum())}, ilçe {d.ilce_key.nunique()}); çıkarılan {len(d0)-len(d)}")
print(f"TEYİT (ll_ortak): log-log {yaz(b, V)} [ref +1.83 (0.47)] | pace {yaz(b2, V2, k=1, birim=' sn/km')} [ref +1.39 (0.36)] | saniye {yaz(b3, V3, k=1, birim=' sn')} [ref +30.39 (13.70)]")
print(f"ilçe-içi SD: log kuş uçuşu km {s1:.3f} (x{math.exp(s1):.2f}), köy−merkez yüksekliği {s2:.0f} m   [39: 0.509, 184 m]")
print("\n=== 0. TEYİT: 39'un sonuçları (macar algoritmasıyla) — beklenen 0.5 SD: 893 çift, 122 ilçe, SN düz. saniye +27.7 (10.9), log +1.84% (p=.002); 0.25: 554/102; 1.0: 1124/130; eşiksiz 1219/130 ===")
M = {}
for cal in [0.25, 0.5, 1.0, np.inf]:
    M[cal] = match(d, cal); P = M[cal]; e = est(P, d, "duration_s", SN); l = est(P, d, "ly", SN)
    print(f"  eşik {cal:>4} SD: çift {len(P):4d}, ilçe {P.ilce_key.nunique():3d} | duration_s SN düz. {e[0]:+6.1f} ({e[1]:.1f}) p={pz(*e):.3f} | ly SN düz. {100*l[0]:+.2f}% (p={pz(*l):.3f})")
print("\n=== 1. Eşleştirme tahminleri (Alevi − kontrol çift farkı; SE ilçe-kümeli) ===")
for cal in [0.25, 0.5, 1.0, np.inf]: rapor(f"eşik {cal} SD" if np.isfinite(cal) else "eşiksiz (tüm olası çiftler)", M[cal])
P = M[0.5]; allA = d[d.alevi == 1]; kept = d.loc[P.ia]
print("\n=== 2. Denge (standartlaştırılmış fark): eşleştirme öncesi (ilçe-içi, tüm örneklem) → sonrası (0.5 SD çiftleri) ===")
for c, nm in [("lgc", "log kuş uçuşu km *"), ("rel", "köy − merkez yüksekliği *"), ("lkm", "LL: log rota km"), ("lkm2", "LL: log rota km^2"), ("lcirc", "LL: log dolambaç"), ("gain_pk", "LL: tırmanış m/km"), ("max_grade_pct", "LL: en dik eğim"), ("turn_deg_per_km", "LL: kıvrım °/km"), ("sharp_per_km", "LL: keskin viraj/km"), ("up", "site: up"), ("down", "site: down"), ("dem_slope", "site: köy noktası eğimi"), ("dem_tri", "site: TRI")]:
    print(f"  {nm:28s} {smd_all(d, c):+.3f} → {smd(P, d, c):+.3f}")
print("  (* eşleme değişkeni)")
print(f"\n=== 3. Kim kaldı (0.5 SD) === eşli Alevi köyü {len(P)} / {len(allA)}; kullanılan kontrol {P.ic.nunique()} (her biri bir kez: {P.ic.is_unique})")
t = pd.DataFrame({"A": allA.groupby("k_il").size(), "eşli": kept.groupby("k_il").size()}).fillna(0).astype(int)
print("  il il (>=10 Alevi köyü):", {k: f"{int(r['eşli'])}/{int(r.A)}" for k, r in t[t.A >= 10].sort_values("A", ascending=False).iterrows()})
print("\n=== 4. Sağlamlık (0.5 SD) ===")
rapor("Sivas hariç", P[~P.ilce_key.str.startswith("SIVAS|")]); rapor("Sivas + Erzincan hariç", P[~P.ilce_key.str.startswith(("SIVAS|", "ERZINCAN|"))])
rapor("Tunceli/Bingöl/Muş (E3) hariç", P[~P.ilce_key.str.startswith(("TUNCELI|", "BINGOL|", "MUS|"))])
rapor("kontrol havuzu: şüpheliler hariç", match(d, 0.5, pool=(d.suspect == 0))); rapor("kontrol havuzu: şüpheli + KS hariç", match(d, 0.5, pool=((d.suspect == 0) & (d.ks == 0))))
print("\n=== 5. Karşılaştırma: FE regresyonu (ly ~ alevi + LL ve pace ~ alevi + LL; ilçe-FE, ilçe-küme) ===")
for lbl, D in [("tam eşleştirme örneklemi", d), ("yalnız eşli köyler (0.5 SD)", d.loc[list(P.ia) + list(P.ic)])]:
    bl, Vl = feV(D, ["alevi"] + LL, "ly"); bp, Vp = feV(D, ["alevi"] + LL, "pace")
    print(f"  {lbl:30s} N={len(D)}, Alevi {int(D.alevi.sum())}, ilçe {D.ilce_key.nunique()} | log {yaz(bl, Vl)} | pace {yaz(bp, Vp, k=1, birim=' sn/km')}")
# ---------------- komşu çiftleri (45)
dn = d0.dropna(subset=["lat", "lon", "gc_km"]).reset_index(drop=True)
def hav(la1, lo1, la2, lo2):
    p = math.pi / 180; a = np.sin((la2 - la1) * p / 2) ** 2 + np.cos(la1 * p) * np.cos(la2 * p) * np.sin((lo2 - lo1) * p / 2) ** 2; return 2 * 6371 * np.arcsin(np.sqrt(a))
def komsu(cap):
    out = []
    for key, ix in dn.groupby("ilce_key").indices.items():
        x = dn.iloc[ix]; a = x[x.alevi == 1]; c = x[x.alevi == 0]
        if len(a) == 0 or len(c) == 0: continue
        D = hav(a.lat.values[:, None], a.lon.values[:, None], c.lat.values[None, :], c.lon.values[None, :]); r, k = lsa(np.where(D <= cap, D, 1e4))
        for i, j in zip(r, k):
            if D[i, j] <= cap: out.append((a.index[i], c.index[j], D[i, j], key))
    return pd.DataFrame(out, columns=["ia", "ic", "dist", "ilce_key"])
print(f"\n=== 6. Komşu çiftleri (45): her Alevi köyü − aynı ilçedeki en yakın kontrol (köyden köye km), her kontrol bir kez; örneklem N={len(dn)} (Alevi {int(dn.alevi.sum())}); 'ort. uzaklık' = çiftin köyler arası km ===")
for cap in [2, 3, 5, 10]:
    P2 = komsu(cap); rapor(f"komşu <= {cap} km", P2, dn)
print(f"\n(süre {time.time()-t0:.0f} sn)")
