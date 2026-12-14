#!/usr/bin/env python3
"""ll24_komsu_tanimi.py — komşu çifti tanımının tanısı ve rota tabanlı tanım (2026-11-19)
Mevcut tanım (ll4c bölüm 6): her Alevi köyü, aynı ilçedeki kuş uçuşu en yakın karşılaştırma köyüyle eşlenir; her kontrol bir kez
(atama problemi); eşik 2/3/5/10 km.
Sorular: (1) eşlenen kontrol gerçekten en yakın olan mı, kaç Alevi köyü dışarıda kalıyor; (2) çiftler rotalarının ne kadarını paylaşıyor;
(3) fark çift tipine göre değişiyor mu: aynı yol üzerinde (iç içe / çatal) ve ayrı yollarda; (4) aynı yolu paylaşan çiftlerde yalnız
paylaşılmayan uç kısım (kuyruk) üzerinden tahmin.
Rota paylaşımı: iki köyün Google rotası 50 m aralıkla noktalanır; bir rotanın, diğer rotaya 50 m'den yakın noktalarının uzunluğu = ortak km.
kuyruk = rota km − ortak km. Tipler: iç içe = bir köyün kuyruğu <= 0.5 km (öbür köyün yolu üzerinde); çatal = iki kuyruk da > 0.5 km ve ortak
kısım kısa rotanın en az yarısı; ayrı yol = ortak kısım kısa rotanın yarısından az.
Kullanım: LL_ORNEKLEM=A PYTHONPATH=/tmp/pylib python3 ll24_komsu_tanimi.py <repo kökü> > A/ll24_komsu_A.txt
"""
import sys, os, math, runpy, io, contextlib
import numpy as np, pandas as pd
REPO = os.path.abspath(sys.argv[1]); HK = os.path.join(REPO, "analysis"); AT = os.path.join(REPO, "scripts/outcome/access_time")
with contextlib.redirect_stdout(io.StringIO()):
    g = runpy.run_path(os.path.join(HK, "ll4c_eslestirme.py"), run_name="ll4c"); g22 = runpy.run_path(os.path.join(HK, "ll22_rota_envanter.py"), run_name="ll22")
dn, komsu, est, LL, hav, pz, coz, yogun = g["dn"], g["komsu"], g["est"], g["LL"], g["hav"], g["pz"], g22["coz"], g22["yogunlastir"]
pol = pd.concat([pd.read_parquet(os.path.join(AT, f), columns=["koy_id", "polyline"]) for f in ["access_control_stratumA.parquet", "access_treatment_relaxed.parquet"]]); pol["koy_id"] = pol.koy_id.astype(str); pol = pol.dropna().drop_duplicates("koy_id").set_index("koy_id").polyline
TOL = 0.05; _r = {}
def rota(i):
    if i not in _r:
        r = dn.loc[i]; ll = np.array(coz(pol[str(r.koy_id)]), float)
        if math.hypot((ll[-1, 1] - r.lon) * 85, (ll[-1, 0] - r.lat) * 110.6) < math.hypot((ll[0, 1] - r.lon) * 85, (ll[0, 0] - r.lat) * 110.6): ll = ll[::-1]
        _r[i] = ll
    return _r[i]
def ortak(ia, ic):
    A, B = rota(ia), rota(ic); kx = math.cos(math.radians(A[0, 0])) * 111.32; pa, wa, _ = yogun(np.column_stack([A[:, 1] * kx, A[:, 0] * 110.574]), 0.05); pb, wb, _ = yogun(np.column_stack([B[:, 1] * kx, B[:, 0] * 110.574]), 0.05)
    D = np.hypot(pa[:, 0][:, None] - pb[:, 0][None, :], pa[:, 1][:, None] - pb[:, 1][None, :]); return wa.sum(), wb.sum(), wa[D.min(1) <= TOL].sum(), wb[D.min(0) <= TOL].sum()
def ekle(P):
    P = P[P.ia.map(lambda i: str(dn.koy_id[i]) in pol.index) & P.ic.map(lambda i: str(dn.koy_id[i]) in pol.index)].reset_index(drop=True); o = np.array([ortak(a, c) for a, c in zip(P.ia, P.ic)])
    P["ka"], P["kc"], P["oa"], P["oc"] = o.T; P["ta"] = P.ka - P.oa; P["tc"] = P.kc - P.oc; P["pay"] = np.minimum(P.oa, P.oc) / np.minimum(P.ka, P.kc)
    P["tip"] = np.where(P.pay < 0.5, "ayrı yol", np.where((P.ta <= 0.5) | (P.tc <= 0.5), "iç içe", "çatal")); return P
def f(t, k=100): return f"{k*t[0]:+6.2f} ({k*t[1]:4.2f}) p={pz(*t):.3f}"
def yakin(cap):   # yerine koyarak: her Alevi köyü, ilçesindeki gerçekten en yakın kontrol
    out = []
    for key, ix in dn.groupby("ilce_key").indices.items():
        x = dn.iloc[ix]; a = x[x.alevi == 1]; c = x[x.alevi == 0]
        if len(a) == 0 or len(c) == 0: continue
        D = hav(a.lat.values[:, None], a.lon.values[:, None], c.lat.values[None, :], c.lon.values[None, :]); j = D.argmin(1)
        for i in range(len(a)):
            if D[i, j[i]] <= cap: out.append((a.index[i], c.index[j[i]], D[i, j[i]], key))
    return pd.DataFrame(out, columns=["ia", "ic", "dist", "ilce_key"])
NA = int(dn.alevi.sum()); print(f"örneklem N={len(dn)}, Alevi {NA}")
print("\n=== 1. bire bir kural kimi dışarıda bırakıyor ===")
for cap in [3, 5, 10]:
    P, R = komsu(cap), yakin(cap); m = P.merge(R, on="ia", suffixes=("", "_r")); print(f"  <= {cap:2d} km: en az bir kontrolü olan Alevi köyü {len(R)} (%{100*len(R)/NA:.0f}) | bire bir kuralla eşlenen {len(P)} (%{100*len(P)/NA:.0f}) | eşlenen kontrol gerçekten en yakın olan: %{100*(m.ic == m.ic_r).mean():.0f} | yerine koyarak kullanılan farklı kontrol {R.ic.nunique()} (bir kontrol en çok {R.ic.value_counts().max()} kez)")
print("\n=== 2-3. rota paylaşımı ve tipe göre fark (log süre x100, LL farklarıyla düzeltilmiş; SE ilçe kümeli) ===")
SON = {}
for ad, fn in [("bire bir", komsu), ("yerine koyarak", yakin)]:
    for cap in [3, 5, 10]:
        P = ekle(fn(cap)); SON[(ad, cap)] = P
        print(f"  {ad}, <= {cap} km: çift {len(P)}, ilçe {P.ilce_key.nunique()} | tümü {f(est(P, dn, 'ly', LL))} | ortak pay medyan %{100*P.pay.median():.0f} | kuyruk km medyan: Alevi {P.ta.median():.1f}, kontrol {P.tc.median():.1f} | rota km ort.: Alevi {P.ka.mean():.1f}, kontrol {P.kc.mean():.1f}")
        for t in ["iç içe", "çatal", "ayrı yol"]:
            Q = P[P.tip == t].reset_index(drop=True)
            if len(Q) < 30: print(f"      {t:9s} çift {len(Q):4d}: yetersiz"); continue
            ek = f" | Alevi köyü yolun ucunda (kontrol onun yolu üzerinde): %{100*(Q.tc <= 0.5).mean():.0f}" if t == "iç içe" else ""
            print(f"      {t:9s} çift {len(Q):4d}, ilçe {Q.ilce_key.nunique():3d}: {f(est(Q, dn, 'ly', LL))} | ham {f(est(Q, dn, 'ly', []))} | kuyruk km ort.: Alevi {Q.ta.mean():.1f}, kontrol {Q.tc.mean():.1f}{ek}")
print("\n=== 4. aynı yolu paylaşan çiftlerde kuyruk modeli: dT = p (kuyrukA - kuyrukK) + delta kuyrukA + kontroller; delta = Alevi kuyruğunda km başına ek saniye ===")
def kuyruk(P, ek=True):
    dT = dn.loc[P.ia, "duration_s"].values - dn.loc[P.ic, "duration_s"].values; cols = [P.ta.values - P.tc.values, P.ta.values]
    if ek:
        for c in ["elev_gain_m"]: cols.append(dn.loc[P.ia, c].values - dn.loc[P.ic, c].values)
        for c in ["turn_deg_per_km", "sharp_per_km"]: cols.append(dn.loc[P.ia, c].values * dn.loc[P.ia, "km"].values - dn.loc[P.ic, c].values * dn.loc[P.ic, "km"].values)
    X = np.column_stack(cols); A = np.linalg.pinv(X.T @ X); b = A @ X.T @ dT; u = dT - X @ b; M = np.zeros((X.shape[1],) * 2)
    for _, ix in P.groupby("ilce_key").indices.items(): s = X[ix].T @ u[ix]; M += np.outer(s, s)
    G = P.ilce_key.nunique(); V = G / (G - 1) * A @ M @ A; return b, np.sqrt(np.diag(V))
for (ad, cap), P in SON.items():
    Q = P[P.tip != "ayrı yol"].reset_index(drop=True)
    if len(Q) < 50: continue
    for ek in [False, True]:
        b, s = kuyruk(Q, ek); print(f"  {ad}, <= {cap} km, aynı yol çiftleri {len(Q)} ({'tırmanış ve kıvrım farkı kontrollü' if ek else 'kontrolsüz'}): kuyruk temposu p = {b[0]:.1f} sn/km (SE {s[0]:.1f}) | Alevi kuyruğu ek {b[1]:+.2f} sn/km (SE {s[1]:.2f}, p={pz(b[1], s[1]):.3f}) = %{100*b[1]/b[0]:+.1f}")
print("\n=== 5. yayılma sınaması: Alevi köyüne yakın KARŞILAŞTIRMA köyleri de yavaş mı (log süre x100; LL + ilçe FE; ilçe kümeli) ===")
feV, yaz = g["feV"], g["yaz"]
la, lo = dn.lat.values, dn.lon.values; A = dn.alevi.values == 1; yak = np.full(len(dn), np.inf)
for key, ix in dn.groupby("ilce_key").indices.items():
    a = ix[A[ix]]
    if len(a): yak[ix] = hav(la[ix][:, None], lo[ix][:, None], la[a][None, :], lo[a][None, :]).min(1)
dn["yak_alevi"] = yak; K = dn[dn.alevi == 0]
print(f"  karşılaştırma köyü {len(K)}; ilçesinde en yakın Alevi köyüne mesafe: <=3 km {int((K.yak_alevi<=3).sum())}, 3-5 km {int(((K.yak_alevi>3)&(K.yak_alevi<=5)).sum())}, 5-10 km {int(((K.yak_alevi>5)&(K.yak_alevi<=10)).sum())}, >10 km ya da ilçede Alevi köyü yok {int((K.yak_alevi>10).sum())}")
for cap in [3, 5, 10]:
    dn[f"k{cap}"] = ((dn.alevi == 0) & (dn.yak_alevi <= cap)).astype(float); b, V = feV(dn, ["alevi", f"k{cap}"] + LL, "ly"); c = b[0] - b[1]; s = math.sqrt(V[0, 0] + V[1, 1] - 2 * V[0, 1])
    print(f"  eşik {cap:2d} km: Alevi {yaz(b, V, 0)} | Alevi köyüne <= {cap} km karşılaştırma köyü ({int(dn[f'k{cap}'].sum())}) {yaz(b, V, 1)} | fark {100*c:+.2f} (SE {100*s:.2f}, p={pz(c, s):.3f})   [referans grubu: uzak karşılaştırma köyleri]")
dn["kb1"] = ((dn.alevi == 0) & (dn.yak_alevi <= 3)).astype(float); dn["kb2"] = ((dn.alevi == 0) & (dn.yak_alevi > 3) & (dn.yak_alevi <= 5)).astype(float); dn["kb3"] = ((dn.alevi == 0) & (dn.yak_alevi > 5) & (dn.yak_alevi <= 10)).astype(float)
b, V = feV(dn, ["alevi", "kb1", "kb2", "kb3"] + LL, "ly"); print(f"  kademeli: Alevi {yaz(b, V, 0)} | <=3 km {yaz(b, V, 1)} | 3-5 km {yaz(b, V, 2)} | 5-10 km {yaz(b, V, 3)}   [referans: >10 km]")
print("  aynı yolu paylaşan komşu (yerine koyarak <=10 km çiftlerinde 'iç içe' ya da 'çatal' olan kontroller) ve ayrı yoldaki yakın kontroller:")
P = SON[("yerine koyarak", 10)]; ay = set(P[P.tip != "ayrı yol"].ic); ar = set(P[P.tip == "ayrı yol"].ic) - ay; dn["k_ayni"] = dn.index.isin(ay).astype(float); dn["k_ayri"] = dn.index.isin(ar).astype(float)
b, V = feV(dn, ["alevi", "k_ayni", "k_ayri"] + LL, "ly"); print(f"    Alevi {yaz(b, V, 0)} | bir Alevi köyüyle aynı yolda en yakın kontrol ({int(dn.k_ayni.sum())}) {yaz(b, V, 1)} | ayrı yolda en yakın kontrol ({int(dn.k_ayri.sum())}) {yaz(b, V, 2)}")
print("\n=== 6. asfalt, komşu çiftlerinde (dört il; rota ölçüsü, puan; çift farkı Alevi - kontrol, LL farklarıyla düzeltilmiş) ===")
Rt = pd.read_csv(os.path.join(REPO, "cikti/tam/koy_asfalt_rota_4il.csv"), dtype={"koy_id": str}).set_index("koy_id"); dn["p100"] = dn.koy_id.astype(str).map(Rt.pct_100); dn["p5"] = dn.koy_id.astype(str).map(Rt.pct5_100)
for (ad, cap), P in SON.items():
    if ad != "yerine koyarak": continue
    for y, l in [("p100", "rota tamamı"), ("p5", "köye en yakın 5 km")]:
        Q0 = P[dn.loc[P.ia, y].notna().values & dn.loc[P.ic, y].notna().values].reset_index(drop=True); s_ = f"  <= {cap:2d} km, {l:18s}: tüm çiftler {len(Q0)}: {f(est(Q0, dn, y, LL), 1)}"
        for t in ["aynı yol", "ayrı yol"]:
            Q = Q0[(Q0.tip != "ayrı yol") if t == "aynı yol" else (Q0.tip == "ayrı yol")].reset_index(drop=True)
            s_ += f" | {t} {len(Q)}: " + (f(est(Q, dn, y, LL), 1) if len(Q) >= 30 and Q.ilce_key.nunique() > 5 else "yetersiz")
        print(s_)
print("\n=== 7. Alevi köyleri: yakınında karşılaştırma köyü olan / olmayan (log süre x100; LL + ilçe FE) ===")
yk = np.full(len(dn), np.inf)
for key, ix in dn.groupby("ilce_key").indices.items():
    c = ix[~A[ix]]
    if len(c): yk[ix] = hav(la[ix][:, None], lo[ix][:, None], la[c][None, :], lo[c][None, :]).min(1) if False else np.where(A[ix], hav(la[ix][:, None], lo[ix][:, None], la[c][None, :], lo[c][None, :]).min(1), np.inf)
dn["yak_kontrol"] = yk
for cap in [3, 5, 10]:
    dn["a_yakin"] = ((dn.alevi == 1) & (dn.yak_kontrol <= cap)).astype(float); dn["a_uzak"] = ((dn.alevi == 1) & (dn.yak_kontrol > cap)).astype(float); b, V = feV(dn, ["a_yakin", "a_uzak"] + LL, "ly"); c = b[1] - b[0]; s = math.sqrt(V[0, 0] + V[1, 1] - 2 * V[0, 1])
    print(f"  eşik {cap:2d} km: {cap} km içinde karşılaştırma köyü OLAN Alevi köyleri ({int(dn.a_yakin.sum())}) {yaz(b, V, 0)} | OLMAYAN ({int(dn.a_uzak.sum())}) {yaz(b, V, 1)} | fark {100*c:+.2f} (SE {100*s:.2f}, p={pz(c, s):.3f})")
print("  beklenen çift farkı, km başına ceza tek tipse: kuyruk payı x %2.04 ->", {k[0] + f" <={k[1]}": round(2.04 * float((P.ta / P.ka)[P.tip != 'ayrı yol'].mean()), 2) for k, P in SON.items()})
print("\n=== 8. özet satırları: aynı yol (iç içe + çatal) ve ayrı yol, log süre x100, LL düzeltmeli ===")
for (ad, cap), P in SON.items():
    Q1 = P[P.tip != "ayrı yol"].reset_index(drop=True); Q2 = P[P.tip == "ayrı yol"].reset_index(drop=True)
    print(f"  {ad}, <= {cap} km: aynı yol {len(Q1)} çift (%{100*len(Q1)/len(P):.0f}), ortak pay medyan %{100*Q1.pay.median():.0f}, kuyruk payı ort. %{100*(Q1.ta/Q1.ka).mean():.0f}: {f(est(Q1, dn, 'ly', LL))} | ayrı yol {len(Q2)}: " + (f(est(Q2, dn, 'ly', LL)) if len(Q2) >= 30 else "yetersiz"))
