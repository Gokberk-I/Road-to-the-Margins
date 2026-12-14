#!/usr/bin/env python3
"""ll1c_spur.py — spur/trunk (son-km) mekanizma ölçümleri, log-log ana spec üzerinde (kaynak taslak: diag_spur2/3/4, diag_why, diag_spur).
Tanımlar: spur_km/trunk_km = rotanın arter-dışı/arter km'si (60 m ana; _40, _100, _main alternatifleri); share = spur/(spur+trunk).
Bölümler: 1 betimsel (gbin dilimleri, ilçe-içi korelasyon, kuş uçuşu iki kat); 2 log-log doz-tepki (ly ~ alevi + alevi*share_c + share_c + LL;
  share_c = share - Alevi ort.); share üçte birlikleri (log-log ve saniye); ortak model (x share ve x lgc); alt örneklemler (tümü, E3 hariç, nK>=10, Sivas hariç);
  _40/_100/_main tanımlarıyla doz-tepki; 3 saniye parça-hız modelleri: ortak hız (feV) ve ilçeye özgü hız (fe_slopes: her ilçede sabit+spur+trunk
  çıkarılır), Alevi×spur, Alevi×trunk, fark; tanım duyarlılığı; dilim dilim km başına spur cezası; diag_why A/B (nK>=10): yoğunluk kovaryatları
  toplamsal (A) ve x km (B). SE ilçe-kümeli; p normal yaklaşım. Log sonuçlar x100 (%); saniye sn; spur cezası sn/km.
Kullanım: PYTHONPATH=/tmp/pylib python3 ll1c_spur.py <repo> > ll1c_cikti.txt 2>&1
"""
import sys, os
REPO = os.path.abspath(sys.argv[1]); HK = os.path.join(REPO, "analysis"); sys.path.insert(0, HK)
from ll_ortak import *
d = yukle(REPO).reset_index(drop=True)
def st(b, V, i, k=1): se = math.sqrt(V[i, i]); return f"{k*b[i]:+.2f} (SE {k*se:.2f}, p={pz(b[i], se):.3f})"
def pay(e): return f"[N={len(e)}, Alevi={int(e.alevi.sum())}, ilçe={e.ilce_key.nunique()}]"
def wald(b, V, n=4):
    R = np.zeros((n - 1, len(b)))
    for i in range(n - 1): R[i, i] = 1; R[i, i + 1] = -1
    wv = float((R @ b) @ np.linalg.pinv(R @ V @ R.T) @ (R @ b)); return 1 - (math.erf(math.sqrt(wv / 2)) - math.sqrt(2 * wv / math.pi) * math.exp(-wv / 2))
def fe_slopes(D, cols, y, base=("spur_km", "trunk_km")):
    Y = np.zeros(len(D)); X = np.zeros((len(D), len(cols)))
    for _, ix in D.groupby("ilce_key").indices.items():
        sub = D.iloc[ix]; B = np.column_stack([np.ones(len(sub))] + [sub[c].values for c in base])
        if len(sub) <= B.shape[1] + 1: continue
        P = lambda v: v - B @ np.linalg.lstsq(B, v, rcond=None)[0]
        Y[ix] = P(sub[y].values.astype(float)); X[ix] = np.column_stack([P(sub[c].values.astype(float)) for c in cols])
    b = np.linalg.lstsq(X, Y, rcond=None)[0]; u = Y - X @ b; br = np.linalg.pinv(X.T @ X); M = np.zeros((len(cols),) * 2)
    for _, ix in D.groupby("ilce_key").indices.items():
        sc = X[ix].T @ u[ix]; M += np.outer(sc, sc)
    G = D.ilce_key.nunique(); return b, (G / (G - 1)) * br @ M @ br, u
def con(b, V, i, j): c = b[i] - b[j]; se = math.sqrt(V[i, i] + V[j, j] - 2 * V[i, j]); return f"{c:+.2f} (SE {se:.2f}, p={pz(c, se):.3f})"

print(f"Örneklem {pay(d)}; spur/trunk eksik: spur_km {int(d.spur_km.isna().sum())}, trunk_km {int(d.trunk_km.isna().sum())}")
print("=== TEYİT ===")
b, V = feV(d, ["alevi"] + LL, "ly"); print("log-log:", yaz(b, V), "[ref +1.83 (0.47)]"); b, V = feV(d, ["alevi"] + LL, "pace"); print("pace:", yaz(b, V, k=1, birim=""), "[ref +1.39 (0.36)]"); b, V = feV(d, ["alevi"] + SN, "duration_s"); print("saniye:", yaz(b, V, k=1, birim=" sn"), "[ref +30.39 (13.70)]")
OTH = ["circuity", "elev_gain_m", "max_grade_pct", "turn_deg_per_km", "sharp_per_km"] + SITE
d["aXs"] = d.alevi * d.spur_km; d["aXt"] = d.alevi * d.trunk_km; a = d[d.alevi == 1]
for j in range(4): d[f"s{j}"] = d.aXs * (d.gbin == j); d[f"g{j}"] = (d.gbin == j).astype(float)

print(f"\n=== 1. Betimsel (gbin = kuş uçuşu dilimi) === [Alevi ort. spur {a.spur_km.mean():.1f} km, trunk {a.trunk_km.mean():.1f} km, pay %{100*a.share.mean():.0f}; N={len(d)}, Alevi={len(a)}]")
print("  dilim    Alevi: n  spur km trunk km  pay | kontrol: n  spur km trunk km  pay")
for j, (_, _, nm) in enumerate(GB):
    x = d[(d.gbin == j) & (d.alevi == 1)]; c = d[(d.gbin == j) & (d.alevi == 0)]
    print(f"  {nm:6s} {len(x):10d} {x.spur_km.mean():7.1f} {x.trunk_km.mean():8.1f} {100*x.share.mean():4.0f}% | {len(c):9d} {c.spur_km.mean():7.1f} {c.trunk_km.mean():8.1f} {100*c.share.mean():4.0f}%")
gg = d.groupby("ilce_key"); w = lambda c_: (d[c_] - gg[c_].transform("mean"))
print(f"  ilçe-içi korelasyon (tüm köyler): spur km~rota km r={w('spur_km').corr(w('km')):.2f}; spur km~kuş uçuşu km r={w('spur_km').corr(w('gc_km')):.2f}; spur payı~log kuş uçuşu r={w('share').corr(w('lgc')):.2f}")
b, V = feV(d, ["lgc"], "spur_km"); b2, V2 = feV(d, ["lgc"], "share")
print(f"  kuş uçuşu iki katına çıkınca (ilçe FE): spur km {b[0]*math.log(2):+.2f} (p={pz(b[0], math.sqrt(V[0,0])):.3f}); spur payı {100*b2[0]*math.log(2):+.1f} puan (p={pz(b2[0], math.sqrt(V2[0,0])):.3f})")

print("\n=== 2. Log-log doz-tepki: ly ~ alevi + alevi×(share−Alevi ort.) + (share−ort.) + LL ===")
def doz(e, sh="share", lab=""):
    e = e.reset_index(drop=True).copy(); x = e[e.alevi == 1]; m = x[sh].mean(); e["shc"] = e[sh] - m; e["aXsh"] = e.alevi * e.shc
    b, V = feV(e, ["alevi", "aXsh", "shc"] + LL, "ly")
    return b, V, m, e
b, V, m, _ = doz(d)
print(f"  tümü {pay(d)}: eğim (pay 0→1) {st(b, V, 1, 100)} puan | ort. payda (%{100*m:.0f}) Alevi {st(b, V, 0, 100)} % | pay 0'da {100*(b[0]-b[1]*m):+.2f}%, pay 1'de {100*(b[0]+b[1]*(1-m)):+.2f}%")
q = pd.qcut(d.share, 3, labels=False); nmq = ["düşük", "orta", "yüksek"]
for j in range(3): d[f"q{j}"] = d.alevi * (q == j); d[f"h{j}"] = (q == j).astype(float)
for y, k, u, cov in [("ly", 100, "%", LL), ("duration_s", 1, "sn", SN)]:
    b, V = feV(d, ["q0", "q1", "q2", "h1", "h2"] + cov, y); c, s_, p = fark(b, V, 2, 0, k)
    print(f"  spur payı üçte birlikleri [{u}] {pay(d)}: " + " | ".join(f"{nmq[j]} (pay %{100*d[q==j].share.mean():.0f}, Alevi={int(d[f'q{j}'].sum())}): {k*b[j]:+.2f} ({k*math.sqrt(V[j,j]):.2f})" for j in range(3)) + f" | yüksek−düşük {c:+.2f} (SE {s_:.2f}, p={p:.3f})")
print("  ortak model: ly ~ alevi + alevi×share_c + alevi×lgc_c + share_c + lgc_c + LL")
E3m = ~d.k_il.isin(E3)
for lab, e in [("tümü", d), ("E3 hariç", d[E3m]), ("nK>=10", d[d.nK >= 10]), ("Sivas hariç", d[d.k_il != "SIVAS"])]:
    e = e.reset_index(drop=True).copy(); x = e[e.alevi == 1]
    e["shc"] = e.share - x.share.mean(); e["aXsh"] = e.alevi * e.shc; e["lc"] = e.lgc - x.lgc.mean(); e["aXl"] = e.alevi * e.lc
    b, V = feV(e, ["alevi", "aXsh", "aXl", "shc", "lc"] + LL, "ly")
    print(f"   {lab:12s} {pay(e)}: Alevi {st(b, V, 0, 100)} | × pay (0→1) {st(b, V, 1, 100)} | × mesafe (iki kat) {100*b[2]*math.log(2):+.2f} (SE {100*math.sqrt(V[2,2])*math.log(2):.2f}, p={pz(b[2], math.sqrt(V[2,2])):.3f})")
print("  doz-tepki eğimi, alternatif spur tanımlarıyla (pay = spur/(spur+trunk), ilgili sütunlar):")
for sfx, nm in [("_40", "40 m"), ("", "60 m (ana)"), ("_100", "100 m"), ("_main", "yalnız ana arter")]:
    e = d.copy(); e["sh2"] = e["spur_km" + sfx] / (e["spur_km" + sfx] + e["trunk_km" + sfx]).clip(lower=1e-6)
    b, V, m, e2 = doz(e, "sh2"); print(f"   {nm:18s} eğim {st(b, V, 1, 100)} | ort. payda (%{100*m:.0f}) Alevi {st(b, V, 0, 100)} {pay(e2)}")

print("\n=== 3. Saniye parça-hız modelleri (süre ~ spur km + trunk km + Alevi×spur + Alevi×trunk + rota/site[OTH, km'siz]) ===")
b, V = feV(d, ["aXs", "aXt", "spur_km", "trunk_km"] + OTH, "duration_s")
print(f"  ortak hız: Alevi×spur {st(b, V, 0)} sn/km | Alevi×trunk {st(b, V, 1)} sn/km | fark(spur−trunk) {con(b, V, 0, 1)} | kontrol hızı spur {b[2]:.1f}, trunk {b[3]:.1f} sn/km {pay(d)}")
imp = b[0] * a.spur_km.mean() + b[1] * a.trunk_km.mean(); print(f"     ima edilen ort. Alevi farkı {imp:+.1f} sn (= ort. Alevi süresinin %{100*imp/a.duration_s.mean():.1f}); spur kısmı {b[0]*a.spur_km.mean():+.1f} sn")
b, V, u = fe_slopes(d, ["aXs", "aXt"] + OTH, "duration_s")
print(f"  ilçeye özgü hız: Alevi×spur {st(b, V, 0)} | Alevi×trunk {st(b, V, 1)} | fark {con(b, V, 0, 1)} | artık SD {u.std():.0f} sn {pay(d)}")
print(f"     bileşim: spur {b[0]*a.spur_km.mean():+.1f} sn, trunk {b[1]*a.trunk_km.mean():+.1f} sn")
b, V = feV(d, ["alevi", "aXs", "aXt", "spur_km", "trunk_km"] + OTH, "duration_s"); print(f"  ortak hız + sabit Alevi terimi: sabit {st(b, V, 0)} sn | Alevi×spur {st(b, V, 1)} | Alevi×trunk {st(b, V, 2)}")
e = d[d.gc_km > 5].reset_index(drop=True); b, V, u = fe_slopes(e, ["aXs", "aXt"] + OTH, "duration_s"); print(f"  ilçeye özgü, kuş uçuşu <=5 km hariç {pay(e)}: spur {st(b, V, 0)} | trunk {st(b, V, 1)} | fark {con(b, V, 0, 1)}")
for lab, e in [("Sivas hariç", d[d.k_il != "SIVAS"]), ("E3 hariç", d[E3m])]:
    e = e.reset_index(drop=True); b, V, u = fe_slopes(e, ["aXs", "aXt"] + OTH, "duration_s"); print(f"  ilçeye özgü, {lab} {pay(e)}: spur {st(b, V, 0)} | trunk {st(b, V, 1)}")
print("  tanım duyarlılığı (sn/km): ortak hız | ilçeye özgü hız")
for sfx, nm in [("_40", "40 m eşik"), ("", "60 m (ana)"), ("_100", "100 m eşik"), ("_main", "yalnız ana arter")]:
    e = d.copy(); e["SS"] = e["spur_km" + sfx]; e["TT"] = e["trunk_km" + sfx]; e["aS"] = e.alevi * e.SS; e["aT"] = e.alevi * e.TT
    b, V = feV(e, ["aS", "aT", "SS", "TT"] + OTH, "duration_s"); b2, V2, _ = fe_slopes(e, ["aS", "aT"] + OTH, "duration_s", base=("SS", "TT"))
    print(f"     {nm:18s} spur {st(b, V, 0)} trunk {st(b, V, 1)} | spur {st(b2, V2, 0)} trunk {st(b2, V2, 1)} | Alevi ort. spur {e[e.alevi==1].SS.mean():.1f} km")
print("  km başına spur cezası, dilim dilim (Alevi×spur×gbin; ilçeye özgü hız; sn/km):")
for lab, e in [("tümü", d), ("E3 hariç", d[E3m]), ("nK>=10", d[d.nK >= 10]), ("Sivas hariç", d[d.k_il != "SIVAS"])]:
    e = e.reset_index(drop=True)
    b, V, u = fe_slopes(e, ["s0", "s1", "s2", "s3", "aXt", "g1", "g2", "g3"] + OTH, "duration_s")
    print(f"     {lab:12s} " + " | ".join(f"{GB[j][2]}: {b[j]:+.1f} ({math.sqrt(V[j,j]):.1f})" for j in range(4)) + f"  eşitlik p={wald(b, V):.3f} {pay(e)}")
print("\n=== 4. diag_why A/B (nK>=10, ilçeye özgü spur/trunk hızı): dilim başına Alevi×spur km cezası, sn/km ===")
e = d[d.nK >= 10].reset_index(drop=True).copy(); INTS = ["circuity", "max_grade_pct", "turn_deg_per_km", "sharp_per_km"] + SITE
for c_ in INTS: e[c_ + "_xkm"] = e[c_] * e.km
TOT = [c_ + "_xkm" for c_ in INTS] + ["elev_gain_m"]
for lab, cov in [("A  yoğunluk kovaryatları toplamsal", OTH), ("B  yoğunluklar × km", TOT)]:
    b, V, u = fe_slopes(e, ["s0", "s1", "s2", "s3", "aXt", "g1", "g2", "g3"] + cov, "duration_s")
    print(f"  {lab:36s} " + " | ".join(f"{GB[j][2]}: {b[j]:+.1f} ({math.sqrt(V[j,j]):.1f})" for j in range(4)) + f"  eşitlik p={wald(b, V):.3f}  artık SD {u.std():.0f} {pay(e)}")
