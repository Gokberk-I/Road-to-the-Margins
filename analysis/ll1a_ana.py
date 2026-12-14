#!/usr/bin/env python3
"""ll1a_ana.py — dört ölçekte ana sonuç, sağlamlık ve mesafe gradyanı (ll_ortak üzerine; kaynak taslak: diag_fe.py, diag_fe2.py).
Ölçülen : Alevi katsayısı; ilçe FE; SE ilçe-kümeli CR1, normal yaklaşım p. Dört ölçek:
          (1) saniye duration_s ~ SN; (2) log(süre) ~ SN (log + saniye kovaryatları); (3) log-log ly ~ LL; (4) pace ~ LL.
          Log sonuçlar x100 (%), pace sn/km, saniye sn.
Bölümler: 1 teyit; 2 manşet/il-küme/Sivas hariç/E3 hariç/ikisi hariç; 3 ilçe-içi R² ve artık SD (Alevi hariç kovaryatlar);
          4 Alevi vs Kürt-Sünni (ksd); 5 kuş uçuşu <=5 km hariç; 6 site arazisiz log-log (COV_LL);
          7 mesafe gradyanı: Alevi x (lgc - Alevi ort. lgc) (ana etki lgc dahil); 8 gbin dilimleri + Wald χ²(3) eşitlik testi
          (dilim kuklaları b1-b3 + kovaryatlar); 9 dilimler: E3 hariç, nK>=10, Sivas hariç.
Kullanım: PYTHONPATH=/tmp/pylib python3 ll1a_ana.py <repo> > ll1a_cikti.txt 2>&1
"""
import sys, os
REPO = os.path.abspath(sys.argv[1]); HK = os.path.join(REPO, "analysis"); sys.path.insert(0, HK)
from ll_ortak import *
d = yukle(REPO)
def chi2sf3(w): return 1 - (math.erf(math.sqrt(w / 2)) - math.sqrt(2 * w / math.pi) * math.exp(-w / 2))
def pay(e): return f"[N={len(e)}, Alevi={int(e.alevi.sum())}, ilçe={e.ilce_key.nunique()}]"
def f(b, V, i, k): se = math.sqrt(V[i, i]); return f"{k*b[i]:+.2f} (SE {k*se:.2f}, p={pz(b[i], se):.3f})"
print(f"Örneklem: N={len(d)}, Alevi={int(d.alevi.sum())}, kontrol={int((d.alevi==0).sum())}, ilçe={d.ilce_key.nunique()}, il={d.k_il.nunique()}, Kürt-Sünni kontrol={int(d.ksd.sum())}")
print("=== 0. TEYİT ===")
b, V = feV(d, ["alevi"] + LL, "ly"); print("TEYİT log-log ilçe-küme:", f(b, V, 0, 100), "% [ref +1.83 (0.47)]", pay(d))
b, V = feV(d, ["alevi"] + LL, "pace"); print("TEYİT pace:", f(b, V, 0, 1), "sn/km [ref +1.39 (0.36)]", pay(d))
b, V = feV(d, ["alevi"] + SN, "duration_s"); print("TEYİT saniye:", f(b, V, 0, 1), "sn [ref +30.39 (13.70)]", pay(d))
SP = [("saniye (SN)", "duration_s", SN, 1, "sn"), ("log + saniye kov. (ly~SN)", "ly", SN, 100, "%"), ("log-log (ly~LL)", "ly", LL, 100, "%"), ("pace (LL)", "pace", LL, 1, "sn/km")]
print("\n=== 1. Manşet ve sağlamlık (Alevi katsayısı) ===")
for nm, y, cov, k, u in SP:
    print(f"-- {nm}, birim {u}")
    b, V = feV(d, ["alevi"] + cov, y); print("   manşet ilçe-küme    ", f(b, V, 0, k), pay(d))
    b, V = feV(d, ["alevi"] + cov, y, cl="k_il"); print("   il-küme             ", f(b, V, 0, k), pay(d), f"il={d.k_il.nunique()}")
    for ad, e in [("Sivas hariç", d[d.k_il != "SIVAS"]), ("E3 hariç", d[~d.k_il.isin(E3)]), ("Sivas+E3 hariç", d[~d.k_il.isin(E3 + ["SIVAS"])])]:
        b, V = feV(e, ["alevi"] + cov, y); print(f"   {ad:20s}", f(b, V, 0, k), pay(e))
print("\n=== 2. İlçe-içi R² (kovaryatlar, Alevi hariç) ve artık SD ===")
for nm, y, cov, k, u in SP:
    gg = d.groupby("ilce_key"); yy = (d[y] - gg[y].transform("mean")).values; X = np.column_stack([(d[c_] - gg[c_].transform("mean")).values for c_ in cov]); bb = np.linalg.lstsq(X, yy, rcond=None)[0]; r = yy - X @ bb
    print(f"  {nm:28s} R²={1 - (r**2).sum()/(yy**2).sum():.3f}  artık SD={k*r.std():.2f} {u}  [N={len(d)}]")
print("\n=== 3. Alevi vs Kürt-Sünni kontrol (ksd) ===")
for nm, y, cov, k, u in SP:
    b, V = feV(d, ["alevi", "ksd"] + cov, y); c, s_, p = fark(b, V, 0, 1, k)
    print(f"  {nm:28s} Alevi {f(b, V, 0, k)} | KS {f(b, V, 1, k)} | fark {c:+.2f} (SE {s_:.2f}, p={p:.3f})  [N={len(d)}, Alevi={int(d.alevi.sum())}, KS={int(d.ksd.sum())}, ilçe={d.ilce_key.nunique()}]")
print("\n=== 4. Kuş uçuşu <=5 km köyler (iki grupta) hariç ===")
e5 = d[d.gc_km > 5]
for nm, y, cov, k, u in SP:
    b, V = feV(e5, ["alevi"] + cov, y); print(f"  {nm:28s} {f(b, V, 0, k)} {pay(e5)}")
print("\n=== 5. Log-log, site arazisi olmadan (COV_LL) ===")
b, V = feV(d, ["alevi"] + COV_LL, "ly"); print("  ", f(b, V, 0, 100), "%", pay(d))
print("\n=== 6. Mesafe gradyanı: Alevi + Alevi x (lgc - Alevi ort.) ; ana etki lgc dahil; 'iki kat' = ek fark ln2 * etkileşim ===")
d["lgc_m"] = d.lgc - d[d.alevi == 1].lgc.mean(); d["aXl"] = d.alevi * d.lgc_m
for nm, y, cov, k, u in SP:
    b, V = feV(d, ["alevi", "aXl", "lgc_m"] + cov, y)
    print(f"  {nm:28s} ort. mesafede Alevi {f(b, V, 0, k)} | mesafe iki kat -> ek fark {k*b[1]*math.log(2):+.2f} (SE {k*math.sqrt(V[1,1])*math.log(2):.2f}, p={pz(b[1], math.sqrt(V[1,1])):.3f}) {pay(d)}")
for j, (lo, hi, nm) in enumerate(GB):
    m = ((d.gc_km > lo) & (d.gc_km <= hi)).astype(float); d[f"b{j}"] = m; d[f"a{j}"] = d.alevi * m
def dilim(D, nm, y, cov, k):
    b, V = feV(D, ["a0", "a1", "a2", "a3", "b1", "b2", "b3"] + cov, y)
    R = np.zeros((3, len(b))); R[0, 0] = 1; R[0, 1] = -1; R[1, 1] = 1; R[1, 2] = -1; R[2, 2] = 1; R[2, 3] = -1
    w = float((R @ b) @ np.linalg.pinv(R @ V @ R.T) @ (R @ b))
    print(f"  {nm:28s} " + " | ".join(f"{GB[j][2]}: {k*b[j]:+.1f} ({k*math.sqrt(V[j,j]):.1f})" for j in range(4)) + f"   Wald χ²(3)={w:.2f}, p={chi2sf3(w):.3f}")
def dn(D): return "n Alevi/kontrol: " + " | ".join(f"{GB[j][2]}: {int(D[f'a{j}'].sum())}/{int((D[f'b{j}']*(1-D.alevi)).sum())}" for j in range(4))
print("\n=== 7. Dilim dilim (kuş uçuşu km) Alevi katsayıları (SE), dilim kuklalarıyla ===")
print("  " + dn(d), pay(d))
for nm, y, cov, k, u in SP: dilim(d, nm, y, cov, k)
for ad, e in [("E3 hariç", d[~d.k_il.isin(E3)]), ("nK>=10", d[d.nK >= 10]), ("Sivas hariç", d[d.k_il != "SIVAS"])]:
    print(f"\n=== 8. Dilimler, {ad} ===\n  " + dn(e), pay(e))
    for nm, y, cov, k, u in SP: dilim(e, nm, y, cov, k)
