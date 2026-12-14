#!/usr/bin/env python3
"""ll1b_oster_rv.py — Oster δ* ve Cinelli–Hazlett RV (ll_ortak üzerine; kaynak taslak: diag_oster.py).
Ölçülen : Alevi katsayısının kırılganlığı; hepsi ilçe-içi (ilçe FE sapmaları) üzerinde.
  Oster δ* (β*=0): S1 taban = yalnız ilçe FE; S2 taban = ilçe FE + mesafe terimleri (saniye: km, km2; log: lkm, lkm2);
           Rmax = 1 ve min(1, 1.3·R~); tam formül + yaklaşık formül; δ=1'de düzeltilmiş β; "repo usulü" (toplam R² FE dahil, yaklaşık formül, Rmax=1).
  Cinelli–Hazlett: Alevi'nin sonuçla GERÇEK kısmi R²'si (kontroller + mesafe + FE sonrası), RV(β→0); kıyas: site arazisi bloğu
           ve tüm arazi+rota bloğu kadar güçlü (1x,2x,3x) gözlenmeyen karıştırıcıyla düzeltilmiş β.
  Ölçekler: saniye (SN), log-log (LL), pace (LL). EK: v9 manşet spec'i (saniye, site arazisi YOK: kontroller COV_SN, mesafe km,km2).
  EK RV: iki tanım — (a) gerçek kısmi R²'den; (b) küme t'si (b/SE ilçe-küme) ve sd = G-1 ile: f=t/√sd, RV=½(√(f⁴+4f²)−f²).
Kullanım: PYTHONPATH=/tmp/pylib python3 ll1b_oster_rv.py <repo> > ll1b_cikti.txt 2>&1
"""
import sys, os
REPO = os.path.abspath(sys.argv[1]); HK = os.path.join(REPO, "analysis"); sys.path.insert(0, HK)
from ll_ortak import *
d = yukle(REPO)
def dm(D, cols): gg = D.groupby("ilce_key"); return np.column_stack([(D[c] - gg[c].transform("mean")).values for c in cols])
def resid(Y, X): return Y - X @ np.linalg.lstsq(X, Y, rcond=None)[0]
def rv_f(f): return 0.5 * (math.sqrt(f**4 + 4 * f**2) - f**2)
def rv_kme(D, y, ctrl, dist, k, birim, ksiz=False):
    """gerçek kısmi R² + RV ve küme-t / sd=G-1 RV."""
    b, V = feV(D, ["alevi"] + dist + ctrl, y); se_c = math.sqrt(V[0, 0]); G = D.ilce_key.nunique(); t = b[0] / se_c
    Y = dm(D, [y])[:, 0]; X = dm(D, ["alevi"])[:, 0]; Zc = dm(D, ctrl + dist); ry = resid(Y, Zc); rx = resid(X, Zc)
    pr2 = (rx @ ry)**2 / ((rx @ rx) * (ry @ ry)); rv1 = rv_f(math.sqrt(pr2 / (1 - pr2)))
    rv2 = rv_f(abs(t) / math.sqrt(G - 1))
    print(f"     katsayı {k*b[0]:+.2f} {birim} (SE ilçe-küme {k*se_c:.2f}, p={pz(b[0], se_c):.3f}) | gerçek kısmi R² = %{100*pr2:.2f}, RV(β→0) = %{100*rv1:.1f} | küme t={t:.2f}, sd=G−1={G-1}: f={abs(t)/math.sqrt(G-1):.4f}, RV = %{100*rv2:.1f}  [N={len(D)}, Alevi={int(D.alevi.sum())}, ilçe={G}]")
def oster(D, y, dist, ctrl, k, lab, site=True):
    out = []
    for scen, mvars in [("S1 taban = yalnız ilçe FE", []), ("S2 taban = ilçe FE + mesafe", dist)]:
        W = ctrl + (dist if not mvars else [])
        Y = dm(D, [y])[:, 0]; X = dm(D, ["alevi"])[:, 0]; Wm = dm(D, W)
        if mvars: Mm = dm(D, mvars); Y = resid(Y, Mm); X = resid(X, Mm); Wm = resid(Wm, Mm)
        syy = Y.var(); sxx = X.var(); bo = (X @ Y) / (X @ X); Ro = bo**2 * sxx / syy
        Z = np.column_stack([X, Wm]); b = np.linalg.lstsq(Z, Y, rcond=None)[0]; bt = b[0]; Rt = 1 - ((Y - Z @ b)**2).sum() / (Y**2).sum()
        tx = resid(X, Wm).var()
        for Rmax in [1.0, min(1.0, 1.3 * Rt)]:
            A_ = bt; dB = bo - bt
            num = A_*(Rt-Ro)*syy*tx + A_*sxx*tx*dB**2 + 2*A_**2*(tx*dB*sxx) + A_**3*(tx*sxx - tx**2)
            den = (Rmax-Rt)*syy*dB*sxx + A_*(Rmax-Rt)*syy*(sxx-tx) + A_**2*(tx*dB*sxx) + A_**3*(tx*sxx - tx**2)
            dex = num/den if den != 0 else float("nan"); dap = bt*(Rt-Ro)/(dB*(Rmax-Rt)) if dB*(Rmax-Rt) != 0 else float("nan")
            b1 = bt - dB*(Rmax-Rt)/(Rt-Ro)
            out.append(f"     {scen:30s} β° {k*bo:+7.2f} → β~ {k*bt:+6.2f} | R° {Ro:.3f} → R~ {Rt:.3f} | Rmax {Rmax:.3f}: δ* tam {dex:+6.2f} (yaklaşık {dap:+6.2f}) | δ=1'de β ≈ {k*b1:+.2f}")
    Yt = D[y].values; SST = ((Yt - Yt.mean())**2).sum(); Y = dm(D, [y])[:, 0]; X = dm(D, ["alevi"])[:, 0]; Z = np.column_stack([X, dm(D, ctrl + dist)])
    bo = (X @ Y)/(X @ X); Ro = 1 - ((Y - bo*X)**2).sum()/SST; b = np.linalg.lstsq(Z, Y, rcond=None)[0]; Rt = 1 - ((Y - Z @ b)**2).sum()/SST
    out.append(f"     [repo usulü: toplam R² (FE dahil), yaklaşık formül] R° {Ro:.3f} → R~ {Rt:.4f}: δ*(Rmax=1) = {b[0]*(Rt-Ro)/((bo-b[0])*(1-Rt)):+.2f}")
    Zc = dm(D, ctrl + dist); ry = resid(Y, Zc); rx = resid(X, Zc); pr2 = (rx @ ry)**2 / ((rx @ rx) * (ry @ ry)); f2 = pr2/(1-pr2); RV = 0.5*(math.sqrt(f2**2 + 4*f2) - f2)
    dof = len(D) - D.ilce_key.nunique() - len(ctrl + dist) - 1; bt = (rx @ ry)/(rx @ rx); se = math.sqrt(((ry - bt*rx)**2).sum()/dof/(rx @ rx))
    out.append(f"     Cinelli–Hazlett: Alevi'nin sonuçla gerçek kısmi R² = %{100*pr2:.2f} → RV(β→0) = %{100*RV:.1f}   [klasik t={bt/se:.1f}, sd={dof}]")
    for bl, blk in ([("site arazisi (4 değişken)", SITE)] if site else []) + [("tüm arazi+rota bloğu", ctrl)]:
        oth = [c for c in ctrl + dist if c not in blk]; Zo = dm(D, oth); B = resid(dm(D, blk), Zo)
        xo = resid(X, Zo); r2d = 1 - (resid(xo, B)**2).sum()/(xo**2).sum()
        Zd = np.column_stack([X, Zo]); yo = resid(Y, Zd); Bd = resid(dm(D, blk), Zd); r2y = 1 - (resid(yo, Bd)**2).sum()/(yo**2).sum()
        res = []
        for kk in [1, 2, 3]:
            r2dz = kk*r2d/(1-r2d); r2yz = min(1.0, kk*r2y/(1-r2y))
            if r2dz >= 1: res.append(f"{kk}×: —"); continue
            bias = math.sqrt(r2yz*r2dz/(1-r2dz))*se*math.sqrt(dof); res.append(f"{kk}×: {k*(bt-bias):+.2f}")
        out.append(f"     kıyas — {bl}: kısmi R²(Alevi~blok)=%{100*r2d:.2f}, kısmi R²(sonuç~blok)=%{100*r2y:.1f}; o kadar güçlü gözlenmeyen karıştırıcıyla düzeltilmiş β: " + " | ".join(res))
    print(f"  {lab}  [N={len(D)}, Alevi={int(D.alevi.sum())}, ilçe={D.ilce_key.nunique()}]"); print("\n".join(out))
print(f"N={len(d)} Alevi={int(d.alevi.sum())} ilçe={d.ilce_key.nunique()}")
b, V = feV(d, ["alevi"] + LL, "ly"); print("TEYİT log-log:", yaz(b, V), "[ref +1.83 (0.47)]")
b, V = feV(d, ["alevi"] + LL, "pace"); print("TEYİT pace:", yaz(b, V, k=1, birim=""), "[ref +1.39 (0.36)]")
b, V = feV(d, ["alevi"] + SN, "duration_s"); print("TEYİT saniye:", yaz(b, V, k=1, birim=" sn"), "[ref +30.39 (13.70)]")
RT = ["circuity", "elev_gain_m", "max_grade_pct", "turn_deg_per_km", "sharp_per_km"]; RL = ["lcirc", "gain_pk", "max_grade_pct", "turn_deg_per_km", "sharp_per_km"]
print("\n=== OSTER + CINELLI–HAZLETT (ilçe-içi; mesafe = rota km terimleri) ===")
oster(d, "duration_s", ["km", "km2"], RT + SITE, 1, "saniye (SN), sn")
oster(d, "ly", ["lkm", "lkm2"], RL + SITE, 100, "log-log (LL), %")
oster(d, "pace", ["lkm", "lkm2"], RL + SITE, 1, "pace (LL), sn/km")
print("\n=== EK: v9 manşet spec'i — saniye, SİTE ARAZİSİ OLMADAN (kontroller RT, mesafe km,km2) ===")
oster(d, "duration_s", ["km", "km2"], RT, 1, "saniye v9 (COV_SN, sitesiz), sn", site=False)
print("\n=== EK: RV, iki tanım yan yana (gerçek kısmi R² | küme t'si ve sd=G−1) ===")
print("  saniye v9 (COV_SN, sitesiz):"); rv_kme(d, "duration_s", RT, ["km", "km2"], 1, "sn")
print("  saniye SN (site dahil):"); rv_kme(d, "duration_s", RT + SITE, ["km", "km2"], 1, "sn")
print("  log-log LL:"); rv_kme(d, "ly", RL + SITE, ["lkm", "lkm2"], 100, "%")
print("  (ek, istenmedi ama aynı satır) pace LL:"); rv_kme(d, "pace", RL + SITE, ["lkm", "lkm2"], 1, "sn/km")
