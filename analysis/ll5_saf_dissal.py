#!/usr/bin/env python3
"""ll5_saf_dissal.py — saf dışsal spesifikasyon ve merdiven, log-log (2026-11-19).

Ölçülen : Alevi katsayısı (ilçe FE, ilçe-kümeli CR1 SE, normal p), sonuç = ly (log süre, x100 = %) ve pace (sn/km);
          saniye karşılığı duration_s. Basamaklar (EXO = lgc, lgc^2, SITE[up,down,dem_slope,dem_tri]):
  1 saf dışsal: EXO
  2 + komşuluk arazisi (slope_500m, relief_1km, tpi_1km, valley_depth_1km) + koridor engebesi (corr_rough_m_per_km)
  3 + arter ağına kuş uçuşu mesafe (koy_arter_mesafe.csv d_art): sürüm L = log(1+km); sürüm D = düzey d_art + d_art^2
  4 + gain_pk     5 + max_grade_pct
  6 lgc terimleri çıkar, yerine lkm + lkm2 (2-5 ekleri kalır)     7 + lcirc     8 + turn_deg_per_km + sharp_per_km
  9 tam ana spec LL (komşuluk arazisi, koridor engebesi, arter mesafesi YOK)
  Basamaklar arası örneklem sabit (tüm değişkenleri eksiksiz köyler); 1 ve 9 ayrıca tam örneklemde.
  Ek: (a) rota geometrisi ~ Alevi (basamak-2 kovaryatları), (b) saptanabilir asgari etki 2.8xSE, (c) alt örneklemler,
      (d) il-kümeli SE, (e) saniye karşılıkları (gc_km + gc_km^2). İlçe-içi R2 = Alevi hariç kovaryatların.
Kullanım: PYTHONPATH=/tmp/pylib python3 ll5_saf_dissal.py <repo kökü>   (çıktı: ll5_cikti.txt'ye de yazılır)
"""
import sys, os
REPO = os.path.abspath(sys.argv[1]); HK = os.path.join(REPO, "analysis"); sys.path.insert(0, HK)
from ll_ortak import *
import numpy as np, pandas as pd, math

LOG = open(os.path.join(HK, "ll5_cikti.txt"), "w")
def P(s=""):
    print(s); LOG.write(s + "\n"); LOG.flush()

d = yukle(REPO)
A = pd.read_csv(os.path.join(REPO, "cikti/tam/koy_arter_mesafe.csv"), dtype={"koy_id": str})[["koy_id", "d_art"]]
d["koy_id"] = d.koy_id.astype(str); d = d.merge(A, on="koy_id", how="left")
d["lgc2"] = d.lgc ** 2; d["gc_km2"] = d.gc_km ** 2; d["ld_art"] = np.log1p(d.d_art); d["d_art2"] = d.d_art ** 2
SITE_ = SITE; NEI = ["slope_500m", "relief_1km", "tpi_1km", "valley_depth_1km"]; CR = ["corr_rough_m_per_km"]
EXO = ["lgc", "lgc2"] + SITE_

def sab(b, V, i=0, k=100):
    se = math.sqrt(V[i, i]); return b[i] * k, se * k, pz(b[i], se)
def r2w(D, cols, y):
    g = D.groupby("ilce_key"); yd = (D[y] - g[y].transform("mean")).values
    M = np.column_stack([(D[c] - g[c].transform("mean")).values for c in cols]); bb = np.linalg.lstsq(M, yd, rcond=None)[0]
    return 1 - ((yd - M @ bb) ** 2).sum() / (yd ** 2).sum()
def pay(D): return f"N={len(D)} Alevi={int(D.alevi.sum())} ilçe={D.ilce_key.nunique()}"
def hucre(D, cols, y, k=100, cl="ilce_key"):
    b, V = feV(D, ["alevi"] + cols, y, cl=cl); c, s, p = sab(b, V, 0, k); return c, s, p
def fmt(c, s, p, u=""): return f"{c:+7.2f}{u} (SE {s:5.2f}, p={p:.3f})"

# ---------- TEYİT ----------
P("=== TEYİT (referans: log-log +1.83% SE 0.47; pace +1.39 SE 0.36; saniye +30.39 SE 13.70) ===")
P(f"  tam örneklem {pay(d)}")
P("  log-log ly : " + fmt(*hucre(d, LL, "ly"), "%") + "  | ref +1.83% SE 0.47")
P("  pace sn/km : " + fmt(*hucre(d, LL, "pace", 1), " sn/km") + "  | ref +1.39 SE 0.36")
P("  saniye SN  : " + fmt(*hucre(d, SN, "duration_s", 1), " sn") + "  | ref +30.39 SE 13.70")
P("  il-kümeli log-log ly : " + fmt(*hucre(d, LL, "ly", cl="k_il"), "%") + "  | ref SE 0.53")
P()
P("=== 44 saniye merdiveni teyidi (gc_km, gc_km2 + SITE; kıyas: 44_cikti.txt) ===")
EX = ["gc_km", "gc_km2"] + SITE_
L44 = [("1 kuş uçuşu+site", EX), ("2 +elev_gain", EX + ["elev_gain_m"]), ("3 +max_grade", EX + ["elev_gain_m", "max_grade_pct"]),
       ("4 +d_art,d_art2", EX + ["elev_gain_m", "max_grade_pct", "d_art", "d_art2"]), ("5 rota km,km2", ["km", "km2"] + SITE_ + ["elev_gain_m", "max_grade_pct"]),
       ("6 +circuity", ["km", "km2", "circuity"] + SITE_ + ["elev_gain_m", "max_grade_pct"]), ("7 +kıvrım (SN)", SN)]
ref44 = ["+16.7 (46.7) | +2.00 (2.00)", "+26.1 (24.3) | +2.40 (1.13)", "+27.1 (23.9) | +2.37 (1.12)", "+23.3 (22.4) | +2.00 (1.04)", "+37.6 (16.2) | +2.21 (1.04)", "+36.8 (16.1) | +2.28 (1.02)", "+30.4 (13.7) | +1.86 (0.81)"]
for (nm, cols), rf in zip(L44, ref44):
    s1 = hucre(d, cols, "duration_s", 1); s2 = hucre(d, cols, "ly")
    P(f"  {nm:20s} sn {s1[0]:+6.1f} (SE {s1[1]:5.1f})  log {s2[0]:+5.2f} (SE {s2[1]:.2f})   [44: {rf}]   {pay(d)}")
P()

# ---------- MERDİVEN ----------
def merdiven(ver):
    art = ["ld_art"] if ver == "L" else ["d_art", "d_art2"]
    ek2 = NEI + CR
    st = [("1 saf dışsal (lgc,lgc2,SITE)", EXO),
          ("2 +komşuluk arazisi +koridor engebesi", EXO + ek2),
          (f"3 +arter mesafesi ({ver})", EXO + ek2 + art),
          ("4 +gain_pk", EXO + ek2 + art + ["gain_pk"]),
          ("5 +max_grade_pct", EXO + ek2 + art + ["gain_pk", "max_grade_pct"]),
          ("6 lgc yerine lkm,lkm2", ["lkm", "lkm2"] + SITE_ + ek2 + art + ["gain_pk", "max_grade_pct"]),
          ("7 +lcirc", ["lkm", "lkm2", "lcirc"] + SITE_ + ek2 + art + ["gain_pk", "max_grade_pct"]),
          ("8 +turn,sharp", ["lkm", "lkm2", "lcirc"] + SITE_ + ek2 + art + ["gain_pk", "max_grade_pct", "turn_deg_per_km", "sharp_per_km"]),
          ("9 tam ana spec LL", LL)]
    allc = sorted(set(sum([c for _, c in st], [])) | {"alevi", "ly", "pace"})
    D = d.dropna(subset=allc).copy()
    P(f"=== MERDİVEN, arter sürümü {ver} — sabit örneklem {pay(D)} (tam {len(d)}'den {len(d)-len(D)} köy düştü) ===")
    P(f"  {'basamak':40s} {'ly (%)':>30s} {'pace (sn/km)':>30s}  R2(ly)  R2(pace)")
    for nm, cols in st:
        a = hucre(D, cols, "ly"); c = hucre(D, cols, "pace", 1)
        P(f"  {nm:40s} {fmt(*a):>30s} {fmt(*c):>30s}  {r2w(D, cols, 'ly'):.3f}  {r2w(D, cols, 'pace'):.3f}")
    return D, st
DL, stL = merdiven("L"); P(); DD, stD = merdiven("D"); P()
P(f"=== Basamak 1 ve 9, tam N (eksik-veri filtresiz) {pay(d)} ===")
for nm, cols in [stL[0], stL[8]]:
    P(f"  {nm:40s} ly {fmt(*hucre(d, cols, 'ly'), '%')}   pace {fmt(*hucre(d, cols, 'pace', 1))}   R2(ly) {r2w(d, cols, 'ly'):.3f}")
P()

# ---------- (a) ----------
B2 = EXO + NEI + CR
P(f"=== (a) Rota geometrisi ~ Alevi, eşit dışsal coğrafya (basamak-2 kovaryatları + ilçe FE) — {pay(d)} ===")
for y, k, u in [("lkm", 100, "%"), ("lcirc", 100, "%"), ("gain_pk", 1, " m/km"), ("max_grade_pct", 1, " pp"), ("turn_deg_per_km", 1, " der/km"), ("sharp_per_km", 1, " /km"), ("share", 1, " (pay birimi)")]:
    P(f"  {y:16s} " + fmt(*hucre(d, B2, y, k), u) + (" [lkm,lcirc: log x100]" if k == 100 else ""))
P()

# ---------- (b) ----------
P("=== (b) Saptanabilir asgari etki ≈ 2.8 x SE ===")
for nm, cols in [stL[0], stL[1]]:
    a = hucre(d, cols, "ly"); c = hucre(d, cols, "pace", 1)
    P(f"  basamak {nm:40s} ly: {2.8*a[1]:.2f}%   pace: {2.8*c[1]:.2f} sn/km   {pay(d)}")
P()

# ---------- (c),(d) ----------
P("=== (c) alt örneklemler (ly %, pace sn/km) ===")
subs = [("E3 hariç", d[~d.k_il.isin(E3)]), ("Sivas hariç", d[d.k_il != "SIVAS"]), ("nK>=10", d[d.nK >= 10])]
P(f"  Sivas il adı sayısı: {int((d.k_il=='SIVAS').sum())} köy")
for sn, D in subs:
    for nm, cols in [stL[0], stL[1], stL[8]]:
        P(f"  {sn:12s} {nm:38s} ly {fmt(*hucre(D, cols, 'ly'), '%')}  pace {fmt(*hucre(D, cols, 'pace', 1))}  {pay(D)}")
P()
P("=== (d) il-kümeli SE (cl=k_il) ===")
for nm, cols in [stL[0], stL[1], stL[8]]:
    a = hucre(d, cols, "ly", cl="k_il"); c = hucre(d, cols, "pace", 1, cl="k_il")
    P(f"  {nm:40s} ly {fmt(*a, '%')}  pace {fmt(*c)}  {pay(d)}; il={d.k_il.nunique()}")
P()

# ---------- (e) ----------
P("=== (e) saniye karşılığı vs log (gc_km + gc_km2 ile) ===")
S1 = ["gc_km", "gc_km2"] + SITE_; S2 = S1 + NEI + CR
for nm, cs, cl_ in [("1 saf dışsal", S1, EXO), ("2 +komşuluk+koridor", S2, B2)]:
    a = hucre(d, cs, "duration_s", 1); b2 = hucre(d, cl_, "ly")
    P(f"  basamak {nm:22s} saniye {fmt(*a, ' sn')}  | log {fmt(*b2, '%')}  | R2 sn {r2w(d, cs, 'duration_s'):.3f} log {r2w(d, cl_, 'ly'):.3f}  {pay(d)}")
P("\nÖlçülmedi: wild bootstrap, nüfus kontrolü, spur/trunk ayrımı (istenmedi).")
