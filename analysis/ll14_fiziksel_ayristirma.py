#!/usr/bin/env python3
"""ll14_fiziksel_ayristirma.py — ceza fiziksel olarak ne: mesafe mi hız mı, geometri mi, yol sınıfı mı? (2026-11-19)

1) log süre = log rota km + log (sn/km) özdeşliğiyle ayrıştırma. Kontroller yalnız dışsal: log kuş uçuşu (+karesi) ve köy sitesi
   arazisi (up, down, dem_slope, dem_tri); ilçe FE. Rota değişkeni yok; üç denklemin Alevi katsayıları toplanır.
2) Rota geometrisi Alevi köylerinde farklı mı (tırmanış/km, en dik eğim, kıvrım, keskin viraj; aynı dışsal kontrollerle).
3) Yol sınıfı: HERE rotasının en düşük sınıf (FC5, yerel) yolda geçen payı; süre farkının ne kadarını taşıdığı (LL).
Tahmin: ilçe-kümeli CR1 SE, normal yaklaşım p; log sonuçlar x100.
Kullanım: PYTHONPATH=/tmp/pylib python3 ll14_fiziksel_ayristirma.py <repo kökü>   (çıktı: ll14_cikti.txt)
"""
import sys, os, math
import numpy as np, pandas as pd
REPO = os.path.abspath(sys.argv[1]); HK = os.path.join(REPO, "analysis"); sys.path.insert(0, HK)
from ll_ortak import *
d = yukle(REPO); d = d[d.lgc.notna() & np.isfinite(d.lgc)].copy(); d["lgc2"] = d.lgc ** 2; d["lpace"] = d.ly - d.lkm
EX = ["lgc", "lgc2"] + SITE
n = lambda D: f"[N={len(D)}, Alevi={int(D.alevi.sum())}, ilçe={D.ilce_key.nunique()}]"
print("=== 1. Fiziksel ayrıştırma: log süre = log rota km + log (sn/km). Kontroller yalnız dışsal: log kuş uçuşu (+karesi) + köy sitesi arazisi; ilçe FE ===", n(d))
for lbl, y in [("log süre (toplam)", "ly"), ("log rota km (yol daha uzun mu)", "lkm"), ("log sn/km (yol daha yavaş mı)", "lpace"), ("log dolambaç (rota/kuş uçuşu)", "lcirc")]:
    b, V = feV(d, ["alevi"] + EX, y); print(f"  {lbl:34s}: Alevi {yaz(b, V)}")
print("  alt örneklemler (toplam | km | sn/km):")
for nm, D in [("Sivas hariç", d[d.ilce_key.str.split('|').str[0] != "SIVAS"]), ("E3 hariç", d[~d.ilce_key.str.split('|').str[0].isin(E3)]), ("nK>=10", d[d.nK >= 10])]:
    r = [feV(D, ["alevi"] + EX, y) for y in ["ly", "lkm", "lpace"]]; print(f"    {nm:12s} {n(D)}: " + " | ".join(yaz(b, V) for b, V in r))
print("\n=== 2. Rota geometrisi de sabitken (LL) hız farkı ve rota özellikleri ===")
b, V = feV(d, ["alevi"] + LL, "ly"); print(f"  log süre, LL: Alevi {yaz(b, V)}  -> ortalama hız {3600*d.km.sum()/d.duration_s.sum():.1f} km/s iken yaklaşık {3600*d.km.sum()/d.duration_s.sum()*(1-math.exp(-b[0])):.2f} km/s düşük")
for lbl, y in [("tırmanış/km", "gain_pk"), ("en dik eğim %", "max_grade_pct"), ("kıvrım derece/km", "turn_deg_per_km"), ("keskin viraj/km", "sharp_per_km")]:
    b, V = feV(d, ["alevi"] + EX, y); print(f"  rota {lbl:18s} (dışsal kontrollerle): Alevi {yaz(b, V, k=1, birim='')}  [ort. {d[y].mean():.2f}]")
H = pd.read_csv(os.path.join(REPO, "cikti/tam/koy_here_toprak.csv"), dtype={"koy_id": str}).drop_duplicates("koy_id")
Y = d.merge(H, on="koy_id"); Y = Y[Y.here_km > 0].copy(); Y["fc5p"] = 100 * (Y.fc5_km / Y.here_km).clip(0, 1); Y["pay"] = Y.toprak_pay.clip(0, 1); Y["fc5s"] = Y.fc5p / 100
print("\n=== 3. Yol sınıfı: rotanın en düşük sınıf (yerel, FC5) yolda geçen payı (HERE) ===", n(Y))
b, V = feV(Y, ["alevi"] + LL, "fc5p"); print(f"  yerel yol payı (puan), LL: Alevi {yaz(b, V, k=1, birim=' puan')}  [ort. Alevi %{Y[Y.alevi==1].fc5p.mean():.0f} / kontrol %{Y[Y.alevi==0].fc5p.mean():.0f}]")
b0, V0 = feV(Y, ["alevi"] + LL, "ly"); 
for lbl, ex in [("+ yerel yol payı", ["fc5s"]), ("+ toprak payı", ["pay"]), ("+ ikisi", ["fc5s", "pay"])]:
    b, V = feV(Y, ["alevi"] + ex + LL, "ly"); print(f"  süre farkı {lbl:18s}: Alevi {100*b0[0]:+.2f}% -> {yaz(b, V)} | taşınan %{100*(1-b[0]/b0[0]):.0f} | " + " ; ".join(f"{e} {yaz(b, V, 1+i)}" for i, e in enumerate(ex)))
