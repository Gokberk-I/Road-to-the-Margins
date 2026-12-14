#!/usr/bin/env python3
"""ll25_az_kontrollu_ilceler.py — karşılaştırma köyü az (1-9) olan ilçelerde karşı-olgu neden farklı çıkıyor (2026-11-19)
Karşı-olgu: LL eğimleri yalnız karşılaştırma köylerinden (ilçe içi), ilçe sabiti o ilçenin karşılaştırma köylerinin ortalama artığı.
Alevi köyünün farkı = kendi artığı - ilçesindeki karşılaştırma köylerinin ortalama artığı.
(1) grup grup fark ve ilçe kümeli belirsizlik; (2) karşı-olgunun gürültüsü: ilçe sabitinin standart hatası; (3) karşılaştırma
köylerinde birini dışarıda bırakma hatası, ilçedeki karşılaştırma köyü sayısına göre; (4) ortak destek: Alevi köylerinin
kovaryatları ilçesindeki karşılaştırma köylerinin aralığında mı.
Kullanım: LL_ORNEKLEM=A PYTHONPATH=/tmp/pylib python3 ll25_az_kontrollu_ilceler.py <repo kökü> > A/ll25_az_kontrollu_A.txt
"""
import sys, os, math
import numpy as np, pandas as pd
REPO = os.path.abspath(sys.argv[1]); HK = os.path.join(REPO, "analysis"); sys.path.insert(0, HK)
from ll_ortak import *
d = yukle(REPO); d["il"] = d.ilce_key.str.split("|").str[0]; K = d[d.alevi == 0]
Xk = np.column_stack([(K[c] - K.groupby("ilce_key")[c].transform("mean")).values for c in LL]); yk = (K.ly - K.groupby("ilce_key").ly.transform("mean")).values; beta = np.linalg.lstsq(Xk, yk, rcond=None)[0]
d["r"] = d.ly - d[LL].values @ beta; g = d.groupby(["ilce_key", "alevi"]).r.agg(["mean", "size", "std"]).unstack()
D = pd.DataFrame({"rA": g[("mean", 1)], "rK": g[("mean", 0)], "nA": g[("size", 1)], "nK": g[("size", 0)], "sK": g[("std", 0)]}).dropna(subset=["rA", "rK"]); D["fark"] = 100 * (D.rA - D.rK); D["il"] = D.index.str.split("|").str[0]
sig = float(np.sqrt(((K.assign(r=d.loc[K.index, "r"]).groupby("ilce_key").r.transform(lambda s: s - s.mean())) ** 2).sum() / (len(K) - K.ilce_key.nunique()))); print(f"karşılaştırma köylerinde ilçe içi artık standart sapması: {100*sig:.1f} log puan")
def ozet(lbl, X):
    w = X.nA.values; m = (w * X.fark).sum() / w.sum(); se = math.sqrt((w ** 2 * (X.fark - m) ** 2).sum()) / w.sum() * math.sqrt(len(X) / max(len(X) - 1, 1)); gur = math.sqrt((w ** 2 * (100 * sig) ** 2 * (1 / X.nK + 1 / X.nA)).sum()) / w.sum()
    print(f"  {lbl:34s} ilçe {len(X):3d}, Alevi köyü {int(w.sum()):4d}, karşılaştırma köyü {int(X.nK.sum()):4d} | fark {m:+.2f} (ilçe kümeli SE {se:.2f}) | yalnız artık gürültüsünden beklenen SE {gur:.2f} | ilçe farklarının aralığı [{X.fark.min():+.1f}, {X.fark.max():+.1f}], medyan {X.fark.median():+.1f}")
print("\n=== 1. karşı-olguya göre fark, ilçedeki karşılaştırma köyü sayısına göre (log süre x100) ===")
ozet("tümü (>=1)", D); ozet("1-9", D[D.nK < 10]); ozet("  1-4", D[D.nK < 5]); ozet("  5-9", D[(D.nK >= 5) & (D.nK < 10)]); ozet("10-29", D[(D.nK >= 10) & (D.nK < 30)]); ozet("30+", D[D.nK >= 30])
L = D[D.nK < 10]; print("  1-9 grubunda Alevi köylerinin illere dağılımı:", L.groupby("il").nA.sum().sort_values(ascending=False).astype(int).head(8).to_dict(), "| ilçe sayısı:", L.groupby("il").size().sort_values(ascending=False).head(8).to_dict())
print("  1-9 grubunda tek tek ilçe sabitinin standart hatası (sigma/kök nK): medyan %.1f, en büyük %.1f log puan" % (100 * (sig / np.sqrt(L.nK)).median(), 100 * (sig / np.sqrt(L.nK)).max()))
print("\n=== 2. karşılaştırma köylerinde birini dışarıda bırakma hatası (ilçe sabiti kalan köylerden) ===")
Kr = K.assign(r=d.loc[K.index, "r"]); n_ = Kr.groupby("ilce_key").r.transform("size"); m_ = Kr.groupby("ilce_key").r.transform("mean"); Kr = Kr[n_ >= 2].assign(e=lambda x: 100 * (x.r - m_[x.index]) * n_[x.index] / (n_[x.index] - 1), nk=n_[n_ >= 2])
for lbl, q in [("ilçede 2-9 karşılaştırma köyü", Kr[Kr.nk < 10]), ("10-29", Kr[(Kr.nk >= 10) & (Kr.nk < 30)]), ("30+", Kr[Kr.nk >= 30])]:
    print(f"  {lbl:30s} köy {len(q):5d}, ilçe {q.ilce_key.nunique():3d}: ort. hata {q.e.mean():+.2f}, RMSE {math.sqrt((q.e**2).mean()):.1f} log puan")
print("\n=== 3. ortak destek: Alevi köyünün değeri ilçesindeki karşılaştırma köylerinin [en küçük, en büyük] aralığının dışında mı ===")
for lbl, msk in [("1-9", d.nK.between(1, 9)), ("10+", d.nK >= 10)]:
    A_ = d[(d.alevi == 1) & msk]; out = {}
    for c in ["lkm", "gain_pk", "turn_deg_per_km", "up"]:
        lo = d[d.alevi == 0].groupby("ilce_key")[c].min(); hi = d[d.alevi == 0].groupby("ilce_key")[c].max(); out[c] = round(100 * ((A_[c] < A_.ilce_key.map(lo)) | (A_[c] > A_.ilce_key.map(hi))).mean())
    print(f"  ilçede {lbl} karşılaştırma köyü: Alevi köyü {len(A_)} | aralık dışında kalan %: {out}")
