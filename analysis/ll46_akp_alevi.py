"""ll46 — Ayna testi: 2011'de AKP'ye oy veren Alevi köylerinde süre farkı (dipnot için; 2026-11-24).
Örneklem A (simetrik kural), oyu eşleşen köyler; spesifikasyon makaledeki oy testiyle aynı
(log süre x100 ~ gruplar + LL + ilçe FE; SE ilçe-kümeli CR1). Referans grup: Alevi olmayan tüm köyler.
Etiket eşlemesi ll2_mezhep_oy.py::karisik_bayrak ile aynı (<1.5 km, aynı il-ilçe). İki bayrak: cokgrup = eşleşen Nişanyan
kaydında birden çok grup (';'); karisik = bu gruplardan en az biri Alevi değil (dipnotta kullanılan tanım).
Kullanım: LL_ORNEKLEM=A PYTHONPATH=/tmp/pylib python3 ll46_akp_alevi.py <repo> > A47/ll46_akp_alevi_A.txt"""
import sys, os, io, contextlib, numpy as np, pandas as pd
sys.path.insert(0, '.')
from ll_ortak import *
REPO = os.path.abspath(os.path.expanduser(sys.argv[1])); AT = os.path.join(REPO, "scripts/outcome/access_time")
d = yukle(REPO); d["y"] = 100 * d.ly

def karisik_bayrak(D):
    cwd0 = os.getcwd(); sys.path.insert(0, AT); os.chdir(AT)
    try:
        with contextlib.redirect_stdout(io.StringIO()): from kurt_placebo import norm, hav
        tv = pd.read_csv("treatment_villages_relaxed.csv", dtype=str)[["koy_id", "nm_lat", "nm_lon"]].drop_duplicates("koy_id")
        na = pd.read_csv(os.path.join(REPO, "cikti/tam/nisanyan_alevi.csv")); na["lat"] = pd.to_numeric(na.lat, errors="coerce"); na["lon"] = pd.to_numeric(na.lon, errors="coerce")
        na["dk"] = na.il.map(norm) + "|" + na.ilce.map(norm); na = na.dropna(subset=["lat", "lon"]); nag = dict(tuple(na.groupby("dk")))
        A = D[D.alevi == 1][["koy_id", "k_il", "k_ilce"]].merge(tv, on="koy_id", how="left")
        A["nm_lat"] = pd.to_numeric(A.nm_lat, errors="coerce"); A["nm_lon"] = pd.to_numeric(A.nm_lon, errors="coerce")
        out = {}
        for r in A.itertuples():
            g = nag.get(norm(r.k_il) + "|" + norm(r.k_ilce))
            if g is None or not np.isfinite(r.nm_lat): out[r.koy_id] = ""; continue
            dd = hav(r.nm_lat, r.nm_lon, g.lat.values, g.lon.values); j = int(np.argmin(dd))
            out[r.koy_id] = str(g.etnik_etiket.values[j]) if dd[j] < 1.5 else ""
        return out
    finally: os.chdir(cwd0)

_lab = d.koy_id.astype(str).map(karisik_bayrak(d)).fillna("")
d["cokgrup"] = (_lab.str.contains(";") & (d.alevi == 1)).astype(int)
d["karisik"] = (d.cokgrup.eq(1) & _lab.map(lambda s: any("alevi" not in q.lower() for q in s.split(";") if q.strip()))).astype(int)
V0 = d.dropna(subset=["akp11", "chp11"]).copy(); V0["lvot"] = np.log(V0.gec11.clip(lower=5))
def s(b, V, i): se = float(np.sqrt(V[i, i])); return f"{b[i]:+.2f} (SE {se:.2f}, p={pz(b[i], se):.3f})"
print(f"örneklem A [N={len(d)}, Alevi={int(d.alevi.sum())}, ilçe={d.ilce_key.nunique()}] | oyu eşleşen [N={len(V0)}, Alevi={int(V0.alevi.sum())}, ilçe={V0.ilce_key.nunique()}]")
b, V = feV(V0, ["alevi"] + LL, "y"); print("TEYİT oy örnekleminde Alevi:", s(b, V, 0))
A = V0[V0.alevi == 1]
print(f"çok gruplu etiketli Alevi köyü: {int(A.cokgrup.sum())}/{len(A)} | bunlardan etiketinde Alevi olmayan bir grup geçen (karisik): {int(A.karisik.sum())}")
print("Alevi köylerinde 2011 AKP payı dağılımı: " + " | ".join(f">={t}: {int((A.akp11>=t).sum())}" for t in (20, 30, 40, 50)))

def kos(D, t, etiket, ek=()):
    D = D.copy(); D["a_akp"] = ((D.alevi == 1) & (D.akp11 >= t)).astype(float); D["a_rest"] = ((D.alevi == 1) & (D.akp11 < t)).astype(float)
    n1 = int(D.a_akp.sum()); g1 = D[D.a_akp == 1].ilce_key.nunique(); n0 = int(D.a_rest.sum())
    b, V = feV(D, ["a_akp", "a_rest"] + list(ek) + LL, "y"); c, se, p = fark(b, V, 1, 0, 1)
    print(f"  {etiket} [N={len(D)}, ilçe={D.ilce_key.nunique()}] AKP>={t} Alevi {n1} köy ({g1} ilçe): {s(b, V, 0)} | diğer Alevi {n0} köy: {s(b, V, 1)} | fark {c:+.2f} (SE {se:.2f}, p={p:.3f})")

for t in (30, 40, 50):
    print(f"\n=== AKP >= {t} (2011) ===")
    a1 = A[A.akp11 >= t]; a0 = A[A.akp11 < t]
    print(f"  betimsel: geçerli oy medyanı {a1.gec11.median():.0f} vs {a0.gec11.median():.0f} | CHP ort. %{a1.chp11.mean():.1f} vs %{a0.chp11.mean():.1f} | Alevi olmayan grup da geçen etiket {int(a1.karisik.sum())}/{len(a1)} vs {int(a0.karisik.sum())}/{len(a0)} | çok gruplu etiket {int(a1.cokgrup.sum())}/{len(a1)} vs {int(a0.cokgrup.sum())}/{len(a0)}")
    kos(V0, t, "tümü")
    kos(V0, t, "+ log geçerli oy", ek=["lvot"])
    kos(V0[V0.karisik == 0], t, "karışık etiketli Alevi hariç")
    kos(V0[V0.karisik == 0], t, "karışık hariç + log geçerli oy", ek=["lvot"])
    kos(V0[V0.cokgrup == 0], t, "çok gruplu etiketlilerin tümü hariç")

print("\n=== Alevi köyleri içinde eğim (ilçe FE; 10 puan başına) ===")
for nm, D in [("tümü", A), ("karışık hariç", A[A.karisik == 0])]:
    D = D.copy(); D["akp10"] = D.akp11 / 10; D["chp10"] = D.chp11 / 10
    for col in ("akp10", "chp10"):
        b, V = feV(D, [col] + LL, "y"); print(f"  {nm} [N={len(D)}, ilçe={D.ilce_key.nunique()}] {col}: {s(b, V, 0)}")

print("\n=== CHP'li Alevi olmayan köylerle birlikte (CHP>=30) ===")
for t in (30, 40):
    D = V0.copy(); D["a_akp"] = ((D.alevi == 1) & (D.akp11 >= t)).astype(float); D["a_rest"] = ((D.alevi == 1) & (D.akp11 < t)).astype(float); D["c"] = ((D.alevi == 0) & (D.chp11 >= 30)).astype(float)
    b, V = feV(D, ["a_akp", "a_rest", "c"] + LL, "y"); c1, se1, p1 = fark(b, V, 1, 0, 1)
    print(f"  AKP>={t}: AKP'li Alevi {s(b, V, 0)} | diğer Alevi {s(b, V, 1)} | CHP'li Alevi olmayan {s(b, V, 2)} | diğer−AKP'li Alevi {c1:+.2f} (SE {se1:.2f}, p={p1:.3f})")
