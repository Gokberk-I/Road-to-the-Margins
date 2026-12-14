#!/usr/bin/env python3
"""ll31_buyuksehir.py — büyükşehir illeri (Stratum B), ana makalenin spesifikasyonu ve örneklem kuralıyla (2026-11-19)
Panel: scripts/outcome/access_time/stratumB_panel.parquet (21 il; Hatay/Adana/Mersin çerçevede yok). Köy = 2012 köy listesi (6360 öncesi).
Kural (A ile aynı): Alevi = Kenanoğlu listesi + 1.5 km içinde Nişanyan Alevi noktası (alevi_ethnic_split.label, nomatch==0);
  karşılaştırma = ikisi de demiyor (Nişanyan Alevi noktasına <=1.5 km ya da aynı ilde aynı adlı ve <=10 km olan kontroller çıkar); km > 2.
Spesifikasyon: LL (log rota km, kare, log dolambaç, tırmanış/km, en dik eğim, kıvrım, keskin viraj) + site arazisi (up, down, dem_slope, dem_tri),
  ilçe FE, ilçe kümeli SE. Ayrıca site arazisiz ve saniye sürümleri; non-metro (A) karşılığı aynı satırlarla.
Kullanım: LL_ORNEKLEM=A PYTHONPATH=/tmp/pylib python3 ll31_buyuksehir.py <repo kökü> > A/ll31_buyuksehir_A.txt
"""
import sys, os, math, io, contextlib, re, unicodedata
import numpy as np, pandas as pd
REPO = os.path.abspath(sys.argv[1]); HK = os.path.join(REPO, "analysis"); AT = os.path.join(REPO, "scripts/outcome/access_time"); sys.path.insert(0, HK); sys.path.insert(0, AT)
from ll_ortak import feV, yaz, LL, SITE, COV_LL, yukle
cwd = os.getcwd(); os.chdir(AT)
with contextlib.redirect_stdout(io.StringIO()):
    from alevi_ethnic_split import label
    B = pd.read_parquet("stratumB_panel.parquet"); B["koy_id"] = B.koy_id.astype(str); n0 = len(B); B = label(B.copy())
os.chdir(cwd)
print(f"panel {n0} köy (Alevi {int((B.alevi==1).sum())}); Nişanyan teyitsiz Alevi {int(((B.alevi==1)&(B.alevi_nomatch==1)).sum())} çıkar")
B = B[(B.alevi == 0) | (B.alevi_nomatch == 0)].copy()
TR = str.maketrans({"İ": "I", "ı": "I", "i": "I", "Ş": "S", "ş": "S", "Ğ": "G", "ğ": "G", "Ü": "U", "ü": "U", "Ö": "O", "ö": "O", "Ç": "C", "ç": "C", "Â": "A", "â": "A", "Î": "I", "î": "I", "Û": "U", "û": "U"})
def key(s): s = unicodedata.normalize("NFKD", str(s).translate(TR).upper()); return re.sub(r"[^A-Z0-9]", "", "".join(c for c in s if not unicodedata.combining(c)))
cf = pd.read_csv(os.path.join(AT, "stratumB_control_fetch.csv"), dtype={"koy_id": str}); tr = pd.read_csv(os.path.join(AT, "stratumB_treated.csv"), dtype={"koy_id": str})
co = pd.concat([cf[["koy_id", "koy_lat", "koy_lon"]], tr[["koy_id", "koy_lat", "koy_lon"]]]).drop_duplicates("koy_id").rename(columns={"koy_lat": "lat", "koy_lon": "lon"}); B = B.merge(co, on="koy_id", how="left")
B["name"] = [k[len(f"CT_{il}_{ic}_"):] if str(k).startswith(f"CT_{il}_{ic}_") else np.nan for k, il, ic in zip(B.koy_id, B.k_il, B.k_ilce)]
na = pd.read_csv(os.path.join(REPO, "cikti/tam/nisanyan_alevi.csv")); no = pd.read_csv(os.path.join(REPO, "cikti/tam/nisanyan_only_alevi.csv"))
nis = pd.concat([na[["modern_ad", "il", "lat", "lon"]], no[["modern_ad", "il", "lat", "lon"]]]).drop_duplicates(); nis["lat"] = pd.to_numeric(nis.lat, errors="coerce"); nis["lon"] = pd.to_numeric(nis.lon, errors="coerce")
P = np.radians(nis[["lat", "lon"]].dropna().values)
def nk(lat, lon):
    if not np.isfinite(lat): return np.nan
    a, b = math.radians(lat), math.radians(lon); h = np.sin((P[:, 0] - a) / 2) ** 2 + math.cos(a) * np.cos(P[:, 0]) * np.sin((P[:, 1] - b) / 2) ** 2; return float((2 * 6371 * np.arcsin(np.sqrt(h))).min())
B["d_nis"] = [nk(a, b) if c == 0 else np.nan for a, b, c in zip(B.lat, B.lon, B.alevi)]
lut = {}
for r in nis.itertuples(): lut.setdefault((key(r.il), key(r.modern_ad)), []).append((r.lat, r.lon))
def nh(r):
    if r.alevi == 1 or not isinstance(r.name, str): return False
    pts = lut.get((key(r.k_il), key(r.name)))
    if not pts: return False
    return any(np.isfinite(la) and np.isfinite(r.lat) and math.hypot((la - r.lat) * 111, (lo - r.lon) * 85) <= 10 for la, lo in pts) or not np.isfinite(r.lat)
B["name_hit"] = B.apply(nh, axis=1); B["suspect"] = ((B.alevi == 0) & ((B.d_nis <= 1.5) | B.name_hit)).astype(int)
print(f"şüpheli kontrol (A kuralı): {int(B.suspect.sum())} / {int((B.alevi==0).sum())}")
T = pd.read_csv(os.path.join(REPO, "cikti/tam/koy_terrain_metro_srtm.csv"), dtype={"koy_id": str})[["koy_id", "dem_slope", "dem_tri"]]
ev = pd.concat([pd.read_parquet(os.path.join(AT, f), columns=["koy_id", "village_elev_m", "district_elev_m"]) for f in ["stratumB_treated_routes.parquet", "stratumB_control_routes.parquet"]]).drop_duplicates("koy_id"); ev["koy_id"] = ev.koy_id.astype(str)
B = B.merge(T, on="koy_id", how="left").merge(ev, on="koy_id", how="left"); r = B.village_elev_m - B.district_elev_m; B["up"] = r.clip(lower=0); B["down"] = (-r).clip(lower=0)
B = B[B.km > 2].copy(); B["ly"] = np.log(B.duration_s.astype(float)); B["lkm"] = np.log(B.km); B["lkm2"] = B.lkm ** 2; B["lcirc"] = np.log(B.circuity.clip(lower=1)); B["gain_pk"] = B.elev_gain_m / B.km; B["duration_s"] = B.duration_s.astype(float)
def bilgi(D): bo = int(D.groupby("ilce_key").alevi.nunique().eq(2).sum()); return f"[N={len(D)}, Alevi={int(D.alevi.sum())}, ilçe={D.ilce_key.nunique()}, iki gruplu ilçe={bo}, il={D.k_il.nunique()}]"
SN = ["km", "km2", "circuity", "elev_gain_m", "max_grade_pct", "turn_deg_per_km", "sharp_per_km"] + SITE
A = yukle(REPO)
print("\n=== büyükşehir (B) ve büyükşehir dışı (A), aynı kural ve spesifikasyon ===")
for lbl, D in [("büyükşehir, A kuralı", B[B.suspect == 0].dropna(subset=LL + ["ly"])), ("büyükşehir, şüpheliler dahil", B.dropna(subset=LL + ["ly"])), ("büyükşehir dışı (makale)", A)]:
    s = f"  {lbl:30s} {bilgi(D)}\n"
    for l2, cols, y, k, br in [("log süre, rota + site (ana)", LL, "ly", 100, "%"), ("log süre, yalnız rota", COV_LL, "ly", 100, "%"), ("saniye, rota + site", SN, "duration_s", 1, " sn")]:
        b, V = feV(D, ["alevi"] + cols, y); s += f"      {l2:28s} {yaz(b, V, k=k, birim=br)}\n"
    print(s, end="")
Bm = B[B.suspect == 0].dropna(subset=LL + ["ly"]); print("\n  il başına Alevi köyü (B, A kuralı):", Bm[Bm.alevi == 1].k_il.value_counts().to_dict())
print("  ortalama süre dk: Alevi %.1f, diğer %.1f; rota km: %.1f / %.1f" % (Bm[Bm.alevi==1].duration_s.mean()/60, Bm[Bm.alevi==0].duration_s.mean()/60, Bm[Bm.alevi==1].km.mean(), Bm[Bm.alevi==0].km.mean()))
