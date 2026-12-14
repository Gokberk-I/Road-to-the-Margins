# -*- coding: utf-8 -*-
"""
16b — Mezhep mi parti mi? CHP'ye oy veren Sunni koyler ve muhalefet egimi placebo'su.

Soru: Alevi koylerinin erisim cezasi, Alevilikten mi yoksa muhalefet (CHP) oyundan mi?
  - Partizan hikaye dogruysa: CHP'ye (veya genel olarak AKP-disi partilere) oy veren SUNNI
    koyler de ilce icinde yavas olmali.
  - Mezhep hikayesi dogruysa: CHP-Sunni koylerde ceza ~0, Alevi cezasi yerinde.

Oy: 2011 milletvekili secimi, koy duzeyi (16a ile yeniden eslendi; 2023 saglamlik).
Kontaminasyon: yuksek-CHP "kontrol" koyleri listede olmayan Alevi koyleri olabilir.
  Isaret ('suspect'): Nisanyan'in Alevi dedigi bir noktaya <=1.5 km, ya da ayni ilde ayni
  ada sahip Nisanyan-Alevi kaydi (koordinat varsa <=10 km). Isaretli kontroller ana
  orneklemden cikarilir; saglamlikta ayri kukla olarak tutulur (Alevi'ye benzer ceza
  gostermeleri isaretin dogrulugunu destekler).
Kurt-Sunni koyler ayri kukla (onceki placebo).
Kullanim: python3 -I 16b_partizan_placebo.py <repo> <koy_oy.csv> <terrain.csv> <nisanyan_only.csv>
"""
import os, sys, io, contextlib, math, re, unicodedata
import numpy as np, pandas as pd
REPO, OY, TERR, NONLY = sys.argv[1:5]
AT = os.path.join(REPO, "scripts/outcome/access_time"); sys.path.insert(0, AT); os.chdir(AT)
with contextlib.redirect_stdout(io.StringIO()):
    from alevi_ethnic_split import label
    el = label(pd.read_parquet("allvillage_stratumA_panel.parquet"))
el["koy_id"] = el.koy_id.astype(str)

# ---------------- estimator ----------------
def ncdf(z): return 0.5 * (1 + math.erf(z / math.sqrt(2)))
def pz(b, se): return 2 * (1 - ncdf(abs(b / se)))
def fe(d, cols, y):
    g = d.groupby("ilce_key"); ydm = (d[y] - g[y].transform("mean")).values
    X = np.column_stack([(d[c] - g[c].transform("mean")).values for c in cols])
    XtXi = np.linalg.pinv(X.T @ X); b = XtXi @ (X.T @ ydm); u = ydm - X @ b; M = np.zeros((len(cols),) * 2)
    idx = list(d.groupby("ilce_key").indices.values())
    for ix in idx:
        s = X[ix].T @ u[ix]; M += np.outer(s, s)
    G, N, K = len(idx), len(d), len(cols); c = (G / (G - 1)) * ((N - 1) / (N - K))
    return b, c * XtXi @ M @ XtXi, X, ydm, idx, XtXi, c
def wild(d, cols, y, B=1999, seed=7):
    """Rademacher wild cluster bootstrap-t for the FIRST column, null imposed."""
    b, V, X, ydm, idx, XtXi, c = fe(d, cols, y); t0 = b[0] / math.sqrt(V[0, 0])
    Xr = X[:, 1:]; fit = Xr @ np.linalg.lstsq(Xr, ydm, rcond=None)[0]; ur = ydm - fit
    rng = np.random.default_rng(seed); K = X.shape[1]; hits = 0
    for _ in range(B):
        w = np.empty(len(ydm))
        for ix in idx: w[ix] = 1.0 if rng.random() < .5 else -1.0
        ys = fit + ur * w; bs = XtXi @ (X.T @ ys); us = ys - X @ bs; M = np.zeros((K, K))
        for ix in idx:
            s = X[ix].T @ us[ix]; M += np.outer(s, s)
        if abs(bs[0] / math.sqrt((c * XtXi @ M @ XtXi)[0, 0])) >= abs(t0): hits += 1
    return (hits + 1) / (B + 1)
def ln(lbl, b, se, extra=""):
    print(f"  {lbl:60s} {b:+8.2f}  SE {se:6.2f}  p={pz(b, se):.3f}{extra}")
def report(d, terms, ctrl, y, title, contrast=None, boot=None):
    b, V, *_ = fe(d, terms + ctrl, y)
    print(f" {title}  [N={len(d)}, districts={d.ilce_key.nunique()}]")
    for j, t in enumerate(terms):
        n_t = int(d[t].sum()) if set(d[t].unique()) <= {0, 1} else None
        ln(f"{t}" + (f" (n={n_t}, in {int((d.groupby('ilce_key')[t].sum() > 0).sum())} districts)" if n_t is not None else ""), b[j], math.sqrt(V[j, j]))
    if contrast:
        i, k = terms.index(contrast[0]), terms.index(contrast[1])
        e = b[i] - b[k]; s = math.sqrt(V[i, i] + V[k, k] - 2 * V[i, k])
        extra = ""
        if boot:   # reparametrise: y = c*(A+C) + (a-c)*A  -> wild on A
            d2 = d.copy(); d2["_sum"] = d2[contrast[0]] + d2[contrast[1]]; d2["_diff"] = d2[contrast[0]]
            others = [t for t in terms if t not in contrast]
            extra = f" | wild p={wild(d2, ['_diff', '_sum'] + others + ctrl, y):.3f}"
        ln(f"contrast {contrast[0]} - {contrast[1]}", e, s, extra)
    return b, V

# ---------------- data ----------------
TR = str.maketrans({"İ": "I", "Ş": "S", "Ğ": "G", "Ü": "U", "Ö": "O", "Ç": "C", "ı": "I", "i": "I", "ş": "S", "ğ": "G", "ü": "U", "ö": "O", "ç": "C"})
def key(s): return re.sub(r"[^A-Z0-9]", "", "".join(ch for ch in unicodedata.normalize("NFKD", str(s).upper().translate(TR)) if not unicodedata.combining(ch)))
o = pd.read_csv(OY, dtype={"koy_id": str})
ks = pd.read_parquet("kurt_placebo_panel.parquet")[["koy_id", "kurt_sunni"]]; ks["koy_id"] = ks.koy_id.astype(str)
tv = pd.read_csv("treatment_villages_relaxed.csv", dtype={"koy_id": str})[["koy_id", "nm_lat", "nm_lon"]].rename(columns={"nm_lat": "lat", "nm_lon": "lon"})
c1 = pd.read_csv("control_geocoded_stratumA.csv", dtype={"ctrl_koy_id": str})[["ctrl_koy_id", "koy_lat", "koy_lon"]].rename(columns={"ctrl_koy_id": "koy_id", "koy_lat": "lat", "koy_lon": "lon"})
c2 = pd.read_csv("koyler_control_stratumA.csv", dtype={"koy_id": str})[["koy_id", "koy_lat", "koy_lon"]].rename(columns={"koy_lat": "lat", "koy_lon": "lon"})
# 2026-11-23 (ll45a): 47 karşılaştırma köyünün rotası önceki turun koordinatlarıyla alınmıştı; o dosya da eklenir (mevcut koordinatlar önceliklidir)
c3 = pd.read_csv("control_reuse_coords_stratumA.csv", dtype={"ctrl_koy_id": str})[["ctrl_koy_id", "koy_lat", "koy_lon"]].rename(columns={"ctrl_koy_id": "koy_id", "koy_lat": "lat", "koy_lon": "lon"})
xy = pd.concat([tv, c1, c2, c3]).dropna().drop_duplicates("koy_id")
T = pd.read_csv(TERR); T["koy_id"] = T.koy_id.astype(str)
ev = pd.concat([pd.read_parquet("access_control_stratumA.parquet", columns=["koy_id", "village_elev_m", "district_elev_m"]),
                pd.read_parquet("access_treatment_relaxed.parquet", columns=["koy_id", "village_elev_m", "district_elev_m"])]).drop_duplicates("koy_id")
ev["koy_id"] = ev.koy_id.astype(str)
d = el.merge(o.drop(columns=["k_il", "k_ilce", "alevi", "alevi_nomatch"]), on="koy_id", how="left") \
      .merge(ks, on="koy_id", how="left").merge(xy, on="koy_id", how="left").merge(T, on="koy_id", how="left").merge(ev, on="koy_id", how="left")
d = d[~((d.alevi == 1) & (d.alevi_nomatch == 1))].copy()
# 2026-11-23 (ll45a): 100 m kuralı karşılaştırma köylerine panel düzeyinde de uygulanır. c3 ile koordinat kazanan 47 köyün 46'sı
# listeli bir köyle aynı noktada (koordinat listeli köyden devralınmış, rota da o noktadan); bunlar karşılaştırma köyü olamaz.
_P = np.radians(tv[["lat", "lon"]].dropna().astype(float).values)
def _nk(la, lo):
    if np.isnan(la): return np.nan
    a_, b_ = math.radians(la), math.radians(lo); h_ = np.sin((_P[:, 0] - a_) / 2) ** 2 + math.cos(a_) * np.cos(_P[:, 0]) * np.sin((_P[:, 1] - b_) / 2) ** 2
    return float((2 * 6371 * np.arcsin(np.sqrt(h_))).min())
d["d_list"] = [_nk(a_, b_) if c_ == 0 else np.nan for a_, b_, c_ in zip(d.lat.astype(float), d.lon.astype(float), d.alevi)]
d = d[~((d.alevi == 0) & (d.d_list < 0.1))].copy()
d["ks"] = ((d.kurt_sunni == 1) & (d.alevi == 0)).astype(int)
r = d.village_elev_m - d.district_elev_m; d["up"] = r.clip(lower=0); d["down"] = (-r).clip(lower=0)
d["ylog"] = np.log(d.duration_s)

# ---- contamination flag (controls) ----
na = pd.read_csv(os.path.join(REPO, "cikti/tam/nisanyan_alevi.csv")); no = pd.read_csv(NONLY)
nis = pd.concat([na[["modern_ad", "il", "lat", "lon"]], no[["modern_ad", "il", "lat", "lon"]]]).drop_duplicates()
P = np.radians(nis[["lat", "lon"]].dropna().values)
def nearest_km(lat, lon):
    if np.isnan(lat): return np.nan
    a, b = math.radians(lat), math.radians(lon); dl = P[:, 0] - a; dg = P[:, 1] - b
    h = np.sin(dl / 2) ** 2 + math.cos(a) * np.cos(P[:, 0]) * np.sin(dg / 2) ** 2
    return float((2 * 6371 * np.arcsin(np.sqrt(h))).min())
d["d_nis"] = [nearest_km(a, b) if c == 0 else np.nan for a, b, c in zip(d.lat, d.lon, d.alevi)]
nis["k"] = nis.modern_ad.map(key); nis["kil"] = nis.il.map(key)
lut = {}
for rr in nis.itertuples(): lut.setdefault((rr.kil, rr.k), []).append((rr.lat, rr.lon))
def name_hit(rw):
    if rw.alevi == 1 or not isinstance(rw["name"], str): return False
    pts = lut.get((key(rw.k_il), key(rw["name"])))
    if not pts: return False
    if np.isnan(rw.lat): return True
    return any((not np.isnan(la)) and math.hypot((la - rw.lat) * 111, (lo - rw.lon) * 85) <= 10 for la, lo in pts)
d["name_hit"] = d.apply(name_hit, axis=1)
d["suspect"] = ((d.alevi == 0) & ((d.d_nis <= 1.5) | d.name_hit)).astype(int)

CTRL = ["km", "km2", "circuity", "elev_gain_m", "max_grade_pct", "turn_deg_per_km", "sharp_per_km"]
SITE = ["up", "down", "dem_slope", "dem_tri"]
BELT = ["SIVAS", "TOKAT", "CORUM", "AMASYA", "ERZINCAN", "ADIYAMAN"]
WEST = ["CANAKKALE", "EDIRNE", "KIRKLARELI", "TEKIRDAG", "BALIKESIR"]
V = d[d.chp11.notna()].copy()
for c in ["chp11", "akp11", "mhp11", "chp23", "akp23"]: V[c + "_10"] = V[c] / 10
V["opp11_10"] = (100 - V.akp11) / 10

print("=== 0. sample ===")
print(f"corroborated panel {len(d)} (A {int(d.alevi.sum())}); with 2011 village vote {len(V)} (A {int(V.alevi.sum())}, controls {int((V.alevi==0).sum())})")
print(f"vote match rate: Alevi {V.alevi.sum()/d.alevi.sum():.3f}, controls {(V.alevi==0).sum()/(d.alevi==0).sum():.3f}")
b0, V0, *_ = fe(d, ["alevi"] + CTRL, "duration_s"); b1, V1, *_ = fe(V, ["alevi"] + CTRL, "duration_s")
print(f"headline on full corroborated {b0[0]:+.2f} (SE {math.sqrt(V0[0,0]):.2f}) | on vote-matched {b1[0]:+.2f} (SE {math.sqrt(V1[0,0]):.2f})")
print(f"suspect controls: {int(V.suspect.sum())} of {int((V.alevi==0).sum())}; by 2011 CHP: <30% {100*V[(V.alevi==0)&(V.chp11<30)].suspect.mean():.1f}% suspect, >=30% {100*V[(V.alevi==0)&(V.chp11>=30)].suspect.mean():.1f}%, >=50% {100*V[(V.alevi==0)&(V.chp11>=50)].suspect.mean():.1f}%")
print(f"2011 CHP median: Alevi {V[V.alevi==1].chp11.median():.1f}, clean Sunni-Turk controls {V[(V.alevi==0)&(V.ks==0)&(V.suspect==0)].chp11.median():.1f}, suspect {V[V.suspect==1].chp11.median():.1f}, KS {V[V.ks==1].chp11.median():.1f}")

M = V[V.suspect == 0].copy()             # main sample: drop suspected unlisted-Alevi controls
for t in [20, 30, 40, 50]: M[f"chps{t}"] = ((M.alevi == 0) & (M.ks == 0) & (M.chp11 >= t)).astype(int)
print("\n=== 1. validation of the contamination flag (suspect kept as its own dummy) ===")
W = V.copy(); W["chps30"] = ((W.alevi == 0) & (W.ks == 0) & (W.suspect == 0) & (W.chp11 >= 30)).astype(int)
report(W, ["alevi", "suspect", "chps30", "ks"], CTRL, "duration_s", "duration, headline controls")

print("\n=== 2. MAIN: Alevi vs CHP-voting Sunni villages, within district (suspects dropped) ===")
report(M, ["alevi", "chps30", "ks"], CTRL, "duration_s", "CHP>=30% (2011)", contrast=("alevi", "chps30"), boot=True)
for t in [20, 40, 50]:
    report(M, ["alevi", f"chps{t}", "ks"], CTRL, "duration_s", f"CHP>={t}% (2011)", contrast=("alevi", f"chps{t}"))
b, Vv, *_ = fe(M, ["chps30", "alevi", "ks"] + CTRL, "duration_s")
print(f"  wild p for chps30 = 0: {wild(M, ['chps30', 'alevi', 'ks'] + CTRL, 'duration_s'):.3f} | minimum detectable (80% power, 5%) ~ {2.8*math.sqrt(Vv[0,0]):.0f} s")

print("\n=== 3. same, by region ===")
for reg, lbl in [(BELT, "belt (6 §2 provinces)"), (WEST, "Thrace + Canakkale + Balikesir"), (None, "outside belt")]:
    s = M[M.k_il.isin(reg)] if reg else M[~M.k_il.isin(BELT)]
    if s.chps30.sum() >= 15 and s.alevi.sum() >= 15:
        report(s, ["alevi", "chps30", "ks"], CTRL, "duration_s", lbl, contrast=("alevi", "chps30"))
    else:
        print(f" {lbl}: CHP-Sunni n={int(s.chps30.sum())}, Alevi n={int(s.alevi.sum())} — too few, not estimated")

print("\n=== 4. partisan gradient among clean Sunni-Turk controls only (no Alevi, no KS, no suspects) ===")
S = M[(M.alevi == 0) & (M.ks == 0)].copy()
for v, nm in [("chp11_10", "CHP share 2011, per 10 pp"), ("opp11_10", "non-AKP share 2011, per 10 pp"), ("mhp11_10", "MHP share 2011, per 10 pp")]:
    b, Vv, *_ = fe(S, [v] + CTRL, "duration_s"); extra = f" | wild p={wild(S, [v] + CTRL, 'duration_s'):.3f}" if v != "mhp11_10" else ""
    ln(f"{nm} [N={len(S)}, G={S.ilce_key.nunique()}]", b[0], math.sqrt(Vv[0, 0]), extra)
Sb = S[S.k_il.isin(BELT)]
for v, nm in [("chp11_10", "belt: CHP share 2011, per 10 pp"), ("opp11_10", "belt: non-AKP share 2011, per 10 pp")]:
    b, Vv, *_ = fe(Sb, [v] + CTRL, "duration_s"); ln(f"{nm} [N={len(Sb)}, G={Sb.ilce_key.nunique()}]", b[0], math.sqrt(Vv[0, 0]))
print(f"  for scale: Alevi vs clean controls is a {M[M.alevi==1].opp11_10.mean()*10 - S.opp11_10.mean()*10:.0f} pp gap in non-AKP share")
b, Vv, *_ = fe(M[M.ks == 0], ["alevi"] + CTRL, "duration_s")
print(f"  implied Alevi penalty if it were purely partisan (CHP slope x CHP gap): see slope above x {(M[M.alevi==1].chp11.mean()-S.chp11.mean())/10:.1f}; observed Alevi {b[0]:+.1f}")

print("\n=== 5. robustness of section 2 (CHP>=30) ===")
R = M.copy(); R.loc[:, "chps30"] = R.chps30
report(R, ["alevi", "chps30", "ks"], CTRL, "ylog", "log duration", contrast=("alevi", "chps30"))
Rs = R.dropna(subset=SITE); report(Rs, ["alevi", "chps30", "ks"], CTRL + SITE, "duration_s", "+ site terrain (village elevation, slope, TRI)", contrast=("alevi", "chps30"))
Re = R[(R.m11 == "exact") & (R.gec11 >= 30)]; report(Re, ["alevi", "chps30", "ks"], CTRL, "duration_s", "exact name match & >=30 valid votes", contrast=("alevi", "chps30"))
R23 = V[(V.suspect == 0) & V.chp23.notna()].copy(); R23["chps30_23"] = ((R23.alevi == 0) & (R23.ks == 0) & (R23.chp23 >= 30)).astype(int)
report(R23, ["alevi", "chps30_23", "ks"], CTRL, "duration_s", "2023 CHP share instead of 2011", contrast=("alevi", "chps30_23"))
Rw = V.copy(); Rw["chps30"] = ((Rw.alevi == 0) & (Rw.ks == 0) & (Rw.chp11 >= 30)).astype(int)
report(Rw, ["alevi", "chps30", "ks"], CTRL, "duration_s", "NO contamination cleaning (suspects kept in CHP-Sunni)", contrast=("alevi", "chps30"))

print("\n=== 6. does village partisanship absorb the Alevi coefficient? (pooled, suspects dropped) ===")
b, Vv, *_ = fe(M, ["alevi", "ks"] + CTRL, "duration_s"); ln("Alevi, no vote control", b[0], math.sqrt(Vv[0, 0]))
b, Vv, *_ = fe(M, ["alevi", "ks", "chp11_10"] + CTRL, "duration_s"); ln("Alevi, + 2011 CHP share", b[0], math.sqrt(Vv[0, 0])); ln("   CHP share per 10 pp", b[2], math.sqrt(Vv[2, 2]))
b, Vv, *_ = fe(M, ["alevi", "ks", "opp11_10"] + CTRL, "duration_s"); ln("Alevi, + 2011 non-AKP share", b[0], math.sqrt(Vv[0, 0])); ln("   non-AKP share per 10 pp", b[2], math.sqrt(Vv[2, 2]))
print("  (caution: Alevi villages are ~90% CHP, so the Alevi-vs-share comparison leans on the overlap region)")
print("  overlap: Alevi villages with CHP<50%:", int(((M.alevi == 1) & (M.chp11 < 50)).sum()), "| clean controls with CHP>=50%:", int(((M.alevi == 0) & (M.ks == 0) & (M.chp11 >= 50)).sum()))

print("\n=== 7. unpacking section 6: slope within Alevi villages, and an interaction ===")
A = M[M.alevi == 1]
for v in ["opp11_10", "chp11_10"]:
    b, Vv, *_ = fe(A, [v] + CTRL, "duration_s"); ln(f"within Alevi villages only: {v} [N={len(A)}]", b[0], math.sqrt(Vv[0, 0]))
A2 = A.assign(grp=np.select([A.chp11 >= 50, A.ind11 >= 30, A.akp11 >= 50], ["CHP>=50", "independent(BDP)>=30", "AKP>=50"], "mixed"))
print("  Alevi villages by 2011 pattern:", A2.grp.value_counts().to_dict())

print("\n=== 8. belt bound: largest partisan-implied penalty consistent with the Sunni gradient ===")
Sb = S[S.k_il.isin(BELT)]; Mb = M[M.k_il.isin(BELT)]
for lbl, SS, MM in [("belt", Sb, Mb), ("all", S, M)]:
    gap = MM[MM.alevi == 1].opp11_10.mean() - SS.opp11_10.mean()
    b, Vv, *_ = fe(SS, ["opp11_10"] + CTRL, "duration_s"); hi = b[0] + 1.96 * math.sqrt(Vv[0, 0])
    ba, Va, *_ = fe(MM, ["alevi", "ks"] + CTRL, "duration_s")
    print(f"  {lbl}: Alevi - clean-control gap in non-AKP share {gap*10:.0f} pp; Sunni slope {b[0]:+.2f} s/10pp (95% upper {hi:+.2f}) -> partisan-implied Alevi penalty <= {hi*gap:+.1f} s; observed Alevi {ba[0]:+.1f} s (SE {math.sqrt(Va[0,0]):.1f})")

print("\n=== 9. same districts only: districts containing both Alevi and CHP-Sunni villages ===")
gg = M.groupby("ilce_key").agg(a=("alevi", "sum"), c=("chps30", "sum")); both = gg[(gg.a > 0) & (gg.c > 0)].index
report(M[M.ilce_key.isin(both)], ["alevi", "chps30", "ks"], CTRL, "duration_s", "districts with both groups", contrast=("alevi", "chps30"), boot=True)
C = M[(M.alevi == 0) & (M.ks == 0)]
print("\n  CHP-Sunni vs other clean controls, raw means:\n", C.groupby("chps30")[["duration_s", "km", "elev_gain_m", "dem_slope", "up", "gec11"]].mean().round(1).to_string())
