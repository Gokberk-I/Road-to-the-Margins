#!/usr/bin/env python3
"""ll29_google_yuzey_adim.py — Google'ın tahmini hızı yol yüzeyini görüyor mu: rota adımı düzeyinde sınama (2026-11-19)
Veri: route_steps_belt.csv (Routes API legs.steps: adım uzunluğu + staticDuration; 2.966 köy) ve köyün rota çizgisi; dört ilin envanteri.
Kurulum: rota çizgisi 25 m aralıkla noktalanır, adımlar kümülatif uzunlukla çizgiye yerleştirilir (çizgi uzunluğuna ölçeklenir).
  Her nokta en yakın envanter bağlantı yolu segmentinin yüzeyini alır (<=100 m; köy içi yollar hariç).
  Adım için: envanter kapsama payı, kaplamalı pay, kıvrım (derece/km; adımın ilk ve son 50 m'si hariç), köyden uzaklık.
Örneklem: uzunluğu >= 300 m, süresi > 0, envanter kapsaması >= 0.8 olan adımlar (yani tamamı il özel idaresi köy yolu üzerinde).
Model: log hız (km/sa) ~ kaplamalı pay + log uzunluk + kıvrım + köyden uzaklık; (a) ilçe FE, (b) köy FE (aynı rotanın adımları); SE ilçe kümeli.
Ek: aynı yüzeyde Alevi köyünün adımları daha mı yavaş (ilçe FE).
Kullanım: PYTHONPATH=/tmp/pylib python3 ll29_google_yuzey_adim.py <repo kökü> > A/ll29_google_yuzey_adim.txt
"""
import sys, os, math, runpy, io, contextlib
import numpy as np, pandas as pd
REPO = os.path.abspath(sys.argv[1]); HK = os.path.join(REPO, "analysis"); AT = os.path.join(REPO, "scripts/outcome/access_time"); sys.path.insert(0, HK)
from ll_ortak import feV, pz
with contextlib.redirect_stdout(io.StringIO()):
    g21 = runpy.run_path(os.path.join(HK, "ll21_envanter_esleme.py"), run_name="ll21"); g22 = runpy.run_path(os.path.join(HK, "ll22_rota_envanter.py"), run_name="ll22")
noktala, coz, Izgara = g21["noktala"], g22["coz"], g22["Izgara"]; OKU = {"TOKAT": g21["tokat"], "SIVAS": g21["sivas"], "ERZINCAN": g21["erzincan"], "AMASYA": g21["amasya"]}
def yog(a, adim):
    s = np.hypot(*(a[1:] - a[:-1]).T); n = np.maximum(1, np.ceil(s / adim).astype(int)); i = np.repeat(np.arange(len(s)), n); st = np.repeat(np.cumsum(n) - n, n); t = (np.arange(n.sum()) - st + 0.5) / n[i]
    return a[i] + t[:, None] * (a[i + 1] - a[i]), (s / n)[i], (np.cumsum(s) - s)[i] + t * s[i]
d = pd.read_pickle("/tmp/ll_ortak_panel_v2.pkl"); d["il"] = d.ilce_key.str.split("|").str[0]; d = d.set_index("koy_id")
ST = pd.read_csv(os.path.join(AT, "route_steps_belt.csv"), dtype={"koy_id": str}); pol = pd.concat([pd.read_parquet(os.path.join(AT, f), columns=["koy_id", "polyline"]) for f in ["access_control_stratumA.parquet", "access_treatment_relaxed.parquet"]]); pol["koy_id"] = pol.koy_id.astype(str); pol = pol.dropna().drop_duplicates("koy_id").set_index("koy_id").polyline
rows = []; yon = []
for il, oku in OKU.items():
    ks = [k for k in ST.koy_id.unique() if k in d.index and d.at[k, "il"] == il and k in pol.index]
    if not ks: continue
    lat0 = d.loc[ks, "lat"].mean(); kx = math.cos(math.radians(lat0)) * 111.32; ky = 110.574; SX, SY, SP = [], [], []
    for sg in oku():
        if sg["paved"] is None or sg["ici"]: continue
        P0, L = noktala(sg["paths"])
        if not len(P0) or not (0 < L <= 50): continue
        for pa in sg["paths"]:
            a = np.asarray(pa, float)[:, :2]
            if len(a) < 2: continue
            Q, _, _ = yog(np.column_stack([a[:, 0] * kx, a[:, 1] * ky]), 0.025); SX.append(Q[:, 0]); SY.append(Q[:, 1]); SP.append(np.full(len(Q), float(sg["paved"])))
    SX, SY, SP = map(np.concatenate, (SX, SY, SP)); G = Izgara(SX, SY)
    for k in ks:
        r = d.loc[k]; ll = np.array(coz(pol[k]), float); a = np.column_stack([ll[:, 1] * kx, ll[:, 0] * ky]); d0 = math.hypot(a[0, 0] - r.lon * kx, a[0, 1] - r.lat * ky); d1 = math.hypot(a[-1, 0] - r.lon * kx, a[-1, 1] - r.lat * ky); yon.append(d0 <= d1)
        if d1 < d0: a = a[::-1]
        P, W, C = yog(a, 0.025); D, BI = G.yakin(P[:, 0], P[:, 1]); m = D <= 0.10; pav = np.where(m, SP[BI.clip(min=0)], np.nan)
        hd = np.degrees(np.arctan2(np.diff(P[::2, 1]), np.diff(P[::2, 0]))); dh = np.abs((np.diff(hd) + 180) % 360 - 180); Ch = C[::2][1:-1]
        s = ST[ST.koy_id == k].sort_values("step_idx"); tot = s.dist_m.sum() / 1000; sc = C[-1] / tot if tot > 0 else 1; e = s.cum_dist_m.values / 1000 * sc; b0 = e - s.dist_m.values / 1000 * sc
        for (_, st), lo, hi in zip(s.iterrows(), b0, e):
            ix = (C >= lo) & (C < hi)
            if not ix.any(): continue
            cov = m[ix].mean(); pv = np.nanmean(pav[ix]) if m[ix].any() else np.nan; jx = (Ch >= lo + 0.05) & (Ch < hi - 0.05); km_ = max(hi - lo - 0.1, 1e-3)
            rows.append((k, il, r.ilce_key, int(r.alevi), int(r.suspect), st.step_idx, st.dist_m, st.dur_s, cov, pv, dh[jx].sum() / km_ if jx.any() else 0.0, (lo + hi) / 2, st.maneuver))
A = pd.DataFrame(rows, columns=["koy_id", "il", "ilce_key", "alevi", "suspect", "adim", "dist_m", "dur_s", "kapsam", "pav", "kivrim", "konum_km", "manevra"])
print(f"köy {A.koy_id.nunique()} (rota çizgisi köyden başlıyor: %{100*np.mean(yon):.0f}), adım {len(A)}")
A = A[(A.dist_m >= 300) & (A.dur_s > 0)].copy(); A["hiz"] = A.dist_m / A.dur_s * 3.6; A = A[A.hiz < 150]; A["lh"] = np.log(A.hiz); A["ld"] = np.log(A.dist_m); A["lk"] = np.log1p(A.kivrim); A["lp"] = np.log1p(A.konum_km)
B = A[(A.kapsam >= 0.8) & A.pav.notna() & (A.suspect == 0)].copy(); B["pav100"] = 100 * B.pav
print(f"tamamı köy yolu üzerindeki adımlar (kapsam >= 0.8, >= 300 m, şüpheli köyler hariç): {len(B)} adım, {B.koy_id.nunique()} köy, {B.ilce_key.nunique()} ilçe, {B.dist_m.sum()/1000:.0f} km")
B["sinif"] = np.where(B.pav >= 0.9, "kaplamalı (>=%90)", np.where(B.pav <= 0.1, "kaplamasız (<=%10)", "karışık"))
print("\n=== 1. ham: yüzeye göre Google hızı (km ağırlıklı ort. km/sa) ===")
for t, x in B.groupby("sinif"): print(f"  {t:20s} adım {len(x):5d}, {x.dist_m.sum()/1000:6.0f} km | hız {(x.dist_m.sum()/x.dur_s.sum())*3.6:5.1f} km/sa | medyan adım hızı {x.hiz.median():5.1f} | kıvrım medyan {x.kivrim.median():.0f} °/km")
def s_(b, V, i=0, k=1): se = math.sqrt(V[i, i]); return f"{k*b[i]:+.2f} (SE {k*se:.2f}, p={pz(b[i], se):.3f})"
print("\n=== 2. log hız x100 ~ kaplamalı pay (0→1) ===")
for fe, l in [("ilce_key", "ilçe FE"), ("koy_id", "köy FE (aynı rotanın adımları)")]:
    Q = B[B.groupby(fe).pav.transform("nunique") > 1] if fe == "koy_id" else B
    b, V = feV(Q, ["pav", "ld", "lk", "lp"], "lh", fe=fe); print(f"  {l:32s} adım {len(Q):5d}, köy {Q.koy_id.nunique():4d}: kaplamalı pay {s_(b, V, 0, 100)} | log uzunluk {s_(b, V, 1, 100)} | log kıvrım {s_(b, V, 2, 100)}")
Bx = B[B.sinif != "karışık"].copy(); Bx["kap"] = (Bx.pav >= 0.9).astype(float)
for fe, l in [("ilce_key", "ilçe FE"), ("koy_id", "köy FE")]:
    Q = Bx[Bx.groupby(fe).kap.transform("nunique") > 1] if fe == "koy_id" else Bx; b, V = feV(Q, ["kap", "ld", "lk", "lp"], "lh", fe=fe); print(f"  yalnız saf adımlar, {l:22s} adım {len(Q):5d}: kaplamalı (1) - kaplamasız (0) {s_(b, V, 0, 100)}")
print("\n=== 3. aynı yüzeyde Alevi köyünün adımı daha mı yavaş (ilçe FE; log hız x100) ===")
b, V = feV(B, ["alevi", "pav", "ld", "lk", "lp"], "lh"); print(f"  tüm köy yolu adımları: Alevi {s_(b, V, 0, 100)} | kaplamalı pay {s_(b, V, 1, 100)}")
for t in ["kaplamalı (>=%90)", "kaplamasız (<=%10)"]:
    Q = B[B.sinif == t]; b, V = feV(Q, ["alevi", "ld", "lk", "lp"], "lh"); print(f"  yalnız {t:20s} adım {len(Q):5d}: Alevi {s_(b, V, 0, 100)}")
B["axp"] = B.alevi * B.pav; b, V = feV(B, ["alevi", "pav", "axp", "ld", "lk", "lp"], "lh"); print(f"  etkileşim: Alevi {s_(b, V, 0, 100)} | kaplamalı pay {s_(b, V, 1, 100)} | Alevi x kaplamalı pay {s_(b, V, 2, 100)}")
print("\n=== 4. kıyas: envanter dışındaki adımlarda (kapsam <= 0.2) hız ve Alevi farkı ===")
Cq = A[(A.kapsam <= 0.2) & (A.suspect == 0)]; b, V = feV(Cq, ["alevi", "ld", "lk", "lp"], "lh"); print(f"  adım {len(Cq)}, {Cq.dist_m.sum()/1000:.0f} km, hız {(Cq.dist_m.sum()/Cq.dur_s.sum())*3.6:.1f} km/sa | Alevi {s_(b, V, 0, 100)}")
print("\n=== 5. dört ilde süre farkının ne kadarı rotadaki kaplamasız köy yolu km'siyle gidiyor (köy düzeyi; log süre x100; LL + ilçe FE; betimsel) ===")
from ll_ortak import yukle, LL, yaz
import os as _o
_o.environ["LL_ORNEKLEM"] = "A"; dd = yukle(REPO); dd["il"] = dd.ilce_key.str.split("|").str[0]
Rt = pd.read_csv(os.path.join(REPO, "cikti/tam/koy_asfalt_rota_4il.csv"), dtype={"koy_id": str}); X = dd[dd.il.isin(list(OKU))].merge(Rt[["koy_id", "env_km_100", "pct_100"]], on="koy_id").dropna(subset=["pct_100"]); X["topr"] = X.env_km_100 * (1 - X.pct_100 / 100); X["kap"] = X.env_km_100 - X.topr
X["topr_pay"] = 100 * X.topr / X.km; X["kap_pay"] = 100 * X.kap / X.km
b0, V0 = feV(X, ["alevi"] + LL, "ly"); b1, V1 = feV(X, ["alevi", "topr_pay", "kap_pay"] + LL, "ly")
print(f"  N={len(X)}, Alevi={int(X.alevi.sum())} | Alevi {yaz(b0, V0)} -> + rotadaki kaplamasız ve kaplamalı köy yolu payı: {yaz(b1, V1)} | kaplamasız pay (puan başına) {100*b1[1]:+.3f} (SE {100*math.sqrt(V1[1,1]):.3f}), kaplamalı {100*b1[2]:+.3f} | farkın %{100*(1-b1[0]/b0[0]):.0f}'i")
