#!/usr/bin/env python3
"""ll28_asfalt_profil.py — şekil verisi: köyden uzaklığa göre rotadaki köy yolunun asfalt payı, iki grup (dört il) + Tablo için birleşik süre sütunu (2026-11-19)
1. Rota noktaları köyden uzaklık dilimlerine ayrılır (0-1, 1-2, 2-3, 3-5, 5-10, 10-20, 20+ km); her dilimde envanterle çakışan km ve kaplamalı km,
   grup grup toplanır (ham, km ağırlıklı). Ayrıca köy x dilim düzeyinde ilçe FE + LL ile Alevi farkı.
2. Süre: LL + OSRM hız dilimi payları + yol kullanıcıları (ll18 ve ll27'nin kontrolleri birlikte).
Çıktı: cikti/tam/sekil_asfalt_profil.csv (grup x dilim; köy kimliği yok). Kullanım: LL_ORNEKLEM=A PYTHONPATH=/tmp/pylib python3 ll28_asfalt_profil.py <repo> > A/ll28_asfalt_profil_A.txt
"""
import sys, os, math, json, runpy, io, contextlib
import numpy as np, pandas as pd
REPO = os.path.abspath(sys.argv[1]); HK = os.path.join(REPO, "analysis"); AT = os.path.join(REPO, "scripts/outcome/access_time"); sys.path.insert(0, HK)
from ll_ortak import *
with contextlib.redirect_stdout(io.StringIO()):
    g21 = runpy.run_path(os.path.join(HK, "ll21_envanter_esleme.py"), run_name="ll21"); g22 = runpy.run_path(os.path.join(HK, "ll22_rota_envanter.py"), run_name="ll22")
noktala, coz, Izgara = g21["noktala"], g22["coz"], g22["Izgara"]; OKU = {"TOKAT": g21["tokat"], "SIVAS": g21["sivas"], "ERZINCAN": g21["erzincan"], "AMASYA": g21["amasya"]}
def yogun2(a, adim):
    s = np.hypot(*(a[1:] - a[:-1]).T); n = np.maximum(1, np.ceil(s / adim).astype(int)); i = np.repeat(np.arange(len(s)), n); st = np.repeat(np.cumsum(n) - n, n); t = (np.arange(n.sum()) - st + 0.5) / n[i]
    return a[i] + t[:, None] * (a[i + 1] - a[i]), (s / n)[i], (np.cumsum(s) - s)[i] + t * s[i]
d = yukle(REPO); d["il"] = d.ilce_key.str.split("|").str[0]; pol = pd.concat([pd.read_parquet(os.path.join(AT, f), columns=["koy_id", "polyline"]) for f in ["access_control_stratumA.parquet", "access_treatment_relaxed.parquet"]]); pol["koy_id"] = pol.koy_id.astype(str); pol = pol.dropna().drop_duplicates("koy_id").set_index("koy_id").polyline
KEN = [0, 1, 2, 3, 5, 10, 20, 1e9]; AD = ["0-1", "1-2", "2-3", "3-5", "5-10", "10-20", "20+"]; rows = []
for il, oku in OKU.items():
    V = d[(d.il == il) & d.koy_id.isin(pol.index)].reset_index(drop=True); kx = math.cos(math.radians(V.lat.mean())) * 111.32; ky = 110.574; SX, SY, SP = [], [], []
    for sg in oku():
        if sg["paved"] is None or sg["ici"]: continue
        P0, L = noktala(sg["paths"])
        if not len(P0) or not (0 < L <= 50): continue
        for pa in sg["paths"]:
            a = np.asarray(pa, float)[:, :2]
            if len(a) < 2: continue
            Q, _, _ = yogun2(np.column_stack([a[:, 0] * kx, a[:, 1] * ky]), 0.025); SX.append(Q[:, 0]); SY.append(Q[:, 1]); SP.append(np.full(len(Q), float(sg["paved"])))
    SX, SY, SP = map(np.concatenate, (SX, SY, SP)); G = Izgara(SX, SY)
    for r in V.itertuples():
        ll = np.array(coz(pol[r.koy_id]), float); a = np.column_stack([ll[:, 1] * kx, ll[:, 0] * ky])
        if math.hypot(a[-1, 0] - r.lon * kx, a[-1, 1] - r.lat * ky) < math.hypot(a[0, 0] - r.lon * kx, a[0, 1] - r.lat * ky): a = a[::-1]
        P, W, C = yogun2(a, 0.05); D, BI = G.yakin(P[:, 0], P[:, 1]); m = D <= 0.10; b = np.digitize(C, KEN) - 1
        for j in range(len(AD)):
            mm = m & (b == j); tk = W[b == j].sum()
            if tk > 0: rows.append((r.koy_id, il, r.ilce_key, r.alevi, AD[j], tk, W[mm].sum(), (W[mm] * SP[BI[mm]]).sum()))
R = pd.DataFrame(rows, columns=["koy_id", "il", "ilce_key", "alevi", "dilim", "rota_km", "env_km", "asf_km"])
T = R.groupby(["dilim", "alevi"]).agg(koy=("koy_id", "nunique"), rota_km=("rota_km", "sum"), env_km=("env_km", "sum"), asf_km=("asf_km", "sum")).reset_index(); T["asfalt_pay"] = 100 * T.asf_km / T.env_km; T["env_pay"] = 100 * T.env_km / T.rota_km
T["dilim"] = pd.Categorical(T.dilim, AD, ordered=True); T = T.sort_values(["dilim", "alevi"]); T.to_csv(os.path.join(REPO, "cikti/tam/sekil_asfalt_profil.csv"), index=False, float_format="%.2f")
print("=== 1. köyden uzaklığa göre rotadaki köy yolunun asfalt payı (dört il, A örneklemi; ham, km ağırlıklı) ===")
P = T.pivot(index="dilim", columns="alevi", values=["asfalt_pay", "env_km", "env_pay"]); X = d.merge(R, on=["koy_id", "ilce_key", "alevi"])
print(f"  {'dilim km':8s} {'asfalt % Alevi':>14s} {'diğer':>7s} {'fark':>6s} | {'envanter km Alevi':>17s} {'diğer':>7s} | rotanın envanter payı % Alevi / diğer | köy düzeyi fark, ilçe FE + LL (puan)")
for dl in AD:
    Q = X[(X.dilim == dl) & (X.env_km >= 0.2)].copy(); Q["p"] = 100 * Q.asf_km / Q.env_km; st = "yetersiz"
    if Q.alevi.sum() > 30 and (Q.alevi == 0).sum() > 30: b, V_ = feV(Q, ["alevi"] + LL, "p"); st = f"{b[0]:+.1f} (SE {math.sqrt(V_[0,0]):.1f}), N={len(Q)}"
    print(f"  {dl:8s} {P.loc[dl, ('asfalt_pay', 1)]:14.1f} {P.loc[dl, ('asfalt_pay', 0)]:7.1f} {P.loc[dl, ('asfalt_pay', 1)] - P.loc[dl, ('asfalt_pay', 0)]:+6.1f} | {P.loc[dl, ('env_km', 1)]:17.0f} {P.loc[dl, ('env_km', 0)]:7.0f} | {P.loc[dl, ('env_pay', 1)]:5.0f} / {P.loc[dl, ('env_pay', 0)]:.0f} | {st}")
print("\n=== 2. süre: sınıf bileşimi ve yol kullanıcıları birlikte (log süre x100; LL + ilçe FE) ===")
DIL = [("<=30", 0, 30), ("31-47", 31, 47), ("48-60", 48, 60), ("61-78", 61, 78), (">=79", 79, 999)]; rr = {}
for ln_ in open(os.path.join(REPO, "cikti/ham/osrm_hiz/osrm_hiz.jsonl")):
    try: r = json.loads(ln_)
    except Exception: continue
    if not r.get("km") or not r.get("hiz_km"): continue
    rr[str(r["koy_id"])] = {"pay_" + lb: 100 * sum(v for k, v in r["hiz_km"].items() if lo <= int(k) <= hi) / r["km"] for lb, lo, hi in DIL}
O = pd.DataFrame.from_dict(rr, orient="index"); O.index.name = "koy_id"; Tl = pd.read_csv(os.path.join(REPO, "cikti/tam/koy_yol_talebi.csv"), dtype={"koy_id": str})[["koy_id", "n5", "pop5"]]
Y = d.merge(O.reset_index(), on="koy_id").merge(Tl, on="koy_id"); Y["ln5"] = np.log(Y.n5); Y["lpop5"] = np.log(Y.pop5.clip(lower=1)); PAY = ["pay_" + lb for lb, _, _ in DIL[1:]]; n = lambda D: f"[N={len(D)}, Alevi={int(D.alevi.sum())}]"
def r2w(D, cols, y):
    g = D.groupby("ilce_key"); yy = (D[y] - g[y].transform("mean")).values; Z = np.column_stack([(D[c] - g[c].transform("mean")).values for c in cols]); b = np.linalg.lstsq(Z, yy, rcond=None)[0]; return 1 - ((yy - Z @ b) ** 2).sum() / (yy ** 2).sum()
for lb, ek in [("LL", []), ("+ sınıf bileşimi", PAY), ("+ yol kullanıcıları", ["lpop5", "ln5"]), ("+ sınıf bileşimi + yol kullanıcıları", PAY + ["lpop5", "ln5"])]:
    b, V_ = feV(Y, ["alevi"] + ek + LL, "ly"); print(f"  {lb:38s} {n(Y)}: {yaz(b, V_)} | ilçe içi R² {r2w(Y, ['alevi'] + ek + LL, 'ly'):.3f}")
