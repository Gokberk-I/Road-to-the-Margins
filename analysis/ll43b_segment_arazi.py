#!/usr/bin/env python3
"""ll43b — envanter segmentlerinin arazisi (SRTM 1"): ortalama yükseklik, km başına toplam yükselti değişimi (çıkış+iniş), 90 m pencerede en dik eğim."""
import sys, os, math, json, gzip
import numpy as np, pandas as pd
G = pd.read_csv(sys.argv[1]); TD = sys.argv[2]; OUT = sys.argv[3]; STEP = 0.03  # km
lat0 = 39.5; kx = math.cos(math.radians(lat0)) * 111.32; ky = 110.574
PX, PY, PS, PP = [], [], [], []; pid = 0
for i, r in enumerate(G.itertuples()):
    for pa in json.loads(r.paths):
        a = np.asarray(pa, float); q = np.column_stack([a[:, 0] * kx, a[:, 1] * ky]); s = np.hypot(*(q[1:] - q[:-1]).T)
        if s.sum() <= 0: continue
        n = np.maximum(1, np.ceil(s / STEP).astype(int)); j = np.repeat(np.arange(len(s)), n); st = np.repeat(np.cumsum(n) - n, n); t = (np.arange(n.sum()) - st) / n[j]
        P = q[j] + t[:, None] * (q[j + 1] - q[j]); P = np.vstack([P, q[-1:]])
        PX.append(P[:, 0] / kx); PY.append(P[:, 1] / ky); PS.append(np.full(len(P), i)); PP.append(np.full(len(P), pid)); pid += 1
LON, LAT, SEG, PTH = map(np.concatenate, (PX, PY, PS, PP)); H = np.full(len(LON), np.nan)
tl = np.floor(LAT).astype(int) * 1000 + np.floor(LON).astype(int)
for key in np.unique(tl):
    la, lo = divmod(key, 1000); f = os.path.join(TD, f"N{la:02d}E{lo:03d}.hgt.gz")
    if not os.path.exists(f): continue
    Z = np.frombuffer(gzip.open(f).read(), ">i2").reshape(3601, 3601).astype(float); Z[Z < -1000] = np.nan
    m = tl == key; r = np.clip(np.round((la + 1 - LAT[m]) * 3600).astype(int), 0, 3600); c = np.clip(np.round((LON[m] - lo) * 3600).astype(int), 0, 3600); H[m] = Z[r, c]
D = pd.DataFrame({"seg": SEG, "pth": PTH, "h": H}); D["k"] = D.groupby("pth").cumcount(); D5 = D[D.k % 5 == 0].copy(); D5["dh"] = D5.groupby("pth").h.diff().abs(); D = D.join(D5["dh"]); D["h3"] = D.groupby("pth").h.shift(-3); D["g3"] = (D.h3 - D.h).abs() / (3 * STEP * 1000) * 100
g = D.groupby("seg"); R = pd.DataFrame({"elev_m": g.h.mean(), "relief_m": g.h.max() - g.h.min(), "dh_sum": g.dh.sum(), "maxgrade_pct": g.g3.max(), "nan_pay": g.h.apply(lambda x: x.isna().mean())})
G = G.drop(columns=["paths"]).join(R, how="left"); G["climb_pk"] = G.dh_sum / G.km
G.to_csv(OUT, index=False, float_format="%.3f")
print(f"nokta {len(D)} | yükseklik eksik %{100*np.isnan(H).mean():.2f} | segment {len(G)} | ort. yükseklik {G.elev_m.mean():.0f} m, km başına yükselti değişimi medyan {G.climb_pk.median():.1f} m, en dik eğim medyan %{G.maxgrade_pct.median():.1f}")
