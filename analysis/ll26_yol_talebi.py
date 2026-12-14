#!/usr/bin/env python3
"""ll26_yol_talebi.py — yolun kullanım talebi: bir köyün yolunu kaç köy ve kaç kişi kullanıyor (2026-11-19)
Soru (hakem): asfalt ve süre farkı, Alevi köylerine giden yolların daha az köye/nüfusa hizmet etmesinden mi geliyor?
Ölçü (Alevi bilgisi kullanılmaz): ildeki bütün köylerin ilçe merkezine rotaları 50 m aralıkla noktalanır, 100 m'lik hücrelere düşürülür.
  Bir hücrenin kullanıcıları = rotası o hücreden geçen köyler; nokta için 3x3 komşulukta en büyük değer alınır.
  n5, pop5   : köyün rotasının köye en yakın 5 km'sinde ortalama kullanıcı köy sayısı ve kullanıcıların toplam nüfusu (köyün kendisi dahil)
  ozel_km    : köyden çıkıp başka bir köyün de kullandığı yola kavuşana kadarki uzunluk (yalnız bu köyün kullandığı uç)
Dört ilde (envanter): ozel uçta envanterle çakışan km ve asfalt payı; segment x köy çakışma tablosu (her segmenti bir kez sayan analiz için).
Çıktı: cikti/tam/koy_yol_talebi.csv ; cikti/tam/envanter_segment_4il.csv ; cikti/tam/envanter_segment_koy_4il.csv  (Alevi işareti ve koordinat yok)
Kullanım: PYTHONPATH=/tmp/pylib python3 ll26_yol_talebi.py <repo kökü> > A/ll26_yol_talebi.txt
"""
import sys, os, math, runpy, io, contextlib, time
import numpy as np, pandas as pd
t0 = time.time(); REPO = os.path.abspath(sys.argv[1]); HK = os.path.join(REPO, "analysis"); AT = os.path.join(REPO, "scripts/outcome/access_time")
g21 = runpy.run_path(os.path.join(HK, "ll21_envanter_esleme.py"), run_name="ll21"); g22 = runpy.run_path(os.path.join(HK, "ll22_rota_envanter.py"), run_name="ll22")
evren, noktala, coz, Izgara = g21["evren"], g21["noktala"], g22["coz"], g22["Izgara"]; OKU = {"TOKAT": g21["tokat"], "SIVAS": g21["sivas"], "ERZINCAN": g21["erzincan"], "AMASYA": g21["amasya"]}
HUC, ADIM, K = 0.1, 0.05, 1000003
def yogun2(a, adim):
    if len(a) < 2: return np.zeros((0, 2)), np.zeros(0), np.zeros(0)
    s = np.hypot(*(a[1:] - a[:-1]).T); n = np.maximum(1, np.ceil(s / adim).astype(int)); i = np.repeat(np.arange(len(s)), n); st = np.repeat(np.cumsum(n) - n, n); t = (np.arange(n.sum()) - st + 0.5) / n[i]
    return a[i] + t[:, None] * (a[i + 1] - a[i]), (s / n)[i], (np.cumsum(s) - s)[i] + t * s[i]
pol = pd.concat([pd.read_parquet(os.path.join(AT, f), columns=["koy_id", "polyline"]) for f in ["access_control_stratumA.parquet", "access_treatment_relaxed.parquet"]]); pol["koy_id"] = pol.koy_id.astype(str); pol = pol.dropna().drop_duplicates("koy_id").set_index("koy_id").polyline
lp = pd.read_parquet(os.path.join(AT, "allvillage_stratumA_logpop_panel.parquet"))[["koy_id", "pop"]]; lp["koy_id"] = lp.koy_id.astype(str); POP = lp.drop_duplicates("koy_id").set_index("koy_id")["pop"]
U = evren(); U = U[~U.koy_id.str.startswith("EK_") & U.koy_id.isin(pol.index)].reset_index(drop=True); U["pop"] = U.koy_id.map(POP); print(f"rotası olan köy {len(U)}; nüfusu bilinen {int(U['pop'].notna().sum())} (bilinmeyene il medyanı yazılır)")
KOY, SEG, PAIR = [], [], []
for il in list(OKU) + [x for x in sorted(U.il.unique()) if x not in OKU]:
    V = U[U.il == il].reset_index(drop=True)
    if len(V) == 0: continue
    popv = V["pop"].fillna(V["pop"].median() if V["pop"].notna().any() else 100).values.astype(float); kx = math.cos(math.radians(V.lat.mean())) * 111.32; ky = 110.574; PX, PY, PW, PC, PV, RK = [], [], [], [], [], np.zeros(len(V))
    for vi, r in enumerate(V.itertuples()):
        ll = np.array(coz(pol[r.koy_id]), float); a = np.column_stack([ll[:, 1] * kx, ll[:, 0] * ky])
        if math.hypot(a[-1, 0] - r.lon * kx, a[-1, 1] - r.lat * ky) < math.hypot(a[0, 0] - r.lon * kx, a[0, 1] - r.lat * ky): a = a[::-1]
        P, W, C = yogun2(a, ADIM); PX.append(P[:, 0]); PY.append(P[:, 1]); PW.append(W); PC.append(C); PV.append(np.full(len(P), vi)); RK[vi] = W.sum()
    PX, PY, PW, PC, PV = map(np.concatenate, (PX, PY, PW, PC, PV)); PV = PV.astype(np.int64); cx = np.floor(PX / HUC).astype(np.int64); cy = np.floor(PY / HUC).astype(np.int64); key = cx * K + cy
    vk = np.unique(PV * (1 << 42) + key); vu = vk >> 42; ku = vk & ((1 << 42) - 1); cells, inv = np.unique(ku, return_inverse=True); cn = np.bincount(inv).astype(float); cp = np.bincount(inv, weights=popv[vu])
    bn = np.zeros(len(PX)); bp = np.zeros(len(PX))
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            q = (cx + dx) * K + (cy + dy); i = np.clip(np.searchsorted(cells, q), 0, len(cells) - 1); h = cells[i] == q; bn = np.maximum(bn, np.where(h, cn[i], 0)); bp = np.maximum(bp, np.where(h, cp[i], 0))
    m5 = PC <= 5; w5 = np.bincount(PV[m5], PW[m5], len(V)); R = pd.DataFrame({"koy_id": V.koy_id, "il": il, "rota_km": RK, "n5": np.bincount(PV[m5], PW[m5] * bn[m5], len(V)) / w5, "pop5": np.bincount(PV[m5], PW[m5] * bp[m5], len(V)) / w5})
    ort = bn >= 2; oz = np.full(len(V), np.inf); np.minimum.at(oz, PV[ort], PC[ort]); oz = np.where(np.isfinite(oz), oz, RK); R["ozel_km"] = oz
    if il in OKU:
        SX, SY, SP, SS, meta = [], [], [], [], []
        for sg in OKU[il]():
            if sg["paved"] is None or sg["ici"]: continue
            P0, L = noktala(sg["paths"])
            if not len(P0) or not (0 < L <= 50): continue
            sid = len(meta); meta.append(dict(il=il, sid=sid, oid=sg["oid"], km=L, paved=float(sg["paved"])))
            for pa in sg["paths"]:
                a = np.asarray(pa, float)[:, :2]; Q, _, _ = yogun2(np.column_stack([a[:, 0] * kx, a[:, 1] * ky]), 0.025)
                if len(Q): SX.append(Q[:, 0]); SY.append(Q[:, 1]); SP.append(np.full(len(Q), float(sg["paved"]))); SS.append(np.full(len(Q), sid))
        SX, SY, SP, SS = map(np.concatenate, (SX, SY, SP, SS)); D, BI = Izgara(SX, SY).yakin(PX, PY); m = D <= 0.10; pav = np.where(m, SP[BI.clip(min=0)], np.nan); sid = np.where(m, SS[BI.clip(min=0)], -1).astype(np.int64)
        e = m & (PC < oz[PV]); ek = np.bincount(PV[e], PW[e], len(V)); R["ozel_env_km"] = ek; R["ozel_pct"] = np.where(ek >= 0.3, 100 * np.bincount(PV[e], PW[e] * pav[e], len(V)) / np.where(ek > 0, ek, 1), np.nan)
        e5 = m & m5; k5 = np.bincount(PV[e5], PW[e5], len(V)); R["n5e"] = np.where(k5 > 0, np.bincount(PV[e5], PW[e5] * bn[e5], len(V)) / np.where(k5 > 0, k5, 1), np.nan); R["pop5e"] = np.where(k5 > 0, np.bincount(PV[e5], PW[e5] * bp[e5], len(V)) / np.where(k5 > 0, k5, 1), np.nan)
        pr = pd.DataFrame({"sid": sid[m], "v": PV[m], "w": PW[m], "c": PW[m] * PC[m]}).groupby(["sid", "v"], as_index=False).sum(); pr = pr[pr.w >= 0.1]; pr["koy_id"] = V.koy_id.values[pr.v]; pr["pos_km"] = pr.c / pr.w; pr["il"] = il
        PAIR.append(pr[["il", "sid", "koy_id", "w", "pos_km"]].rename(columns={"w": "ortak_km"})); SEG.append(pd.DataFrame(meta))
        print(f"{il}: köy {len(V)} | n5 medyan {R.n5.median():.1f}, pop5 medyan {R.pop5.median():.0f}, özel uç medyan {R.ozel_km.median():.2f} km (hiç yok: %{100*(R.ozel_km<0.1).mean():.0f}) | segment {len(meta)}, rotalarca kullanılan {pr.sid.nunique()} | {time.time()-t0:.0f} sn")
    else: print(f"{il}: köy {len(V)} | n5 medyan {R.n5.median():.1f} | {time.time()-t0:.0f} sn")
    KOY.append(R)
pd.concat(KOY).to_csv(os.path.join(REPO, "cikti/tam/koy_yol_talebi.csv"), index=False, float_format="%.3f"); pd.concat(SEG).to_csv(os.path.join(REPO, "cikti/tam/envanter_segment_4il.csv"), index=False, float_format="%.3f"); pd.concat(PAIR).to_csv(os.path.join(REPO, "cikti/tam/envanter_segment_koy_4il.csv"), index=False, float_format="%.3f")
print(f"yazıldı: koy_yol_talebi.csv ({sum(len(x) for x in KOY)} köy), envanter_segment_4il.csv ({sum(len(x) for x in SEG)}), envanter_segment_koy_4il.csv ({sum(len(x) for x in PAIR)}) | toplam {time.time()-t0:.0f} sn")
