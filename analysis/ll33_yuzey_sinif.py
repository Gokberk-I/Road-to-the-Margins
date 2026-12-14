#!/usr/bin/env python3
"""ll33_yuzey_sinif.py — rota üzerindeki köy yolunun yüzey SINIFI: BSK/beton (2018 sonrası KÖYDES standardı) / sathi kaplama / parke / kaplamasız.
Hakem: "bugünkü idare" iddiası stok verisiyle sınanamaz; BSK/beton payı en ucuz akım ölçüsü (2018/6 YPK: BSK veya beton esastır).
Kural ll22 ile aynı (100 m tolerans, köy içi yollar hariç, >=0.3 km çakışma); yalnız segment yüzeyi dört sınıfa ayrılır.
Kodlar (provinces.yaml): Tokat KPLMTP 1 Asfalt 2 Stabilize 3 Parke 4 Beton 5 Ham 6 Tesviye 7/8 1./2.kat 9 BSK 10 SSB;
  Sivas KAPLAMA aynı standart (10 yok); Erzincan NITELIK ve Amasya kplmtp: 1 Asfalt 2 Parke 3 Stabilize 4 Tesviye 5 Beton 6 Ham 7/8 kat 9 BSK 10 Roadmix.
Sınıf: 0 kaplamasız, 1 sathi (asfalt, 1./2. kat), 2 BSK/beton, 3 diğer kaplamalı (parke, SSB, roadmix).
Çıktı: cikti/tam/koy_yuzey_sinif_rota_4il.csv. Kullanım: PYTHONPATH=/tmp/pylib python3 ll33_yuzey_sinif.py <repo>
"""
import sys, os, math, json, runpy
import numpy as np, pandas as pd
REPO = os.path.abspath(sys.argv[1]); HK = os.path.join(REPO, "analysis"); AT = os.path.join(REPO, "scripts/outcome/access_time"); J = lambda *a: os.path.join(REPO, *a)
g21 = runpy.run_path(os.path.join(HK, "ll21_envanter_esleme.py"), run_name="ll21"); g22 = runpy.run_path(os.path.join(HK, "ll22_rota_envanter.py"), run_name="ll22")
evren, noktala, coz, yog, Izgara = g21["evren"], g21["noktala"], g22["coz"], g22["yogunlastir"], g22["Izgara"]
_segs = g21["_segs"]
T_S = {1: 1, 7: 1, 8: 1, 9: 2, 4: 2, 3: 3, 10: 3, 2: 0, 5: 0, 6: 0}          # Tokat/Sivas
E_A = {1: 1, 7: 1, 8: 1, 9: 2, 5: 2, 2: 3, 10: 3, 3: 0, 4: 0, 6: 0}          # Erzincan/Amasya
def tokat():
    tip = {f["attributes"]["OBJECTID"]: f["attributes"].get("KOYDESYOLTIP") for f in json.load(open(J("cikti/ham/tokat_yol_cbs/tokat_yolkaplama_raw.json")))["features"]}
    return [dict(k=T_S.get(s["code"]), ici=tip.get(s["objectid"]) == 6, paths=s["paths"] or []) for s in _segs("tokat")]
def sivas(): return [dict(k=T_S.get(s["code"]), ici=False, paths=s["paths"] or []) for s in _segs("sivas")]
def erzincan(): return [dict(k=E_A.get(s["code"]), ici=False, paths=s["paths"] or []) for s in _segs("erzincan")]
def amasya():
    out = []
    for f in json.load(open(J("cikti/ham/amasya_yol_cbs/amasya_yolkaplama_raw.json")))["features"]:
        a = f["attributes"]; out.append(dict(k=E_A.get(a.get("kplmtp")), ici=a.get("yoltip") == "Köy içi yol", paths=(f.get("geometry") or {}).get("paths") or []))
    return out
OKU = {"TOKAT": tokat, "SIVAS": sivas, "ERZINCAN": erzincan, "AMASYA": amasya}; TOL = 0.10; EN_AZ = 0.3
U = evren(); pol = pd.concat([pd.read_parquet(os.path.join(AT, f), columns=["koy_id", "polyline"]) for f in ["access_control_stratumA.parquet", "access_treatment_relaxed.parquet"]]); pol["koy_id"] = pol.koy_id.astype(str); pol = pol.dropna(subset=["polyline"]).drop_duplicates("koy_id").set_index("koy_id")
rows = []
for il, oku in OKU.items():
    V = U[(U.il == il) & ~U.koy_id.str.startswith("EK_") & U.koy_id.isin(pol.index)].reset_index(drop=True); kx = math.cos(math.radians(V.lat.mean())) * 111.32; ky = 110.574
    SX, SY, SK = [], [], []; km = np.zeros(4)
    for sg in oku():
        if sg["k"] is None or sg["ici"]: continue
        P, L = noktala(sg["paths"])
        if not len(P) or not (0 < L <= 50): continue
        km[sg["k"]] += L
        for pa in sg["paths"]:
            a = np.asarray(pa, float)[:, :2]; a = np.column_stack([a[:, 0] * kx, a[:, 1] * ky]); Q, _, _ = yog(a, 0.025)
            if len(Q): SX.append(Q[:, 0]); SY.append(Q[:, 1]); SK.append(np.full(len(Q), sg["k"]))
    SX, SY, SK = map(np.concatenate, (SX, SY, SK)); G = Izgara(SX, SY)
    QX, QY, QW, QC, QV = [], [], [], [], []
    for vi, r in enumerate(V.itertuples()):
        ll = np.array(coz(pol.polyline[r.koy_id]), float); a = np.column_stack([ll[:, 1] * kx, ll[:, 0] * ky])
        if math.hypot(a[-1, 0] - r.lon * kx, a[-1, 1] - r.lat * ky) < math.hypot(a[0, 0] - r.lon * kx, a[0, 1] - r.lat * ky): a = a[::-1]
        Q, W, C = yog(a, 0.05); QX.append(Q[:, 0]); QY.append(Q[:, 1]); QW.append(W); QC.append(C); QV.append(np.full(len(Q), vi))
    QX, QY, QW, QC, QV = map(np.concatenate, (QX, QY, QW, QC, QV)); D, BI = G.yakin(QX, QY); K = np.where(BI >= 0, SK[BI.clip(min=0)], -1)
    R = pd.DataFrame({"koy_id": V.koy_id, "il": il})
    for suf, mm in [("", D <= TOL), ("5", (D <= TOL) & (QC <= 5.0))]:
        ek = np.bincount(QV[mm], QW[mm], len(V)); R["env" + suf] = ek; ok = ek >= EN_AZ
        for k, nm in [(0, "unp"), (1, "sathi"), (2, "mod"), (3, "oth")]:
            m2 = mm & (K == k); R[nm + suf] = np.where(ok, 100 * np.bincount(QV[m2], QW[m2], len(V)) / np.where(ek > 0, ek, 1), np.nan)
        pv = R["sathi" + suf] + R["mod" + suf] + R["oth" + suf]; R["modpav" + suf] = np.where(pv > 0, 100 * R["mod" + suf] / pv.where(pv > 0, 1), np.nan)
    print(f"{il}: köy {len(V)} | envanter km (bağlantı) kaplamasız {km[0]:.0f}, sathi {km[1]:.0f}, BSK/beton {km[2]:.0f}, diğer kaplamalı {km[3]:.0f} | ölçülü köy {int(R.unp.notna().sum())}, 5 km {int(R.unp5.notna().sum())}")
    rows.append(R)
O = pd.concat(rows); O.to_csv(J("cikti/tam/koy_yuzey_sinif_rota_4il.csv"), index=False, float_format="%.3f"); print("yazıldı:", len(O))
