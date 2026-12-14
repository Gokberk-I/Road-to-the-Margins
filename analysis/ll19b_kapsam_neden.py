#!/usr/bin/env python3
"""ll19b_kapsam_neden.py — dört ilde asfalt payı ölçülemeyen 498 köy neden ölçülemedi (2026-11-19)
Her panel köyü için envanter segmentlerine en yakın köşe mesafesi (Sivas, Erzincan, Tokat geometri varsa; Amasya ham dosyadan),
köy adının il envanter tablosunda bulunup bulunmadığı, ve köyün rotasındaki bağlantı yolu (spur) payı.
Kullanım: LL_ORNEKLEM=A PYTHONPATH=/tmp/pylib python3 ll19b_kapsam_neden.py <repo kökü> > A/ll19b_kapsam_neden_A.txt
"""
import sys, os, json, math
import numpy as np, pandas as pd
REPO = os.path.abspath(sys.argv[1]); HK = os.path.join(REPO, "analysis"); sys.path.insert(0, HK); sys.path.insert(0, os.path.join(REPO, "scripts/scope/tokat_surface"))
from ll_ortak import *
d = yukle(REPO); d["il"] = d.ilce_key.str.split("|").str[0]
S = pd.read_csv(os.path.join(REPO, "scripts/scope/tokat_surface/surface_panel_multi.csv")); S["koy_id"] = S.koy_id.astype(str)
A = pd.read_csv(os.path.join(REPO, "cikti/ham/amasya_yol_cbs/amasya_village_surface.csv"), dtype={"koy_id": str})[["koy_id", "pct_paved_c"]].rename(columns={"pct_paved_c": "pct_paved"})
PA = pd.concat([S[S.prov.isin(["Tokat", "Sivas", "Erzincan"])][["koy_id", "pct_paved"]], A]).dropna().drop_duplicates("koy_id")
X = d[d.il.isin(["TOKAT", "SIVAS", "ERZINCAN", "AMASYA"])].merge(PA, on="koy_id", how="left").reset_index(drop=True); X["m"] = X.pct_paved.notna().astype(int)
def hav(lat, lon, la, lo):
    p = math.pi / 180; a = np.sin((la - lat) * p / 2) ** 2 + math.cos(lat * p) * np.cos(la * p) * np.sin((lo - lon) * p / 2) ** 2; return 12742 * np.arcsin(np.sqrt(a))
X["seg_km"] = np.nan
for il, f in [("SIVAS", "sivas"), ("ERZINCAN", "erzincan"), ("TOKAT", "tokat")]:
    segs = json.load(open(os.path.join(REPO, f"scripts/scope/cbs_surface/data/{f}/segments.json"))); segs = segs["segments"] if isinstance(segs, dict) else segs
    pts = np.array([[lat, lon] for s in segs for pa in (s.get("paths") or []) for lon, lat in pa]); print(il, "segment", len(segs), "köşe", len(pts), "| alanlar", list(segs[0].keys()))
    if len(pts) == 0: continue
    ix = X.index[X.il == il]
    for i in ix: X.loc[i, "seg_km"] = hav(X.lat[i], X.lon[i], pts[:, 0], pts[:, 1]).min()
print("\n=== en yakın envanter segmentine mesafe (km) ===")
for (il, m), g in X[X.seg_km.notna()].groupby(["il", "m"]):
    print(f"  {il:9s} kapsanan={m} N={len(g):4d} | medyan {g.seg_km.median():.2f} | <0.5 km %{100*(g.seg_km<.5).mean():.0f} | 0.5-2.5 %{100*((g.seg_km>=.5)&(g.seg_km<2.5)).mean():.0f} | >2.5 %{100*(g.seg_km>=2.5).mean():.0f}")
U = X[(X.m == 0) & X.seg_km.notna()]; print("  kapsanmayan, grup bazında:"); print(U.assign(b=pd.cut(U.seg_km, [-1, .5, 2.5, 1e9], labels=["<0.5", "0.5-2.5", ">2.5"])).groupby(["il", "alevi", "b"], observed=True).size().unstack(fill_value=0).to_string())
print("\n=== ad eşleşmesi: kapsanmayan köyün adı il envanter tablosunda var mı ===")
from tokat_surface_model import norm
for il, f, ci, ck in [("SIVAS", "cikti/ham/sivas_yol_cbs/sivas_village_surface.csv", "ilce", "koy"), ("ERZINCAN", "cikti/ham/nevsehir_erzincan_cbs/erzincan_village_surface.csv", "ilce", "koy"), ("TOKAT", "cikti/ham/tokat_yol_cbs/tokat_village_surface.csv", None, None)]:
    T = pd.read_csv(os.path.join(REPO, f)); 
    if ci is None: print("  TOKAT sütunlar", list(T.columns)[:10]); ci = [c for c in T.columns if "ilce" in c.lower()][0]; ck = [c for c in T.columns if "koy" in c.lower()][0]
    kk = set(T[ci].map(norm) + "|" + T[ck].map(norm)); kn = set(T[ck].map(norm)); g = X[X.il == il].copy(); g["k"] = g.ilce_key.str.split("|").str[1].map(norm) + "|" + g["name"].map(norm); g["tam"] = g.k.isin(kk); g["ad"] = g["name"].map(norm).isin(kn)
    print(f"  {il}: envanter tablosu {len(T)} köy | panel {len(g)} | kapsanmayan {int((g.m==0).sum())}: (ilçe,ad) tabloda var {int(((g.m==0)&g.tam).sum())}, yalnız ad başka ilçede var {int(((g.m==0)&~g.tam&g.ad).sum())}, hiç yok {int(((g.m==0)&~g.ad).sum())}")
print("\n=== kapsanan / kapsanmayan: rota bileşimi (ilçe içi fark, kapsanan eksi kapsanmayan) ===")
def fe1(D, x, y):
    a = D[x] - D.groupby("ilce_key")[x].transform("mean"); b = D[y] - D.groupby("ilce_key")[y].transform("mean"); return (a * b).sum() / (a * a).sum()
for c in ["share", "spur_km", "trunk_km", "km"]:
    Q = X.dropna(subset=[c]); print(f"  {c:9s} kapsanan ort {Q[Q.m==1][c].mean():.2f} | kapsanmayan {Q[Q.m==0][c].mean():.2f} | ilçe içi fark {fe1(Q, 'm', c):+.2f}")
print("  Alevi x kapsam hücrelerinde bağlantı yolu payı (share):"); print(X.groupby(["alevi", "m"]).share.agg(["size", "mean", "median"]).round(2).to_string())
