"""20 — Amasya İÖİ CBS köy yolu yüzeyi (YOLBILGI L6 YSY_YLKPLM, 4.579 segment, 2026-11-16 çekim) → köy %asfalt, ilçe içi Alevi farkı.
Mekânsal eşleme (Sivas reçetesi): segmentin uzunluk-orta noktası → en yakın panel köyü (≤2.5 km). Köy içi yollar ayrı.
argv: 1=raw json 2=16b script 3..=16b argümanları"""
import runpy, sys, math, io, contextlib, json
import numpy as np, pandas as pd
RAW, S16 = sys.argv[1], sys.argv[2]; sys.argv = ["x"] + sys.argv[3:]
with contextlib.redirect_stdout(io.StringIO()):
    g = runpy.run_path(S16)
M, Dall, fe, ln, CTRL, wild = g["M"], g["d"], g["fe"], g["ln"], g["CTRL"], g["wild"]
raw = json.load(open(RAW))
LAB = {1: "bitumlu", 7: "bitumlu", 8: "bitumlu", 9: "bitumlu", 10: "bitumlu", 2: "parke", 5: "beton", 3: "stabilize", 4: "tesviye", 6: "ham"}
R = 6371.0
def hav(a, b):
    la1, lo1, la2, lo2 = map(np.radians, (a[:, 1], a[:, 0], b[:, 1], b[:, 0]))
    return 2 * R * np.arcsin(np.sqrt(np.sin((la2 - la1) / 2) ** 2 + np.cos(la1) * np.cos(la2) * np.sin((lo2 - lo1) / 2) ** 2))
segs = []
for f in raw["features"]:
    a = f["attributes"]; paths = (f.get("geometry") or {}).get("paths") or []
    if not paths or a.get("kplmtp") not in LAB: continue
    pts = np.array([p for path in paths for p in path], float)
    if len(pts) < 2: continue
    d = hav(pts[:-1], pts[1:]); L = d.sum()
    if L <= 0: continue
    c = np.cumsum(d); k = int(np.searchsorted(c, L / 2)); mid = pts[min(k + 1, len(pts) - 1)]
    segs.append(dict(oid=a["objectid"], lab=LAB[a["kplmtp"]], km=L, lon=mid[0], lat=mid[1], ici=a.get("yoltip") == "Köy içi yol", koyadi=a.get("koyadi")))
S = pd.DataFrame(segs)
V = Dall[(Dall.k_il == "AMASYA")].dropna(subset=["lat", "lon"]).reset_index(drop=True)
vv = np.radians(V[["lat", "lon"]].values)
def nearest(lat, lon):
    a, b = math.radians(lat), math.radians(lon)
    h = np.sin((vv[:, 0] - a) / 2) ** 2 + np.cos(a) * np.cos(vv[:, 0]) * np.sin((vv[:, 1] - b) / 2) ** 2
    d = 2 * R * np.arcsin(np.sqrt(h)); i = int(d.argmin()); return i, d[i]
nn = [nearest(r.lat, r.lon) for r in S.itertuples()]
S["vi"] = [i for i, _ in nn]; S["dkm"] = [d for _, d in nn]
S["koy_id"] = np.where(S.dkm <= 2.5, V.koy_id.values[S.vi], None)
print(f"segments {len(S)} ({S.km.sum():.0f} km); köy içi {int(S.ici.sum())}; assigned ≤2.5 km {S.koy_id.notna().mean():.1%}; median dist {S.dkm.median():.2f} km")
print("surface km share (connection roads):", (S[~S.ici].groupby("lab").km.sum() / S[~S.ici].km.sum()).round(3).to_dict())
def village(s):
    t = s.groupby(["koy_id", "lab"]).km.sum().unstack(fill_value=0)
    for c in ["bitumlu", "parke", "beton", "stabilize", "tesviye", "ham"]:
        if c not in t: t[c] = 0.0
    tot = t.sum(1); out = pd.DataFrame({"km": tot, "pct_paved": 100 * (t.bitumlu + t.parke + t.beton) / tot, "pct_bitumlu": 100 * t.bitumlu / tot, "km_unpaved": t.stabilize + t.tesviye + t.ham})
    return out
C = village(S[~S.ici & S.koy_id.notna()]); C.columns = [c + "_c" for c in C.columns]
A = village(S[S.koy_id.notna()]); A.columns = [c + "_a" for c in A.columns]
D = M[(M.k_il == "AMASYA") & (M.ks == 0)].merge(C, left_on="koy_id", right_index=True, how="left").merge(A, left_on="koy_id", right_index=True, how="left")
D["lvot"] = np.log(D.gec11.clip(lower=5))
print(f"Amasya sample {len(D)} ({int(D.alevi.sum())} A), {D.ilce_key.nunique()} districts; with connection-road segments: Alevi {D[D.alevi==1].km_c.notna().mean():.0%}, control {D[D.alevi==0].km_c.notna().mean():.0%}")
for grp, nm in [(1, "Alevi"), (0, "control")]:
    x = D[D.alevi == grp]; print(f"  raw {nm}: %paved conn {x.pct_paved_c.mean():.1f}, %bitümlü conn {x.pct_bitumlu_c.mean():.1f}, unpaved km {x.km_unpaved_c.mean():.2f}, %paved all {x.pct_paved_a.mean():.1f}")
C2 = CTRL + ["lvot"]
for y, nm in [("pct_paved_c", "% paved, connection roads"), ("pct_bitumlu_c", "% bitümlü, connection roads"), ("km_unpaved_c", "unpaved km, connection roads"), ("pct_paved_a", "% paved, all roads incl. köy içi")]:
    for spec, ctrl in [("FE", []), ("FE+geom+size", C2)]:
        ss = D.dropna(subset=[y] + ctrl); b, Vv, *_ = fe(ss, ["alevi"] + ctrl, y)
        extra = f" | wild p={wild(ss, ['alevi'] + ctrl, y):.3f}" if ctrl else ""
        ln(f"{nm}: {spec} [N={len(ss)}, A={int(ss.alevi.sum())}, G={ss.ilce_key.nunique()}]", b[0], math.sqrt(Vv[0, 0]), extra)
ss = D.dropna(subset=["pct_paved_c"]); b, Vv, *_ = fe(ss, ["pct_paved_c", "alevi"] + CTRL, "duration_s")
ln("duration_s ~ %paved conn (per pp) | geom", b[0], math.sqrt(Vv[0, 0])); ln("   Alevi same model", b[1], math.sqrt(Vv[1, 1]))
b, Vv, *_ = fe(ss, ["alevi"] + CTRL, "duration_s"); ln("   Alevi without %paved (same sample)", b[0], math.sqrt(Vv[0, 0]))
nm = S[S.koyadi.notna() & S.koy_id.notna()].copy()
nm["pname"] = nm.koy_id.map(V.set_index("koy_id").name if "name" in V else pd.Series(dtype=str))
D[["koy_id", "alevi", "ilce_key", "km_c", "pct_paved_c", "pct_bitumlu_c", "km_unpaved_c", "km_a", "pct_paved_a"]].to_csv("amasya_village_surface.csv", index=False)
