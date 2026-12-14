#!/usr/bin/env python3
"""ll43c_hakem_ek.py — 23 Kasım hakem notu için ek tahminler (2026-11-23).
A. 10 km ızgara hücresi: hücre FE tahmini ile AYNI alt örneklemde ilçe FE tahmini (örneklem değişimi mi, konum mu)
B. Segment düzeyi asfalt: ll27 §4 modeli + segmentin SRTM arazisi (ort. yükseklik, km başına yükselti değişimi, en dik eğim) [ll43b çıktısı]
C. Dört il süre ayrıştırması: kaplamasız + sathi + BSK/beton + diğer kaplamalı payları
D. Oy testi: yalnız hem Alevi hem CHP>=%30 non-Alevi köy bulunan ilçeler (log-log)
E. 255 olası Alevi (yalnız Nişanyan) köyü: ayrı grup katsayısı + 2011 oy payları
F. Mezra (NVI bağlı birim) kontrolü
G. Figür 3 üçte birlikleri, yalnız ana arter tanımıyla (secondary bağlantı yolu sayılır)
H. 2008 nüfusuyla (en erken ADNKS) kontrol
Model: ilçe FE + LL, ilçe kümeli SE (ll_ortak.feV). Örneklem: LL_ORNEKLEM=A (E hariç: tam panel).
Kullanım: LL_ORNEKLEM=A PYTHONPATH=/tmp/pylib python3 ll43c_hakem_ek.py <repo> <seg_arazi.csv>
"""
import sys, os, math, re, unicodedata
import numpy as np, pandas as pd
REPO = os.path.abspath(sys.argv[1]); SEGAR = sys.argv[2]; HK = os.path.join(REPO, "analysis"); sys.path.insert(0, HK); J = lambda *a: os.path.join(REPO, *a)
from ll_ortak import *
import ll_ortak
d = yukle(REPO).reset_index(drop=True); d["il"] = d.ilce_key.str.split("|").str[0]; IL4 = ["TOKAT", "SIVAS", "ERZINCAN", "AMASYA"]
n = lambda D: f"[N={len(D)}, Alevi={int(D.alevi.sum())}, ilçe={D.ilce_key.nunique()}]"
def st(b, V, i=0, k=1): se = math.sqrt(V[i, i]); return f"{k*b[i]:+.2f} (SE {k*se:.2f}, p={pz(b[i], se):.3f})"
R = pd.read_csv(J("cikti/tam/koy_asfalt_rota_4il.csv"), dtype={"koy_id": str})[["koy_id", "pct5_100", "pct_100", "env_km_100"]]; d = d.merge(R, on="koy_id", how="left")
print(f"örneklem {n(d)} | TEYİT ly {st(*feV(d, ['alevi'] + LL, 'ly'), 0, 100)} [ref +2.04 (0.49)]")

print("\n=== A. 10 km hücre: aynı alt örneklemde ilçe FE ve hücre FE ===")
kx = 111.32 * np.cos(np.radians(39.5))
for lab, y, k, D0 in [("ROTA5 puan, 4 il", "pct5_100", 1, d.dropna(subset=["pct5_100"])), ("log süre x100, 34 il", "ly", 100, d)]:
    D0 = D0.reset_index(drop=True); b, V = feV(D0, ["alevi"] + LL, y); print(f"  {lab}: ilçe FE, tüm {n(D0)}: {st(b, V, 0, k)}")
    for c in (20, 10):
        D = D0.copy(); D["cell"] = D.ilce_key + "#" + (np.floor(D.lon * kx / c)).astype(int).astype(str) + "_" + (np.floor(D.lat * 110.574 / c)).astype(int).astype(str)
        mix = D.groupby("cell").alevi.agg(["min", "max"]); keep = mix[(mix["min"] == 0) & (mix["max"] == 1)].index; DD = D[D.cell.isin(keep)].reset_index(drop=True)
        b1, V1 = feV(DD, ["alevi"] + LL, y); b2, V2 = feV(DD, ["alevi"] + LL, y, fe="cell")
        print(f"    {c} km iki gruplu hücreler {n(DD)}: ilçe FE {st(b1, V1, 0, k)} | hücre FE {st(b2, V2, 0, k)}")

print("\n=== B. segment düzeyi, segment arazisiyle (km ağırlıklı; referans: yalnız diğer) ===")
def wfe(D, cols, y, w=None, fe="ilce_key", cl="ilce_key"):
    w = np.ones(len(D)) if w is None else np.asarray(w, float); g = D[fe].values
    def dmw(v): return v - pd.Series(v * w).groupby(g).transform("sum").values / pd.Series(w).groupby(g).transform("sum").values
    yy = dmw(D[y].values.astype(float)); Z = np.column_stack([dmw(D[c].values.astype(float)) for c in cols]); A = np.linalg.pinv((Z * w[:, None]).T @ Z); b = A @ (Z * w[:, None]).T @ yy; e = yy - Z @ b
    sc = pd.DataFrame(Z * (w * e)[:, None]).groupby(D[cl].values).sum().values; G = len(sc); return b, A @ (sc.T @ sc) @ A * G / (G - 1)
SG = pd.read_csv(J("cikti/tam/envanter_segment_4il.csv")); PR = pd.read_csv(J("cikti/tam/envanter_segment_koy_4il.csv"), dtype={"koy_id": str}); pp = pd.read_parquet(J("scripts/outcome/access_time/allvillage_stratumA_logpop_panel.parquet"))[["koy_id", "pop"]]; pp["koy_id"] = pp.koy_id.astype(str)
PR = PR.merge(pp.drop_duplicates("koy_id"), on="koy_id", how="left").merge(d[["koy_id", "alevi", "ilce_key"]], on="koy_id", how="left"); PR["pop"] = PR["pop"].fillna(PR["pop"].median()); PR["sinif"] = PR.alevi.notna()
g = PR.groupby(["il", "sid"]); S = pd.DataFrame({"n_kul": g.size(), "pop_kul": g["pop"].sum(), "n_sinif": g.sinif.sum(), "n_alevi": g.alevi.sum(), "pos": g.pos_km.mean()}).reset_index()
ik = PR[PR.sinif].sort_values("ortak_km", ascending=False).drop_duplicates(["il", "sid"])[["il", "sid", "ilce_key"]]; S = S.merge(ik, on=["il", "sid"]).merge(SG, on=["il", "sid"]); S = S[S.n_sinif > 0].copy(); S["pay"] = S.n_alevi / S.n_sinif; S["y"] = 100 * S.paved; S["lnk"] = np.log(S.n_kul); S["lpk"] = np.log(S.pop_kul.clip(lower=1)); S["lkm"] = np.log(S.km); S["lpos"] = np.log1p(S.pos)
AR = pd.read_csv(SEGAR); S = S.merge(AR[["il", "sid", "oid", "elev_m", "climb_pk", "maxgrade_pct", "relief_m"]], on=["il", "sid", "oid"], how="left"); S["e100"] = S.elev_m / 100; S["c10"] = S.climb_pk / 10
S = S.replace([np.inf, -np.inf], np.nan).dropna(subset=["y", "pay", "lnk", "lpk", "lkm", "lpos", "km", "e100", "c10", "maxgrade_pct"]).reset_index(drop=True)
S["tip"] = np.where(S.pay == 1, "yalnız Alevi", np.where(S.pay == 0, "yalnız diğer", "karma")); S["yA"] = (S.tip == "yalnız Alevi").astype(float); S["kar"] = (S.tip == "karma").astype(float)
print(f"  segment {len(S)} ({S.km.sum():.0f} km), ilçe {S.ilce_key.nunique()}")
for t, x in S.groupby("tip"): print(f"    {t:13s}: km ağırlıklı ort. yükseklik {np.average(x.elev_m, weights=x.km):.0f} m | km başına yükselti değişimi {np.average(x.climb_pk, weights=x.km):.1f} m | en dik eğim %{np.average(x.maxgrade_pct, weights=x.km):.1f}")
D = S.copy()
for c in ["e100", "c10", "maxgrade_pct"]: b, V = wfe(D, ["yA", "kar"], c, D.km.values); print(f"    ilçe içi fark, {c}: yalnız Alevi {st(b, V, 0)} | karma {st(b, V, 1)}")
for lb, ek in [("talep+uzaklık+uzunluk (makaledeki)", ["lnk", "lpk", "lpos", "lkm"]), ("+ yükseklik", ["lnk", "lpk", "lpos", "lkm", "e100"]), ("+ yükseklik + yükselti değişimi + en dik eğim", ["lnk", "lpk", "lpos", "lkm", "e100", "c10", "maxgrade_pct"])]:
    b, V = wfe(D, ["yA", "kar"] + ek, "y", D.km.values); print(f"    {lb:48s}: yalnız Alevi {st(b, V, 0)} | karma {st(b, V, 1)}" + (f" | yükseklik/100 m {st(b, V, 6)}" if "e100" in ek else ""))
b, V = wfe(D, ["yA", "kar"], "y", D.km.values); print(f"    yalnız ilçe FE (talepsiz): yalnız Alevi {st(b, V, 0)} | karma {st(b, V, 1)}")

print("\n=== C. dört il: süre farkı ve rota yüzey bileşimi (log süre x100) ===")
Y = pd.read_csv(J("cikti/tam/koy_yuzey_sinif_rota_4il.csv"), dtype={"koy_id": str})
X = d[d.il.isin(IL4)].merge(Y[["koy_id", "env", "unp", "sathi", "mod", "oth"]], on="koy_id").dropna(subset=["unp", "pct_100"]).reset_index(drop=True)
for c in ["unp", "sathi", "mod", "oth"]: X[c + "_pay"] = 100 * X.env * X[c] / 100 / X.km
X["kap_pay"] = X.sathi_pay + X.mod_pay + X.oth_pay
b0, V0 = feV(X, ["alevi"] + LL, "ly"); b1, V1 = feV(X, ["alevi", "unp_pay", "kap_pay"] + LL, "ly"); b2, V2 = feV(X, ["alevi", "unp_pay", "sathi_pay", "mod_pay", "oth_pay"] + LL, "ly")
print(f"  {n(X)} taban {st(b0, V0, 0, 100)} | + kaplamasız, kaplamalı {st(b1, V1, 0, 100)} | + kaplamasız, sathi, BSK/beton, diğer {st(b2, V2, 0, 100)}")
print(f"    katsayılar (puan başına, %): kaplamasız {st(b2, V2, 1, 100)} | sathi {st(b2, V2, 2, 100)} | BSK/beton {st(b2, V2, 3, 100)} | diğer {st(b2, V2, 4, 100)}")
print(f"    ham ort. payı (% rota): Alevi kaplamasız {X[X.alevi==1].unp_pay.mean():.1f}, BSK {X[X.alevi==1].mod_pay.mean():.1f} | diğer kaplamasız {X[X.alevi==0].unp_pay.mean():.1f}, BSK {X[X.alevi==0].mod_pay.mean():.1f}")

print("\n=== D. oy testi, ortak ilçeler (2011 CHP>=30, log-log) ===")
W = d[pd.to_numeric(d.chp11, errors="coerce").notna()].copy(); W["chp11"] = pd.to_numeric(W.chp11); W["cs"] = ((W.alevi == 0) & (W.chp11 >= 30)).astype(float)
b, V = feV(W, ["alevi", "cs"] + LL, "ly"); c, se, p = fark(b, V, 0, 1); print(f"  tümü {n(W)} CHP'li {int(W.cs.sum())}: Alevi {st(b, V, 0, 100)} | CHP'li {st(b, V, 1, 100)} | fark {c:+.2f} (SE {se:.2f}, p={p:.3f})")
gg = W.groupby("ilce_key").agg(a=("alevi", "sum"), c=("cs", "sum")); both = gg[(gg.a > 0) & (gg.c > 0)].index; WW = W[W.ilce_key.isin(both)].reset_index(drop=True)
b, V = feV(WW, ["alevi", "cs"] + LL, "ly"); c, se, p = fark(b, V, 0, 1); print(f"  ortak ilçeler ({len(both)}) {n(WW)} CHP'li {int(WW.cs.sum())}: Alevi {st(b, V, 0, 100)} | CHP'li {st(b, V, 1, 100)} | fark {c:+.2f} (SE {se:.2f}, p={p:.3f})")
for th in (50,):
    W["cs5"] = ((W.alevi == 0) & (W.chp11 >= th)).astype(float); gg = W.groupby("ilce_key").agg(a=("alevi", "sum"), c=("cs5", "sum")); bo = gg[(gg.a > 0) & (gg.c > 0)].index; W5 = W[W.ilce_key.isin(bo)].reset_index(drop=True)
    b, V = feV(W5, ["alevi", "cs5"] + LL, "ly"); c, se, p = fark(b, V, 0, 1); print(f"  ortak ilçeler, CHP>={th} ({len(bo)}) {n(W5)} CHP'li {int(W5.cs5.sum())}: CHP'li {st(b, V, 1, 100)} | fark {c:+.2f} (SE {se:.2f}, p={p:.3f})")

print("\n=== E. 255 olası Alevi köyü (tam panel, ayrı grup) ===")
os.environ.pop("LL_ORNEKLEM", None); F = ll_ortak._yukle_tam(REPO).reset_index(drop=True)
b, V = feV(F, ["alevi", "suspect"] + LL, "ly"); print(f"  tam panel {n(F)} şüpheli {int(F.suspect.sum())}: Alevi {st(b, V, 0, 100)} | olası Alevi {st(b, V, 1, 100)}")
F["chp11"] = pd.to_numeric(F.chp11, errors="coerce"); F["akp11"] = pd.to_numeric(F.akp11, errors="coerce")
for lb, m in [("teyitli Alevi", F.alevi == 1), ("olası Alevi (255)", F.suspect == 1), ("karşılaştırma", (F.alevi == 0) & (F.suspect == 0))]:
    x = F[m]; print(f"    {lb:18s}: köy {m.sum()}, oyu eşleşen {x.chp11.notna().sum()} | 2011 CHP ort. %{x.chp11.mean():.1f}, AKP ort. %{x.akp11.mean():.1f}")

print("\n=== F. mezra (NVI bağlı birim) ===")
TR = str.maketrans({"İ": "I", "ı": "I", "i": "I", "Ş": "S", "ş": "S", "Ğ": "G", "ğ": "G", "Ü": "U", "ü": "U", "Ö": "O", "ö": "O", "Ç": "C", "ç": "C", "Â": "A", "â": "A", "Î": "I", "î": "I", "Û": "U", "û": "U"})
def nz(s): s = unicodedata.normalize("NFKD", str(s).translate(TR).upper()); s = "".join(ch for ch in s if not unicodedata.combining(ch)); return re.sub(r"[^A-Z0-9]", "", s)
d["k"] = d.ilce_key.map(lambda s: "|".join(nz(p) for p in s.split("|"))) + "|" + d["name"].map(nz)
nv = pd.read_csv(J("cikti/tam/nvi_mahalle_tum.csv"), dtype=str); nv = nv[nv.koy_adi.notna() & (nv.koy_adi != "MERKEZ")].copy(); nv["k"] = nv.il_adi.map(nz) + "|" + nv.ilce_adi.map(nz) + "|" + nv.koy_adi.map(nz)
T = pd.DataFrame({"n_koy": nv[nv.birim_tip == "KÖY"].groupby("k").size()}).join(nv[nv.birim_tip != "KÖY"].groupby("k").size().rename("n_bag")).fillna(0); T = T[T.n_koy == 1]
d["n_bag"] = d.k.map(T.n_bag); d["hb"] = (d.n_bag > 0).astype(float); d["lbag"] = np.log1p(d.n_bag)
e = d.dropna(subset=["n_bag"]).reset_index(drop=True); print(f"  mezra bilgisi olan {n(e)} | mezralı köy payı Alevi %{100*e[e.alevi==1].hb.mean():.0f}, diğer %{100*e[e.alevi==0].hb.mean():.0f}")
for lab, y, k, D0 in [("log süre x100", "ly", 100, e), ("ROTA5 puan", "pct5_100", 1, e.dropna(subset=["pct5_100"]).reset_index(drop=True))]:
    b0, V0 = feV(D0, ["alevi"] + LL, y); b1, V1 = feV(D0, ["alevi", "hb"] + LL, y); b2, V2 = feV(D0, ["alevi", "lbag"] + LL, y)
    print(f"  {lab} {n(D0)}: taban {st(b0, V0, 0, k)} | + mezra var {st(b1, V1, 0, k)} (mezra {st(b1, V1, 1, k)}) | + log(1+mezra) {st(b2, V2, 0, k)}")

print("\n=== G. Figür 3, yalnız ana arter (motorway/trunk/primary; secondary bağlantı yolu sayılır) ===")
for lab, sp, tr in [("ana tanım (secondary arter)", "spur_km", "trunk_km"), ("yalnız ana arter", "spur_km_main", "trunk_km_main")]:
    D0 = d.dropna(subset=[sp, tr]).reset_index(drop=True); D0["sh"] = D0[sp] / (D0[sp] + D0[tr]).clip(lower=1e-6); q = pd.qcut(D0.sh, 3, labels=False)
    for j in range(3): D0[f"q{j}"] = D0.alevi * (q == j); D0[f"h{j}"] = (q == j).astype(float)
    b, V = feV(D0, ["q0", "q1", "q2", "h1", "h2"] + LL, "ly"); c, s_, p = fark(b, V, 2, 0, 100)
    print(f"  {lab} {n(D0)}: " + " | ".join(f"üçte {j+1} (pay %{100*D0[q==j].sh.mean():.0f}): {st(b, V, j, 100)}" for j in range(3)) + f" | yüksek−düşük {c:+.2f} (SE {s_:.2f}, p={p:.3f})")

print("\n=== H. 2008 nüfusu (en erken ADNKS) ===")
A_ = pd.read_csv(J("medas_data/merged/adnks_koy.csv"), usecols=["il", "ilce", "birim", "birim_tipi", "yil", "deger"]); A_ = A_[A_.birim_tipi.astype(str).str.lower().str.startswith("k")].copy()
A_["k"] = A_.il.map(nz) + "|" + A_.ilce.map(nz) + "|" + A_.birim.map(nz); A_ = A_[~A_.duplicated(["k", "yil"], keep=False)]; Wp = A_.pivot_table(index="k", columns="yil", values="deger", aggfunc="first")
d["p2008"] = pd.to_numeric(d.k.map(Wp[2008]), errors="coerce"); d["lp08"] = np.log(d.p2008.clip(lower=1))
for lab, y, k, D0 in [("log süre x100", "ly", 100, d), ("ROTA5 puan", "pct5_100", 1, d.dropna(subset=["pct5_100"]))]:
    D0 = D0.dropna(subset=["lp08", "log_pop"]).reset_index(drop=True); b0, V0 = feV(D0, ["alevi"] + LL, y); b1, V1 = feV(D0, ["alevi", "lp08"] + LL, y); b2, V2 = feV(D0, ["alevi", "log_pop"] + LL, y)
    print(f"  {lab} {n(D0)}: taban {st(b0, V0, 0, k)} | + log 2008 nüfusu {st(b1, V1, 0, k)} | + log 2024 nüfusu {st(b2, V2, 0, k)}")
