#!/usr/bin/env python3
"""ll42_nufus_esigi.py — KÖYDES 100 nüfus öncelik eşiği testleri (2026-11-23)
YPK 2018/6 Ek: sathi kaplama projelerinde nüfusu <100 olan (ya da altına düşmesi beklenen) yerleşimler öncelikli sayılmıyor.
Sorular: (i) nüfus<100 göstergesi farkı ne kadar açıklıyor; (ii) yalnız nüfusu >=100 köylerde fark duruyor mu;
(iii) esnek nüfus dilimleri; (iv) Alevi x küçük köy etkileşimi; (v) 2017 (kural yılı) ve 2008 (en erken ADNKS) nüfusuyla;
(vi) bağlı birimi (mezra) olmayan köylerde.
Sonuçlar: ROTA5 = rotanın köye en yakın 5 km'sinde kaplamalı pay (puan, 4 il); ROTA = tüm rota (puan, 4 il); ly = log süre x100 (34 il).
Model: ilçe FE + LL kontrolleri, ilçe kümeli SE (ll_ortak.feV). Örneklem: LL_ORNEKLEM=A.
Kullanım: LL_ORNEKLEM=A PYTHONPATH=/tmp/pylib python3 ll42_nufus_esigi.py <repo kökü>
"""
import sys, os, math, re, unicodedata
import numpy as np, pandas as pd
REPO = os.path.abspath(sys.argv[1]); HK = os.path.join(REPO, "analysis"); sys.path.insert(0, HK); J = lambda *a: os.path.join(REPO, *a)
from ll_ortak import *
d = yukle(REPO).reset_index(drop=True); d["il"] = d.ilce_key.str.split("|").str[0]; IL4 = ["TOKAT", "SIVAS", "ERZINCAN", "AMASYA"]
n = lambda D: f"[N={len(D)}, Alevi={int(D.alevi.sum())}, ilçe={D.ilce_key.nunique()}]"
TR = str.maketrans({"İ": "I", "ı": "I", "i": "I", "Ş": "S", "ş": "S", "Ğ": "G", "ğ": "G", "Ü": "U", "ü": "U", "Ö": "O", "ö": "O", "Ç": "C", "ç": "C", "Â": "A", "â": "A", "Î": "I", "î": "I", "Û": "U", "û": "U"})
def nz(s): s = unicodedata.normalize("NFKD", str(s).translate(TR).upper()); s = "".join(ch for ch in s if not unicodedata.combining(ch)); return re.sub(r"[^A-Z0-9]", "", s)
d["k"] = d.ilce_key.map(lambda s: "|".join(nz(p) for p in s.split("|"))) + "|" + d["name"].map(nz)
A = pd.read_csv(J("medas_data/merged/adnks_koy.csv"), usecols=["il", "ilce", "birim", "birim_tipi", "yil", "deger"]); A = A[A.birim_tipi.astype(str).str.lower().str.startswith("k")].copy()
A["k"] = A.il.map(nz) + "|" + A.ilce.map(nz) + "|" + A.birim.map(nz); A = A[~A.duplicated(["k", "yil"], keep=False)]
W = A.pivot_table(index="k", columns="yil", values="deger", aggfunc="first")
for y in [2008, 2017, 2024]: d[f"p{y}"] = d.k.map(W[y]) if y in W.columns else np.nan
nv = pd.read_csv(J("cikti/tam/nvi_mahalle_tum.csv"), dtype=str); nv = nv[nv.koy_adi.notna() & (nv.koy_adi != "MERKEZ")].copy(); nv["k"] = nv.il_adi.map(nz) + "|" + nv.ilce_adi.map(nz) + "|" + nv.koy_adi.map(nz)
T = pd.DataFrame({"n_koy": nv[nv.birim_tip == "KÖY"].groupby("k").size()}).join(nv[nv.birim_tip != "KÖY"].groupby("k").size().rename("n_bag")).fillna(0); T = T[T.n_koy == 1]
d["n_bag"] = d.k.map(T.n_bag)
Rt = pd.read_csv(J("cikti/tam/koy_asfalt_rota_4il.csv"), dtype={"koy_id": str})[["koy_id", "pct_100", "pct5_100"]]
Tq = pd.read_csv(J("cikti/tam/koy_yol_talebi.csv"), dtype={"koy_id": str})[["koy_id", "n5", "pop5"]]
d = d.merge(Rt, on="koy_id", how="left").merge(Tq, on="koy_id", how="left"); d["ln5"] = np.log(d.n5); d["lpop5"] = np.log(d.pop5.clip(lower=1))
def kucuk(D, col="pop"):
    D = D.copy(); D["small"] = (D[col] < 100).astype(float); D["lp"] = np.log(D[col].clip(lower=1)); return D
BINS = [(0, 50), (50, 100), (100, 150), (150, 250), (250, 500), (500, 1e9)]
def bins(D, col="pop"):
    D = D.copy(); nm = []
    for j, (lo, hi) in enumerate(BINS[1:], 1): c = f"b{j}"; D[c] = ((D[col] >= lo) & (D[col] < hi)).astype(float); nm.append(c)
    return D, nm
def st(b, V, i=0, k=1): se = math.sqrt(V[i, i]); return f"{k*b[i]:+.2f} (SE {k*se:.2f}, p={pz(b[i], se):.3f})"
def sat(lbl, D, y, ek=[], k=1):
    D = D.dropna(subset=[y] + list(ek)).reset_index(drop=True)
    if D.alevi.sum() < 15 or (D.alevi == 0).sum() < 15: print(f"    {lbl:46s} {n(D)}: yetersiz"); return None
    b, V = feV(D, ["alevi"] + list(ek) + LL, y); print(f"    {lbl:46s} {n(D)}: Alevi {st(b, V, 0, k)}" + (f" | küçük(<100) {st(b, V, 1, k)}" if list(ek)[:1] == ["small"] else "")); return b, V
SON = [("ROTA5 — köye en yakın 5 km kaplamalı pay, puan (4 il)", "pct5_100", 1, True), ("ROTA — tüm rota kaplamalı pay, puan (4 il)", "pct_100", 1, True), ("log süre x100, % (34 il)", "ly", 100, False)]
print(f"A örneklemi {n(d)}; nüfusu olan {int(d['pop'].notna().sum())}")
print("TEYİT: log süre", st(*feV(d, ["alevi"] + LL, "ly"), 0, 100), "[ref +2.04 (0.49)] | ROTA5", st(*feV(d[d.il.isin(IL4)].dropna(subset=['pct5_100']).reset_index(drop=True), ["alevi"] + LL, "pct5_100")), "[ref -11.95 (2.32)]")
e = d.dropna(subset=["pop", "p2024"]); print(f"ADNKS eşleşmesi: 2024 {int(d.p2024.notna().sum())}, 2017 {int(d.p2017.notna().sum())}, 2008 {int(d.p2008.notna().sum())} / {len(d)}; panel nüfusu = ADNKS 2024 olan pay %{100*(e['pop']==e.p2024).mean():.1f} (n={len(e)}); bağlı birim bilgisi {int(d.n_bag.notna().sum())}")
print("\n=== 0. Betimsel: nüfusu 100'ün altındaki köylerin payı ===")
for lbl, D in [("34 il", d), ("4 il, ROTA5 ölçüsü olan", d[d.il.isin(IL4) & d.pct5_100.notna()])]:
    for col in ["pop", "p2017", "p2008"]:
        E = D.dropna(subset=[col]); a = E[E.alevi == 1]; c = E[E.alevi == 0]
        print(f"  {lbl:24s} {col:6s}: Alevi %{100*(a[col]<100).mean():.1f} ({int((a[col]<100).sum())}/{len(a)}) | karşılaştırma %{100*(c[col]<100).mean():.1f} ({int((c[col]<100).sum())}/{len(c)}) | medyan {a[col].median():.0f} / {c[col].median():.0f}")
for ttl, y, k, dort in SON:
    D0 = d[d.il.isin(IL4)] if dort else d
    print(f"\n=== {ttl} ===")
    e = kucuk(D0.dropna(subset=["pop", y]).reset_index(drop=True))
    print("  [a] nüfus 2024 (paneldeki)")
    sat("LL (nüfusu olanlar)", e, y, [], k); sat("+ log nüfus", e, y, ["lp"], k); sat("+ küçük(<100)", e, y, ["small"], k); sat("+ küçük(<100) + log nüfus", e, y, ["small", "lp"], k)
    eb, nm = bins(e); sat("+ nüfus dilimleri (50/100/150/250/500)", eb, y, nm, k)
    sat("yalnız nüfus >= 100", e[e["pop"] >= 100], y, [], k); sat("yalnız nüfus >= 100, + log nüfus", e[e["pop"] >= 100], y, ["lp"], k); sat("yalnız nüfus < 100", e[e["pop"] < 100], y, [], k)
    e["aXs"] = e.alevi * e.small; b, V = feV(e, ["alevi", "aXs", "small"] + LL, y); c = b[0] + b[1]; s = math.sqrt(V[0, 0] + V[1, 1] + 2 * V[0, 1])
    print(f"    {'etkileşim: Alevi farkı >=100 köylerde':46s} {st(b, V, 0, k)} | <100 köylerde {k*c:+.2f} (SE {k*s:.2f}, p={pz(c, s):.3f}) | fark {st(b, V, 1, k)}")
    if y == "pct5_100":
        u = e.dropna(subset=["ln5", "lpop5"]); sat("kullanıcılar (log kul. köy + log kul. nüfus)", u, y, ["ln5", "lpop5"], k); sat("+ küçük(<100) + log nüfus + kullanıcılar", u, y, ["small", "lp", "ln5", "lpop5"], k)
    for col in ["p2017", "p2008"]:
        print(f"  [b] nüfus {col[1:]} (ADNKS)")
        f = kucuk(D0.dropna(subset=[col, y]).reset_index(drop=True), col)
        sat("LL (bu nüfusu olanlar)", f, y, [], k); sat("+ küçük(<100) + log nüfus", f, y, ["small", "lp"], k); sat("yalnız nüfus >= 100", f[f[col] >= 100], y, [], k)
    print("  [c] bağlı birimi olmayan köyler (n_bag = 0)")
    g = kucuk(D0.dropna(subset=["pop", y, "n_bag"]).reset_index(drop=True))
    sat("bağlı bilgisi olanlar, LL", g, y, [], k); g0 = g[g.n_bag == 0]; sat("bağlısız, LL", g0, y, [], k); sat("bağlısız, + küçük(<100) + log nüfus", g0, y, ["small", "lp"], k); sat("bağlısız ve nüfus >= 100", g0[g0["pop"] >= 100], y, [], k)
