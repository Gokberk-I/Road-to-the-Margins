#!/usr/bin/env python3
"""ll3_cikarim.py — log-log ana spec için çıkarım bataryası (2026-11-19). Yalnız ölçüm.

Modeller : LL  = log süre (ly, ×100 = %) ~ alevi + LL + ilçe FE ;  PACE = pace (sn/km) ~ alevi + LL + ilçe FE ;
           SAN = duration_s (sn) ~ alevi + SN + ilçe FE (yalnız bölüm 1, 2, 4 karşılaştırma için).
Kullanım : PYTHONPATH=/tmp/pylib python3 ll3_cikarim.py <repo> [--bolum teyit|se|wild|perm|il|ilce|conley|spec|agirlik|ozet|hepsi]
                                                          [--B 1999] [--R 2000] [--parca k/n]
           --bolum ozet : /tmp/ll3_sec_*.txt bölümlerini birleştirip ll3_cikti.txt'yi yazar. Her bölüm /tmp/ll3_sec_<bolum>.txt'ye yazar.
           --B  wild bootstrap çekim sayısı (varsayılan 1999); --R permütasyon çekimi (varsayılan 2000, her iki sürüm için ayrı);
           --parca k/n : wild/perm çekimlerini n parçaya böler, k. parçayı (1-tabanlı) koşar (/tmp/ll3_<etiket>_<k>of<n>.npy);
                         bölüm metni yalnız n parçanın hepsi varsa yazılır.
Yöntemler: İlçe-içi demean edilmiş X,y üzerinde OLS; CR1 = G/(G-1)·(N-1)/(N-K), K=ilçe FE hariç kovaryat sayısı (ll_ortak.feV ile aynı); p normal yaklaşımlı.
           HC1 : N/(N-K) ve (parantezde) N/(N-K-G_ilçe) düzeltmeli.
           Wild cluster bootstrap: Rademacher, küme düzeyinde, null (alevi=0) dayatılmış (10_site_arazi_tam_orneklem.py::wild);
             t, CR0 küme sandviçiyle (gözlenen ve çekimlerde aynı); iki yanlı p=#{|t*|>=|t0|}/B.
           Permütasyon (a) düz: Alevi etiketi ilçe içinde karıştırılır; (b) mekânsal: ilçe içinde köyler ilçe merkezine göre yön (bearing) açısına
             göre sıralanır, etiket vektörü bu sırada rastgele dairesel kaydırılır (23d_permutasyon_site.py; etiket "koşuları" korunur).
             Örneklem: ilçe merkezi koordinatı olan köyler (koyler_control_stratumA.csv + koyler_treatment_relaxed.csv), gözlenen β bu örneklemde yeniden hesaplanır.
             Konum = (β_gözlenen − ort(null))/SD(null); p = #{|x−ort| >= |β−ort|}/R.
           Conley: Bartlett çekirdeği, köyler arası büyük daire (haversine) mesafesi, kesim 50/100/200 km; ilçe-içi demean X ve artık; küçük-örneklem düzeltmesi YOK
             (karşılaştırma için ilçe-küme CR0 aynı biçimde verilir).
           Spec eğrisi: 7 blok (mesafe{lkm,lkm2}, lcirc, gain_pk, max_grade_pct, {turn,sharp}, {up,down}, {dem_slope,dem_tri}) tüm altkümeler (128); ilçe-küme CR1.
           Ağırlık: (a) hem Alevi hem kontrolü olan ilçeler; (b) ilçe-eşit: her köye 1/n_ilçe ağırlığı (her ilçe toplam ağırlık 1) WLS —
             repoda 'district-equal' tanımı bulunamadı, bu yorum seçildi; (c) nK>=10 ilçeler. İlçe-küme CR1 (ağırlıklı skorlarla).
"""
import sys, os, math, glob, json, time
import numpy as np
REPO = os.path.abspath(sys.argv[1]); HK = os.path.join(REPO, "analysis"); sys.path.insert(0, HK)
from ll_ortak import *
import pandas as pd
args = sys.argv[2:]
def opt(n, default=None):
    return args[args.index(n) + 1] if n in args else default
BOL = opt("--bolum", "hepsi"); B = int(opt("--B", 1999)); R = int(opt("--R", 2000)); PARCA = opt("--parca")
PK, PN = (int(x) for x in PARCA.split("/")) if PARCA else (1, 1)
d = yukle(REPO).reset_index(drop=True)
N = len(d)
def sec(name, lines):
    open(f"/tmp/ll3_sec_{name}.txt", "w").write("\n".join(lines) + "\n"); print("\n".join(lines))

# ---------- çekirdek ----------
class M:   # ilçe-içi demean edilmiş model
    def __init__(s, D, cols, y):
        g = D.groupby("ilce_key"); s.cols = list(cols)
        s.y = (D[y] - g[y].transform("mean")).values
        s.X = np.column_stack([(D[c] - g[c].transform("mean")).values for c in cols])
        s.ilce = pd.factorize(D.ilce_key)[0]; s.il = pd.factorize(D.k_il)[0]; s.idx = D.index.values
def ols(X, y, cl, w=None, hc=None):
    """alevi (kol 0) için b, se_CR1; ayrıca tüm b. cl: küme kodları. hc: 'hc1' ise HC1."""
    n, K = X.shape
    Xw = X if w is None else X * w[:, None]
    A = np.linalg.pinv(X.T @ Xw); b = A @ (Xw.T @ y); u = y - X @ b
    S = Xw * u[:, None]
    if hc:
        M_ = (S * u[:, None] / (1 if w is None else w[:, None])).T @ X if False else (X * (u * (1 if w is None else w))[:, None]).T @ (X * (u * (1 if w is None else w))[:, None])
        return b, A @ M_ @ A
    c = pd.factorize(cl)[0]; G = c.max() + 1
    Sg = np.column_stack([np.bincount(c, S[:, j], G) for j in range(K)])
    Mm = Sg.T @ Sg
    return b, (G / (G - 1)) * ((n - 1) / (n - K)) * A @ Mm @ A, G
def cr(m, rows=None, level="ilce", w=None):
    X, y = (m.X, m.y) if rows is None else (m.X[rows], m.y[rows])
    c = (m.ilce if level == "ilce" else m.il); c = c if rows is None else c[rows]
    b, V, G = ols(X, y, c, w); return b[0], math.sqrt(V[0, 0]), G
def fm(b, se, k=100, u="%"): return f"{k*b:+.2f}{u} (SE {k*se:.2f}, p={pz(b, se):.3f})"

MOD = {"LL": (LL, "ly", 100, "%"), "PACE": (LL, "pace", 1, " sn/km"), "SAN": (SN, "duration_s", 1, " sn")}
_cache = {}
def mod(name):
    if name not in _cache: cols, y, _, _ = MOD[name]; _cache[name] = M(d, ["alevi"] + cols, y)
    return _cache[name]
def pay(rows=None, dd=None):
    dd = d if rows is None else d.iloc[rows]
    return f"N={len(dd)}, Alevi={int(dd.alevi.sum())}, ilçe={dd.ilce_key.nunique()}, il={dd.k_il.nunique()}"
def tag(name): return f"[{name}: {MOD[name][1]}~alevi+{'LL' if name!='SAN' else 'SN'}+ilçeFE; {pay()}]"

# ---------- teyit ----------
def b_teyit():
    L = ["=== 0. TEYİT (referanslar) ==="]
    for nm, ref in [("LL", "+1.83% (SE 0.47)"), ("PACE", "+1.39 sn/km (SE 0.36)"), ("SAN", "+30.39 sn (SE 13.70)")]:
        cols, y, k, u = MOD[nm]; b, V = feV(d, ["alevi"] + cols, y)
        L.append(f"TEYİT {nm}: {yaz(b, V, 0, k, u)}  | beklenen {ref} | {pay()}")
        m = mod(nm); b2, se2, G = cr(m); L.append(f"   hızlı çekirdek: {fm(b2, se2, k, u)}  (G={G})")
    b, V = feV(d, ["alevi"] + LL, "ly", cl="k_il"); L.append(f"TEYİT LL il-küme: {yaz(b, V)} | beklenen SE 0.53 | G_il={d.k_il.nunique()}")
    sec("teyit", L)

# ---------- 1. SE ----------
def b_se():
    L = ["=== 1. Kümelenmiş SE / p (normal yaklaşım) ==="]
    for nm in ["LL", "PACE", "SAN"]:
        _, _, k, u = MOD[nm]; m = mod(nm); L.append(tag(nm))
        for lvl, lab in [("ilce", "ilçe-küme CR1"), ("il", "il-küme CR1")]:
            b, se, G = cr(m, level=lvl); L.append(f"  {lab:16s} G={G:3d}: {fm(b, se, k, u)}")
        K = m.X.shape[1]; G = m.ilce.max() + 1
        b, V = ols(m.X, m.y, None, hc=True)
        for lab, f in [("HC1 N/(N-K)", N / (N - K)), (f"HC1 N/(N-K-G_ilçe) (G={G})", N / (N - K - G))]:
            se = math.sqrt(f * V[0, 0]); L.append(f"  {lab:28s}: {fm(b[0], se, k, u)}  (N={N})")
    sec("se", L)

# ---------- parçalı çekim yardımcıları ----------
def parts_done(tg):
    fs = sorted(glob.glob(f"/tmp/ll3_{tg}_*of{PN}.npy"))
    return fs if len(fs) == PN else None
def collect(tg):
    fs = parts_done(tg); return None if fs is None else np.concatenate([np.load(f) for f in fs])

# ---------- 2. wild ----------
def wild_draws(m, level, Bk, seed):
    X, y = m.X, m.y; codes = m.ilce if level == "ilce" else m.il; G = codes.max() + 1
    XtXi = np.linalg.pinv(X.T @ X); a = XtXi[0]; r = X @ a; Pm = XtXi @ X.T
    def tst(yv):
        bb = Pm @ yv; u = yv - X @ bb; s = np.bincount(codes, r * u, G); return bb[0] / math.sqrt((s * s).sum())
    t0 = tst(y); Xr = X[:, 1:]; br = np.linalg.lstsq(Xr, y, rcond=None)[0]; fit = Xr @ br; ur = y - fit
    rng = np.random.default_rng(seed); ts = np.empty(Bk)
    for i in range(Bk):
        w = rng.choice([-1.0, 1.0], G)[codes]; ts[i] = tst(fit + w * ur)
    return t0, ts, G
def b_wild():
    Bk = B // PN + (1 if PK <= B % PN else 0)   # parçalar B'yi paylaşır
    t0s = {}
    for nm in ["LL", "PACE", "SAN"]:
        for lvl in ["ilce", "il"]:
            tg = f"wild_{nm}_{lvl}"; t0, ts, G = wild_draws(mod(nm), lvl, Bk, 1000 * PK + (7 if lvl == "il" else 3) + len(nm))
            np.save(f"/tmp/ll3_{tg}_{PK}of{PN}.npy", ts); t0s[tg] = (float(t0), int(G))
    json.dump({k: v for k, v in t0s.items()}, open("/tmp/ll3_wild_t0.json", "w"))
    t0s = json.load(open("/tmp/ll3_wild_t0.json"))
    L = [f"=== 2. Wild cluster bootstrap (Rademacher, null dayatılmış, hedef B={B}) ==="]; ok = True
    for nm in ["LL", "PACE", "SAN"]:
        L.append(tag(nm))
        for lvl, lab in [("ilce", "ilçe"), ("il", "il")]:
            tg = f"wild_{nm}_{lvl}"; ts = collect(tg)
            if ts is None: ok = False; continue
            t0, G = t0s[tg]; L.append(f"  {lab}-küme G={G}: t0(CR0)={t0:.2f}, wild p={(np.abs(ts) >= abs(t0)).mean():.4f} (0 ise <1/{len(ts)})  (çekim={len(ts)}; |t*| ort={np.abs(ts).mean():.2f}, 95. yüzdelik |t*|={np.quantile(np.abs(ts), .95):.2f})")
    if ok: sec("wild", L)
    else: print("wild: parçalar eksik, bölüm metni yazılmadı")

# ---------- 3. permütasyon ----------
def load_perm_sample():
    AT = os.path.join(REPO, "scripts/outcome/access_time")
    co = pd.concat([pd.read_csv(f"{AT}/koyler_control_stratumA.csv"), pd.read_csv(f"{AT}/koyler_treatment_relaxed.csv")], ignore_index=True)
    co = co[["koy_id", "ilce_center_lat", "ilce_center_lon"]].drop_duplicates("koy_id"); co["koy_id"] = co.koy_id.astype(str)
    x = d.copy(); x["koy_id"] = x.koy_id.astype(str); x = x.merge(co, on="koy_id", how="left"); nmiss = int(x.ilce_center_lat.isna().sum())
    x = x[x.ilce_center_lat.notna()].reset_index(drop=True)
    x["bearing"] = np.degrees(np.arctan2((x.lon - x.ilce_center_lon) * np.cos(np.radians(x.ilce_center_lat)), x.lat - x.ilce_center_lat)) % 360
    x = x.sort_values(["ilce_key", "bearing"]).reset_index(drop=True)   # ilçe blokları bitişik, blok içi yön sıralı
    return x, nmiss
def b_perm():
    C, nmiss = load_perm_sample(); n = len(C)
    mm = M(C, ["alevi"] + LL, "ly"); X = mm.X[:, 1:]; Q, _ = np.linalg.qr(X)
    ydm = {"ly": mm.y}
    gp = C.groupby("ilce_key"); ydm["pace"] = (C.pace - gp.pace.transform("mean")).values
    yr = {k: v - Q @ (Q.T @ v) for k, v in ydm.items()}
    cnt = np.bincount(mm.ilce); starts = np.r_[0, np.cumsum(cnt)[:-1]]; blocks = [(s, s + c) for s, c in zip(starts, cnt)]
    def dm(a): return a - np.repeat(np.add.reduceat(a, starts) / cnt, cnt)
    def beta(a, k):
        adm = dm(a); ar = adm - Q @ (Q.T @ adm); return float(ar @ yr[k] / (ar @ ar))
    a0 = C.alevi.values.astype(float); bo = {k: beta(a0, k) for k in yr}
    Rk = R // PN + (1 if PK <= R % PN else 0); rng = np.random.default_rng(500 + PK)
    out = np.empty((Rk, 4))
    for r in range(Rk):
        a = a0.copy(); a2 = a0.copy()
        for s, e in blocks:
            a[s:e] = rng.permutation(a0[s:e]); a2[s:e] = np.roll(a0[s:e], rng.integers(0, e - s))
        out[r] = [beta(a, "ly"), beta(a, "pace"), beta(a2, "ly"), beta(a2, "pace")]
    np.save(f"/tmp/ll3_perm_{PK}of{PN}.npy", out)
    json.dump({"bo": bo, "n": n, "nA": int(a0.sum()), "G": len(blocks), "nmiss": nmiss}, open("/tmp/ll3_perm_obs.json", "w"))
    x = collect("perm")
    if x is None: print("perm: parçalar eksik"); return
    ob = json.load(open("/tmp/ll3_perm_obs.json")); bo = ob["bo"]
    L = ["=== 3. İlçe-içi permütasyon ===", f"örneklem (ilçe merkezi koordinatı olan köyler): N={ob['n']}, Alevi={ob['nA']}, ilçe={ob['G']}; koordinatsız dışarıda kalan köy={ob['nmiss']}; çekim={len(x)} (her sürüm)"]
    for j, (k, nm, kk, u) in enumerate([("ly", "LL (log süre)", 100, "%"), ("pace", "PACE", 1, " sn/km")]):
        for off, lab in [(0, "(a) düz ilçe-içi karıştırma"), (2, "(b) mekânsal (yön-sıralı dairesel kaydırma)")]:
            v = x[:, off + j]; mu, sd = v.mean(), v.std(); z = (bo[k] - mu) / sd; p = (np.abs(v - mu) >= abs(bo[k] - mu)).mean()
            L.append(f"  {nm:14s} {lab:44s}: β_gözlenen={kk*bo[k]:+.3f}{u}; null ort={kk*mu:+.3f}, SD={kk*sd:.3f}; konum={z:+.2f} SD; iki yanlı p={p:.4f} (çekim={len(v)}; p=0 ise <1/{len(v)})")
    sec("perm", L)

# ---------- 4. il çıkar ----------
def b_il():
    L = ["=== 4. İl çıkar ==="]
    for nm in ["LL", "PACE", "SAN"]:
        _, _, k, u = MOD[nm]; m = mod(nm); L.append(tag(nm)); rows = []
        for il in sorted(d.k_il.unique()):
            r = np.where(d.k_il.values != il)[0]; b, se, G = cr(m, r); rows.append((il, b, se, pz(b, se), len(r), int(d.alevi.values[r].sum()), G, int(d.alevi.values[d.k_il.values == il].sum())))
        t = pd.DataFrame(rows, columns=["il", "b", "se", "p", "N", "nA", "G", "nA_il"]).sort_values("b")
        lo, hi = t.iloc[0], t.iloc[-1]
        L.append(f"  34 il çıkarma (her biri N~{int(t.N.median())}): min {k*lo.b:+.2f}{u} ({lo.il}, SE {k*lo.se:.2f}, p={lo.p:.3f}, N={lo.N}, Alevi={lo.nA}, G={lo.G}); max {k*hi.b:+.2f}{u} ({hi.il}, SE {k*hi.se:.2f}, p={hi.p:.3f}, N={hi.N}, Alevi={hi.nA}, G={hi.G}); en yüksek p={t.p.max():.3f} ({t.sort_values('p').iloc[-1].il})")
        for _, r in t.iterrows():
            L.append(f"     çıkan {r.il:15s} (Alevi {r.nA_il:4d}): {k*r.b:+.2f}{u} SE {k*r.se:.2f} p={r.p:.3f}")
        for lab, drop in [("Sivas hariç", ["SIVAS"]), ("Sivas+Erzincan hariç", ["SIVAS", "ERZINCAN"]), ("Sivas+E3(Tunceli,Bingöl,Muş) hariç", ["SIVAS"] + E3), ("E3 hariç", E3)]:
            r = np.where(~d.k_il.isin(drop).values)[0]; b, se, G = cr(m, r)
            L.append(f"  {lab:36s}: {fm(b, se, k, u)}  [{pay(r)}]")
    sec("il", L)

# ---------- 5. ilçe çıkar ----------
def b_ilce():
    L = ["=== 5. İlçe çıkar (katsayıyı en çok değiştiren 5 ilçe) ==="]
    keys = d.ilce_key.values; uk = pd.unique(keys)
    for nm in ["LL", "PACE", "SAN"]:
        _, _, k, u = MOD[nm]; m = mod(nm); b0, se0, _ = cr(m); L.append(tag(nm) + f"  tam: {fm(b0, se0, k, u)}"); rows = []
        for q in uk:
            r = np.where(keys != q)[0]; b, se, G = cr(m, r); s = d[keys == q]; rows.append((q, b, se, int(s.alevi.sum()), int((1 - s.alevi).sum())))
        t = pd.DataFrame(rows, columns=["ilce", "b", "se", "nA", "nC"]); t["dif"] = (t.b - b0).abs(); t = t.sort_values("dif", ascending=False)
        L.append(f"  159 ilçe çıkarma aralığı: min {k*t.b.min():+.2f}{u}, max {k*t.b.max():+.2f}{u}")
        for _, r in t.head(5).iterrows(): L.append(f"     çıkan {r.ilce:30s} Alevi={r.nA}, kontrol={r.nC}: yeni β {k*r.b:+.2f}{u} (SE {k*r.se:.2f}; Δ={k*(r.b-b0):+.2f})")
    sec("ilce", L)

# ---------- 6. Conley ----------
def b_conley():
    L = ["=== 6. Conley (Bartlett, büyük daire) ==="]; lat, lon = np.radians(d.lat.values), np.radians(d.lon.values)
    nm_miss = int(d.lat.isna().sum() + d.lon.isna().sum()); L.append(f"lat/lon eksik köy: {nm_miss}; N={N}")
    cuts = [50, 100, 200]; mods = {nm: mod(nm) for nm in ["LL", "PACE", "SAN"]}
    fits = {}
    for nm, m in mods.items():
        A = np.linalg.pinv(m.X.T @ m.X); b = A @ (m.X.T @ m.y); u = m.y - m.X @ b; S = m.X * u[:, None]; fits[nm] = (A, b, S, [np.zeros((S.shape[1],) * 2) for _ in cuts])
    bs = 400
    for i0 in range(0, N, bs):
        i1 = min(N, i0 + bs)
        dl = lat[None, :] - lat[i0:i1, None]; dn = lon[None, :] - lon[i0:i1, None]
        a = np.sin(dl / 2) ** 2 + np.cos(lat[i0:i1, None]) * np.cos(lat[None, :]) * np.sin(dn / 2) ** 2
        D = 2 * 6371.0 * np.arcsin(np.sqrt(np.clip(a, 0, 1)))
        for ci, c in enumerate(cuts):
            W = np.clip(1 - D / c, 0, None)
            for nm, (A, b, S, Ms) in fits.items(): Ms[ci] += S[i0:i1].T @ (W @ S)
    for nm in ["LL", "PACE", "SAN"]:
        _, _, k, u = MOD[nm]; A, b, S, Ms = fits[nm]; m = mods[nm]; L.append(tag(nm))
        c = m.ilce; Sg = np.column_stack([np.bincount(c, S[:, j], c.max() + 1) for j in range(S.shape[1])]); se0 = math.sqrt((A @ (Sg.T @ Sg) @ A)[0, 0])
        L.append(f"  β={k*b[0]:+.2f}{u}; ilçe-küme CR0 SE {k*se0:.2f} (p={pz(b[0], se0):.3f})")
        for ci, cc in enumerate(cuts):
            se = math.sqrt((A @ Ms[ci] @ A)[0, 0]); L.append(f"  Conley {cc:3d} km: SE {k*se:.2f}, p={pz(b[0], se):.3f}  (N={N}, Alevi={int(d.alevi.sum())})")
    sec("conley", L)

# ---------- 7. spec eğrisi ----------
def b_spec():
    blocks = [["lkm", "lkm2"], ["lcirc"], ["gain_pk"], ["max_grade_pct"], ["turn_deg_per_km", "sharp_per_km"], ["up", "down"], ["dem_slope", "dem_tri"]]
    L = ["=== 7. Spesifikasyon eğrisi (128 altküme; alevi + seçili bloklar + ilçe FE; ilçe-küme CR1) ==="]
    for nm in ["LL", "PACE"]:
        _, _, k, u = MOD[nm]; m = mod(nm); pos = {c: i for i, c in enumerate(m.cols)}; res = []
        for mask in range(128):
            cols = ["alevi"] + [c for j in range(7) if mask >> j & 1 for c in blocks[j]]; ix = [pos[c] for c in cols]
            b, V, G = ols(m.X[:, ix], m.y, m.ilce); se = math.sqrt(V[0, 0]); res.append((b[0], se, pz(b[0], se), bool(mask & 1)))
        t = pd.DataFrame(res, columns=["b", "se", "p", "mesafe"])
        def sm(s, lab):
            return (f"  {lab}: n_spec={len(s)}; min {k*s.b.min():+.2f}{u}, medyan {k*s.b.median():+.2f}{u}, max {k*s.b.max():+.2f}{u}; "
                    f"β>0: {int((s.b > 0).sum())}; p<.05: {int((s.p < .05).sum())}; (β>0 ve p<.05): {int(((s.b > 0) & (s.p < .05)).sum())}")
        L.append(tag(nm)); L.append(sm(t, "tüm 128")); L.append(sm(t[t.mesafe], "mesafe bloğu ({lkm,lkm2}) içeren 64")); L.append(sm(t[~t.mesafe], "mesafe bloğu olmayan 64"))
        L.append(f"  boş-kontrol spec (yalnız alevi+FE): {k*t.b.iloc[0]:+.2f}{u} (SE {k*t.se.iloc[0]:.2f}); tam spec: {k*t.b.iloc[127]:+.2f}{u} (SE {k*t.se.iloc[127]:.2f})")
    sec("spec", L)

# ---------- 8. ağırlıklandırma ----------
def b_agirlik():
    L = ["=== 8. Ağırlıklandırma / örneklem kısıtları (ilçe-küme CR1) ==="]
    cls = d.groupby("ilce_key").alevi.agg(["min", "max"]); both = set(cls.index[cls["min"] != cls["max"]])
    nn = d.groupby("ilce_key").ilce_key.transform("size").values
    for nm in ["LL", "PACE"]:
        _, _, k, u = MOD[nm]; m = mod(nm); L.append(tag(nm))
        b, se, G = cr(m); L.append(f"  referans (tüm örneklem): {fm(b, se, k, u)} G={G}")
        r = np.where(d.ilce_key.isin(both).values)[0]; b, se, G = cr(m, r); L.append(f"  (a) yalnız çift-sınıflı ilçeler: {fm(b, se, k, u)} [{pay(r)}]")
        w = 1.0 / nn; b, V, G = ols(m.X, m.y, m.ilce, w); se = math.sqrt(V[0, 0]); L.append(f"  (b) ilçe-eşit ağırlık (1/n_ilçe, WLS): {fm(b[0], se, k, u)} [{pay()}; G={G}]")
        wa = w[r]; b, V, G = ols(m.X[r], m.y[r], m.ilce[r], wa); se = math.sqrt(V[0, 0]); L.append(f"  (b') ilçe-eşit + yalnız çift-sınıflı ilçeler: {fm(b[0], se, k, u)} [{pay(r)}; G={G}]")
        r = np.where(d.nK.values >= 10)[0]; b, se, G = cr(m, r); L.append(f"  (c) nK>=10 ilçeler: {fm(b, se, k, u)} [{pay(r)}]")
    sec("agirlik", L)

SEC = ["teyit", "se", "wild", "perm", "il", "ilce", "conley", "spec", "agirlik"]
FN = dict(teyit=b_teyit, se=b_se, wild=b_wild, perm=b_perm, il=b_il, ilce=b_ilce, conley=b_conley, spec=b_spec, agirlik=b_agirlik)
if BOL == "ozet":
    out = [f"ll3_cikarim.py çıktısı (log-log ana spec; N={N}, Alevi={int(d.alevi.sum())}, ilçe={d.ilce_key.nunique()}, il={d.k_il.nunique()})", ""]
    for s in SEC:
        f = f"/tmp/ll3_sec_{s}.txt"; out += [open(f).read().rstrip(), ""] if os.path.exists(f) else [f"=== {s}: ÇALIŞTIRILMADI/ÖLÇÜLMEDİ ===", ""]
    open(os.path.join(HK, "ll3_cikti.txt"), "w").write("\n".join(out)); print("\n".join(out))
else:
    for s in (SEC if BOL == "hepsi" else [BOL]):
        t = time.time(); FN[s](); print(f"-- {s}: {time.time()-t:.1f} sn", file=sys.stderr)
