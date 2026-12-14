#!/usr/bin/env python3
"""ll4a_form_secimi.py — fonksiyonel form seçimi, YALNIZ KONTROL köyleriyle (Alevi katsayısına bakılmaz) (2026-11-19).
Formlar (hepsi ilçe sabiti + eğimler, yalnız eğitim kontrollerinden):
  L  duration_s ~ SN      G  ly ~ SN      LL  ly ~ LL      P  pace ~ LL            (tam ana spec kovaryatları)
  L-esnek, G-esnek : rota km parçalı doğrusal (düğümler kontrol %10/25/50/75/90) + 5 rota değişkeni + 8 arazi değişkeni
  LL-esnek, P-esnek: log rota km parçalı doğrusal (düğümler kontrol %5/10/25/50/75/90) + lcirc, gain_pk, max_grade, turn, sharp + 8 arazi
Tahmin: log modellerde exp(tahmin) x eğitim artıklarının ortalama exp'i; pace modelinde tahmin x km.
Holdout (ayrılan kontrol köyleri): (1) ilçe içi rastgele 5 kat (her ilçede köyler rastgele katlara dağıtılır, tohum 20261119);
  (2) ilçe merkezine göre yön çeyreği (K/D/G/B) sırayla dışarıda (46'daki gibi). Eğitim kümesinde köyü olmayan ilçe -> tahmin yok (n raporlanır).
Örneklem: ll_ortak paneli, 8 arazi değişkeni + ilçe merkezi koordinatı eksik olanlar çıkarılmış (N başlıkta).
Kullanım: PYTHONPATH=/tmp/pylib python3 ll4a_form_secimi.py <repo kökü> > ll4a_cikti.txt
Modül olarak: ll4b ve ll4c `from ll4a_form_secimi import *` ile esnek kovaryatları/çekirdeği kullanır."""
import sys, os, math
REPO = os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 and os.path.isdir(os.path.abspath(sys.argv[1])) else os.path.expanduser("~/mnt/alevi-yol")
HK = os.path.join(REPO, "analysis"); sys.path.insert(0, HK)
from ll_ortak import *
import numpy as np, pandas as pd

TERR = ["up", "down", "dem_slope", "dem_tri", "slope_500m", "relief_1km", "tpi_1km", "valley_depth_1km"]
ROUTE = ["circuity", "elev_gain_m", "max_grade_pct", "turn_deg_per_km", "sharp_per_km"]
INT = ["lcirc", "gain_pk", "max_grade_pct", "turn_deg_per_km", "sharp_per_km"]

def yukle_esnek(repo):
    d = yukle(repo); n0 = len(d)
    ic = pd.read_csv(os.path.join(repo, "scripts/outcome/access_time/ilce_merkezleri_genis.csv")); ic["ilce_key"] = ic.k_il.astype(str) + "|" + ic.k_ilce.astype(str)
    d = d.merge(ic.drop_duplicates("ilce_key")[["ilce_key", "ilce_lat", "ilce_lon"]], on="ilce_key", how="left")
    d = d.dropna(subset=TERR + ["ilce_lat", "lat", "lon"]).reset_index(drop=True)
    dn = d.lat - d.ilce_lat; de = (d.lon - d.ilce_lon) * np.cos(np.radians(d.ilce_lat))
    d["quad"] = np.where(dn.abs() > de.abs(), np.where(dn > 0, 0, 2), np.where(de > 0, 1, 3))
    d["nK"] = d.ilce_key.map(d[d.alevi == 0].groupby("ilce_key").size()).fillna(0)
    return d, n0

def spl(x, knots): return np.column_stack([x] + [np.clip(x - k, 0, None) for k in knots])

def formlar(d):
    C = d[d.alevi == 0]; KR = C.km.quantile([.1, .25, .5, .75, .9]).values; KL = C.lkm.quantile([.05, .1, .25, .5, .75, .9]).values
    F_lev = lambda D: np.column_stack([spl(D.km.values, KR), D[ROUTE].values, D[TERR].values])
    F_ll = lambda D: np.column_stack([spl(D.lkm.values, KL), D[INT].values, D[TERR].values])
    F_sn = lambda D: D[SN].values; F_lo = lambda D: D[LL].values
    return {"L": (F_sn, "duration_s", "lev"), "G": (F_sn, "ly", "log"), "LL": (F_lo, "ly", "log"), "P": (F_lo, "pace", "pace"),
            "L-esnek": (F_lev, "duration_s", "lev"), "G-esnek": (F_lev, "ly", "log"), "LL-esnek": (F_ll, "ly", "log"), "P-esnek": (F_ll, "pace", "pace")}

def core(X, y, g, Xt, gt, G):
    """ilçe (g: 0..G-1) sabiti + ortak eğimler; yalnız (X,y,g) eğitim satırlarından. Döner: test tahmini (ilçe eğitimde yoksa NaN), eğitim artıkları."""
    cnt = np.bincount(g, minlength=G).astype(float); ok = cnt > 0; c1 = np.where(ok, cnt, 1)
    mu = np.column_stack([np.bincount(g, X[:, j], minlength=G) / c1 for j in range(X.shape[1])]); ym = np.bincount(g, y, minlength=G) / c1
    b = np.linalg.lstsq(X - mu[g], y - ym[g], rcond=None)[0]
    a = np.where(ok, ym - mu @ b, np.nan); return a[gt] + Xt @ b, y - (a[g] + X @ b)

def tahmin_T(p, u, kind, km):
    """modelin tahminini saniyeye çevir"""
    if kind == "lev": return p
    if kind == "log": return np.exp(p) * np.mean(np.exp(u))
    return p * km

def holdout(d, form, fold):
    """kontrol köyleri için ayrılan-kat hatası. Döner (e_sn, e_log100, T_hat) kontrol sırasıyla (C = d[alevi==0])."""
    F, y, kind = form; C = d[d.alevi == 0].reset_index(drop=True); X = F(C); yv = C[y].values; g, _ = pd.factorize(C.ilce_key); G = g.max() + 1
    es = np.full(len(C), np.nan); el = np.full(len(C), np.nan)
    for f in np.unique(fold):
        te = fold == f; tr = ~te; p, u = core(X[tr], yv[tr], g[tr], X[te], g[te], G); T = C.duration_s.values[te]
        Th = tahmin_T(p, u, kind, C.km.values[te]); ok = Th > 0
        es[te] = T - Th; el[te] = np.where(ok, 100 * np.log(T / np.where(ok, Th, 1)), np.nan)
    return es, el

def katlar(d, sema, seed=20261119):
    C = d[d.alevi == 0].reset_index(drop=True)
    if sema == "yon": return C.quad.values
    rng = np.random.default_rng(seed); fold = np.zeros(len(C), int)
    for _, ix in C.groupby("ilce_key").indices.items():
        perm = rng.permutation(len(ix)); fold[ix[perm]] = (np.arange(len(ix)) + rng.integers(0, 5)) % 5
    return fold

def dilim_ort(v, gc):
    return [np.nanmean(v[(gc > lo) & (gc <= hi)]) if ((gc > lo) & (gc <= hi)).any() else np.nan for lo, hi, _ in GB]

if __name__ == "__main__":
    d, n0 = yukle_esnek(REPO)
    print(f"ll4a — fonksiyonel form seçimi (yalnız kontrol köyleri). Örneklem: N={len(d)} (ll_ortak N={n0}; 8 arazi/ilçe merkezi eksik {n0-len(d)} köy çıkarıldı), Alevi {int(d.alevi.sum())} (HOLDOUT'a girmez), kontrol {int((d.alevi==0).sum())}, ilçe {d.ilce_key.nunique()}")
    b, V = feV(d, ["alevi"] + LL, "ly"); b2, V2 = feV(d, ["alevi"] + LL, "pace"); b3, V3 = feV(d, ["alevi"] + SN, "duration_s")
    dd = yukle(REPO); bb, VV = feV(dd, ["alevi"] + LL, "ly"); bp, Vp = feV(dd, ["alevi"] + LL, "pace"); bs, Vs = feV(dd, ["alevi"] + SN, "duration_s")
    print(f"TEYİT (ll_ortak tam panel N={len(dd)}, Alevi {int(dd.alevi.sum())}, ilçe {dd.ilce_key.nunique()}): log-log {yaz(bb, VV)} [ref +1.83 (0.47)] | pace {yaz(bp, Vp, k=1, birim=' sn/km')} [ref +1.39 (0.36)] | saniye {yaz(bs, Vs, k=1, birim=' sn')} [ref +30.39 (13.70)]")
    print(f"   (aynı üç spec, esnek-örneklem N={len(d)}: log-log {yaz(b, V)} | pace {yaz(b2, V2, k=1, birim=' sn/km')} | saniye {yaz(b3, V3, k=1, birim=' sn')})")
    FM = formlar(d); C = d[d.alevi == 0].reset_index(drop=True); gc = C.gc_km.values
    dp = C.groupby("ilce_key").pace.transform("mean").values; cut = np.quantile(dp, [1/3, 2/3]); terc = np.digitize(dp, cut)
    print(f"Kontrol köyü {len(C)}; kuş uçuşu dilimi n: " + " | ".join(f"{nm} km: {int(((gc>lo)&(gc<=hi)).sum())}" for lo, hi, nm in GB) + f"; ilçe hızı üçte birlikleri (ilçe kontrol ort. sn/km kesimleri {cut[0]:.1f}, {cut[1]:.1f}) n: hızlı {int((terc==0).sum())}, orta {int((terc==1).sum())}, yavaş {int((terc==2).sum())}")
    print("Holdout hatası = gerçek − tahmin (sn); % = 100·ln(gerçek/tahmin). Pozitif: model süreyi düşük tahmin ediyor.")
    for sema, ad in [("rast", "ŞEMA 1: ilçe içi rastgele 5 kat"), ("yon", "ŞEMA 2: ilçe merkezine göre yön çeyreği bloklu")]:
        fold = katlar(d, sema); R = {}
        print(f"\n{'='*20} {ad} {'='*20}")
        print(f"{'form':9s} {'n tahmin':>9s} {'RMSE sn':>8s} {'ort. hata sn':>12s} | kuş uçuşu dilimine göre ort. hata sn ({' | '.join(nm for _,_,nm in GB)}) | aynı, % ")
        for nm, fm in FM.items():
            es, el = holdout(d, fm, fold); R[nm] = es; ok = np.isfinite(es)
            print(f"{nm:9s} {int(ok.sum()):9d} {np.sqrt(np.nanmean(es**2)):8.1f} {np.nanmean(es):+12.1f} | " + " | ".join(f"{x:+6.1f}" for x in dilim_ort(es, gc)) + " | " + " | ".join(f"{x:+5.2f}" for x in dilim_ort(el, gc)))
        print(f"\n  İlçe hızı üçte biri × kuş uçuşu dilimi, ort. hata (sn)  [hücre n: " + ", ".join(f"{nm}: {int(((gc>lo)&(gc<=hi)).sum())}" for lo, hi, nm in GB) + " toplam üzerinden; tercile içi n aşağıda]")
        for nm in FM:
            for t, tn in enumerate(["hızlı ilçeler", "orta ilçeler", "yavaş ilçeler"]):
                m = terc == t; ns = [int(((gc > lo) & (gc <= hi) & m).sum()) for lo, hi, _ in GB]
                print(f"  {nm:9s} {tn:14s} " + " | ".join(f"{x:+6.1f} (n={n})" for x, n in zip(dilim_ort(np.where(m, R[nm], np.nan), gc), ns)))
