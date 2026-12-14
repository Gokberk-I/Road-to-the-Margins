#!/usr/bin/env python3
"""ll4b_karsi_olgu.py — karşı-olgu modeli (yalnız kontrollerden), log-log kovaryatlarıyla (2026-11-19).
Model: y = ilçe sabiti + X b, YALNIZ kontrol köylerinden (46'daki fit_predict mantığı); Alevi köylerine uygulanır. İlçesinde kontrol köyü olmayan Alevi köyü dışarıda.
Fark = gerçek − karşı-olgu.  Log fark: 100·(ly − tahmin), düzeltmesiz (smearing yok).  Saniye fark: duration_s − exp(tahmin)·ort(exp(eğitim artığı)) (düzeltmeli).
Kovaryat setleri: "LL-aynı" = tam LL (ana spec); "LL-esnek" = log rota km parçalı doğrusal (düğümler kontrol %5/10/25/50/75/90) + lcirc, gain_pk, max_grade, turn, sharp + 8 arazi.
Alt örneklemler (Alevi köyleri): tümü (ilçede >=1 kontrol); nK>=10; nK>=30; E3 hariç; nK>=10 ve Sivas hariç; nK>=10 içinde kuş uçuşu dilimleri.
Bootstrap: ilçe-kümeli (ilçeler iadeli çekilir, çekilen her kopya ayrı ilçe), model her çekimde yeniden kurulur, düğümler sabit. SE = bootstrap SD; aralık = %2.5–97.5 yüzdelik.
B_A: 47'deki gibi — kontrol köyleri ilçe-FE logit(Alevi ~ spec kovaryatları) ile p/(1−p) ağırlıklı (Alevi'si olmayan ilçede ağırlık 0); ağırlıklı ort. holdout hatası (ilçe-küme SE), etkin n.
Kullanım: PYTHONPATH=/tmp/pylib python3 ll4b_karsi_olgu.py <repo> [--B 399] [--parca k/n] > ll4b_cikti.txt
  --parca k/n: çekimlerin k. n'de birini hesaplar, /tmp/ll4b_boot_B<B>_<k>of<n>.npy yazar; tüm parçalar varsa tam çıktıyı yazar, yoksa yalnız 'PARÇA' satırı."""
import sys, os, math, time
from ll4a_form_secimi import *
t0 = time.time(); a = sys.argv
B = int(a[a.index("--B") + 1]) if "--B" in a else 399
PK, PN = (int(x) for x in a[a.index("--parca") + 1].split("/")) if "--parca" in a else (1, 1)
d, n0 = yukle_esnek(REPO); FM = formlar(d)
SPECS = {"LL-aynı": lambda D: D[LL].values, "LL-esnek": FM["LL-esnek"][0]}
X = {k: f(d) for k, f in SPECS.items()}; ly = d.ly.values; T = d.duration_s.values; al = d.alevi.values == 1; nK = d.nK.values; il = d.k_il.values; gc = d.gc_km.values
g_all, _ = pd.factorize(d.ilce_key); idx = d.groupby("ilce_key").indices; keys = list(idx.keys()); K = len(keys)
SUB = [("tümü (ilçede >=1 kontrol)", al & (nK > 0)), ("nK>=10", al & (nK >= 10)), ("nK>=30", al & (nK >= 30)), ("E3 hariç (Tunceli/Bingöl/Muş)", al & (nK > 0) & ~np.isin(il, E3)), ("nK>=10, Sivas hariç", al & (nK >= 10) & (il != "SIVAS"))] + \
      [(f"nK>=10, kuş uçuşu {nm} km", al & (nK >= 10) & (gc > lo) & (gc <= hi)) for lo, hi, nm in GB]
M = np.array([m for _, m in SUB]); NS = len(SUB)

def istat(Xs, rows, g, G):
    """bir (yeniden) örneklemde: her alt örneklem için [log fark ort. x100 (düzeltmesiz), saniye fark ort. (düzeltmeli), log fark düzeltmeli x100]."""
    c = ~al[rows]; Xr = Xs[rows]; p, u = core(Xr[c], ly[rows][c], g[c], Xr[~c], g[~c], G); sm = np.mean(np.exp(u))
    gl = 100 * (ly[rows][~c] - p); gs = T[rows][~c] - np.exp(p) * sm; gk = 100 * np.log(T[rows][~c] / (np.exp(p) * sm)); mm = M[:, rows][:, ~c]
    return np.concatenate([[np.nanmean(v[m]) if (m & np.isfinite(v)).any() else np.nan for m in mm] for v in (gl, gs, gk)])

if __name__ == "__main__":
    # ---- nokta tahminleri
    PT = {k: istat(Xs, np.arange(len(d)), g_all, g_all.max() + 1) for k, Xs in X.items()}
    nsub = [int((m & np.isfinite(0 * nK + 1)).sum()) for m in M]
    # ---- bootstrap parçası
    dosya = lambda k: f"/tmp/ll4b_boot_B{B}_{k}of{PN}.npy"; mine = [i for i in range(B) if i % PN == PK - 1]; out = np.full((len(mine), len(SPECS), 3 * NS), np.nan)
    for r_, i in enumerate(mine):
        rg = np.random.default_rng([20261119, i]); ks = rg.integers(0, K, K); rows = np.concatenate([idx[keys[k]] for k in ks]); g = np.repeat(np.arange(K), [len(idx[keys[k]]) for k in ks])
        for s, Xs in enumerate(X.values()): out[r_, s] = istat(Xs, rows, g, K)
    np.save(dosya(PK), out)
    if not all(os.path.exists(dosya(k)) for k in range(1, PN + 1)):
        print(f"PARÇA {PK}/{PN}: {len(mine)} çekim, {time.time()-t0:.0f} sn"); sys.exit()
    BS = np.concatenate([np.load(dosya(k)) for k in range(1, PN + 1)]); nb = BS.shape[0]
    # ---- ÇIKTI
    print(f"ll4b — karşı-olgu (yalnız kontrollerden) | örneklem N={len(d)} (ll_ortak N={n0}), Alevi {int(al.sum())}, kontrol {int((~al).sum())}, ilçe {d.ilce_key.nunique()}; ilçesinde kontrolü olmayan Alevi köyü {int((al & (nK == 0)).sum())}; bootstrap çekimi {nb} (ilçe-kümeli, {K} ilçe)")
    b, V = feV(d, ["alevi"] + LL, "ly"); b2, V2 = feV(d, ["alevi"] + LL, "pace"); b3, V3 = feV(d, ["alevi"] + SN, "duration_s")
    print(f"TEYİT: log-log {yaz(b, V)} [ref +1.83 (0.47)] | pace {yaz(b2, V2, k=1, birim=' sn/km')} [ref +1.39 (0.36)] | saniye {yaz(b3, V3, k=1, birim=' sn')} [ref +30.39 (13.70)]")
    print(f"Alevi köylerinin ilçedeki kontrol sayısı dağılımı: 0: {int((al&(nK==0)).sum())}, 1–9: {int((al&(nK>0)&(nK<10)).sum())}, 10–29: {int((al&(nK>=10)&(nK<30)).sum())}, 30+: {int((al&(nK>=30)).sum())}")
    print("Referans (taslak LL-esnek, B=299, log %): tümü +0.92 [−0.78,+2.31] n=1739 | nK>=10 +1.55 [+0.47,+2.63] n=1391 | nK>=30 +2.23 n=980 | E3 hariç +1.80 n=1403 | nK>=10 Sivas hariç +1.35 n=937 | dilimler +0.53/+1.72/+1.23/+1.88")
    for s, k in enumerate(SPECS):
        lo_, hi_ = np.nanpercentile(BS[:, s], [2.5, 97.5], axis=0); se = np.nanstd(BS[:, s], axis=0); pt = PT[k]
        print(f"\n=== {k}: Alevi − karşı-olgu (eşit ağırlık; bootstrap {nb} çekim) ===")
        print(f"{'alt örneklem':34s} {'n Alevi':>7s} {'ilçe':>5s} | {'log puan x100 (düzeltmesiz)':36s} | {'saniye (düzeltmeli)':36s} | log x100 düzeltmeli (nokta)")
        for j, (nm, m) in enumerate(SUB):
            nd = len(set(d.ilce_key.values[m]))
            print(f"{nm:34s} {int(m.sum()):7d} {nd:5d} | {pt[j]:+6.2f} (SE {se[j]:.2f}; [{lo_[j]:+.2f}, {hi_[j]:+.2f}])      | {pt[NS+j]:+7.1f} (SE {se[NS+j]:.1f}; [{lo_[NS+j]:+.1f}, {hi_[NS+j]:+.1f}]) | {pt[2*NS+j]:+.2f}")
    # ---- B_A: Alevi-benzeri kontrollerde yeniden ağırlıklı holdout hatası
    print("\n=== B_A: Alevi-benzeri kontrol köylerinde ağırlıklı ort. holdout hatası (log puan x100, düzeltmesiz; sn düzeltmeli). Ağırlık p/(1−p), p = ilçe-FE logit(Alevi ~ spec kovaryatları) ===")
    cls = d.groupby("ilce_key").alevi.agg(["min", "max"]); both = set(cls.index[cls["min"] != cls["max"]]); sm_ = d.ilce_key.isin(both).values
    Cdf = d[~al].reset_index(drop=True); gC, _ = pd.factorize(Cdf.ilce_key); GC = gC.max() + 1
    for k, Xs in X.items():
        S = np.where(sm_)[0]; Z = (Xs[S] - Xs[S].mean(0)) / np.where(Xs[S].std(0) > 0, Xs[S].std(0), 1); Dm = pd.get_dummies(d.ilce_key.values[S], dtype=float).values
        XX = np.column_stack([Z, Dm]); yv = al[S].astype(float); beta = np.zeros(XX.shape[1])
        for it in range(200):
            p = 1 / (1 + np.exp(-np.clip(XX @ beta, -30, 30))); W = p * (1 - p); step = np.linalg.solve(XX.T @ (XX * W[:, None]) + 1e-3 * np.eye(XX.shape[1]), XX.T @ (yv - p) - 1e-3 * beta); beta += step
            if np.abs(step).max() < 1e-8: break
        ps = np.full(len(d), np.nan); ps[S] = 1 / (1 + np.exp(-np.clip(XX @ beta, -30, 30))); w = np.where(~al, np.nan_to_num(ps / (1 - ps)), np.nan)[~al]
        cap = np.quantile(w[w > 0], .99); wc = np.minimum(w, cap)
        print(f"\n  {k}: ilçe-FE logit (Newton {it+1} adım) {len(S)} köy / {len(both)} ilçede; ağırlığı >0 olan kontrol {int((w>0).sum())} / {len(w)}")
        XC = Xs[~al]; yC = ly[~al]; TC = T[~al]
        for sema, ad in [("rast", "rastgele 5 kat"), ("yon", "yön çeyreği")]:
            fold = katlar(d, sema); el = np.full(len(Cdf), np.nan); es = np.full(len(Cdf), np.nan)
            for f in np.unique(fold):
                te = fold == f; tr = ~te; p, u = core(XC[tr], yC[tr], gC[tr], XC[te], gC[te], GC); el[te] = 100 * (yC[te] - p); es[te] = TC[te] - np.exp(p) * np.mean(np.exp(u))
            for e, u_ in [(el, "log x100"), (es, "sn")]:
                def wm(ww):
                    ok = np.isfinite(e) & (ww > 0); ee, www, kk = e[ok], ww[ok], gC[ok]; m = (www * ee).sum() / www.sum(); s = np.bincount(kk, www * (ee - m)); G = int((np.bincount(kk) > 0).sum())
                    return m, math.sqrt(G / (G - 1) * (s ** 2).sum()) / www.sum(), www.sum() ** 2 / (www ** 2).sum(), int(ok.sum())
                m0 = np.nanmean(e); m1, s1, ess, n1 = wm(w); m2, s2, ess2, _ = wm(wc)
                print(f"    {ad:15s} [{u_:8s}] ağırlıksız {m0:+7.2f} (n={int(np.isfinite(e).sum())}) | B_A {m1:+7.2f} (SE {s1:.2f}; etkin n {ess:.0f} / {n1}) | %99 kırpılmış {m2:+7.2f} (SE {s2:.2f}; etkin n {ess2:.0f})")
    print(f"\n(süre {time.time()-t0:.0f} sn)")
