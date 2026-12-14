#!/usr/bin/env python3
"""ll1d_nufus.py — köy nüfusu (ADNKS) kontrolü: Alevi köyleri daha küçük mü, manşet nüfusla değişiyor mu (ll_ortak üzerine; kaynak taslak: diag_pop.py, diag_pop2.py).
Örneklem: nüfusu olan köyler (e = log_pop eksik olmayan); 183 Alevi köyünde nüfus eksik. Tüm modeller ilçe FE, SE ilçe-kümeli, normal p; log sonuçlar x100.
Bölümler: 1 denge (ilçe-içi log nüfus farkı); 2 manşet: nüfus kontrolsüz -> + log nüfus -> + onluk kuklalar -> ilçe×nüfus çeyreği FE; 2011 geçerli oy ölçüsüyle;
  3 farkın köy büyüklüğüyle değişimi (etkileşim, üçte birlikler); 4 pace, spur doz-tepkisi, Sivas hariç, saniye spec'inin nüfus kontrolüyle;
  5 geçerli oy 2011->2023 (Alevi−kontrol, ilçe içi; 2011 büyüklüğü sabitken); nüfusu eksik Alevi köyleri.
Kullanım: PYTHONPATH=/tmp/pylib python3 ll1d_nufus.py <repo> > ll1d_cikti.txt 2>&1
"""
import sys, os
REPO = os.path.abspath(sys.argv[1]); HK = os.path.join(REPO, "analysis"); sys.path.insert(0, HK)
from ll_ortak import *
d = yukle(REPO).reset_index(drop=True)
def st(b, V, i, k=100): se = math.sqrt(V[i, i]); return f"{k*b[i]:+.2f} (SE {k*se:.2f}, p={pz(b[i], se):.3f})"
def pay(e): return f"[N={len(e)}, Alevi={int(e.alevi.sum())}, ilçe={e.ilce_key.nunique()}]"
print(f"Tam örneklem {pay(d)}")
b, V = feV(d, ["alevi"] + LL, "ly"); print("TEYİT log-log:", yaz(b, V), "[ref +1.83 (0.47)]"); b, V = feV(d, ["alevi"] + LL, "pace"); print("TEYİT pace:", yaz(b, V, k=1, birim=""), "[ref +1.39 (0.36)]"); b, V = feV(d, ["alevi"] + SN, "duration_s"); print("TEYİT saniye:", yaz(b, V, k=1, birim=" sn"), "[ref +30.39 (13.70)]")
e = d.dropna(subset=["log_pop"]).copy(); e["lp2"] = e.log_pop ** 2
print(f"nüfusu olan {pay(e)}; nüfusu eksik: Alevi {int(d[d.alevi==1].log_pop.isna().sum())}, kontrol {int(d[d.alevi==0].log_pop.isna().sum())}")
print(f"nüfus medyanı: Alevi {e[e.alevi==1]['pop'].median():.0f} (n={int((e.alevi==1).sum())}), kontrol {e[e.alevi==0]['pop'].median():.0f} (n={int((e.alevi==0).sum())}); r(log_pop, log 2011 geçerli oy)={e.log_pop.corr(np.log(e.gec11.clip(lower=1))):.2f}")
print("\n=== 1. Denge: ilçe-içi log nüfus farkı (Alevi − kontrol), log puan ===")
b, V = feV(e, ["alevi"], "log_pop"); print("  ham:", st(b, V, 0), "→ oran", f"{math.exp(b[0]):.2f}", pay(e))
b, V = feV(e, ["alevi"] + LL, "log_pop"); print("  rota+arazi kovaryatlarıyla (LL):", st(b, V, 0), "→ oran", f"{math.exp(b[0]):.2f}", pay(e))
print("\n=== 2. Log-log manşet (%), nüfus kontrolleriyle ===")
b, V = feV(d, ["alevi"] + LL, "ly"); print("  tam örneklem, nüfus şartı yok         ", st(b, V, 0), pay(d))
b, V = feV(e, ["alevi"] + LL, "ly"); print("  nüfusu olanlar, nüfus kontrolü YOK     ", st(b, V, 0), pay(e))
b, V = feV(e, ["alevi", "log_pop"] + LL, "ly"); print("  + log nüfus                            ", st(b, V, 0), "| log nüfus katsayısı", st(b, V, 1), f"→ nüfus iki katına çıkınca süre {100*b[1]*math.log(2):+.2f}%")
b, V = feV(e, ["alevi", "log_pop", "lp2"] + LL, "ly"); print("  + log nüfus + karesi                   ", st(b, V, 0))
q = pd.qcut(e["pop"], 10, labels=False, duplicates="drop")
for j in range(1, int(q.max()) + 1): e[f"pq{j}"] = (q == j).astype(float)
b, V = feV(e, ["alevi"] + [f"pq{j}" for j in range(1, int(q.max()) + 1)] + LL, "ly"); print("  + nüfus onlukları (kukla)             ", st(b, V, 0))
e["cell"] = e.ilce_key + "|" + pd.qcut(e["pop"], 4, labels=False).astype(str)
def feC(D, cols, y, fe):
    g = D.groupby(fe); Y = (D[y] - g[y].transform("mean")).values; X = np.column_stack([(D[c] - g[c].transform("mean")).values for c in cols]); b = np.linalg.lstsq(X, Y, rcond=None)[0]; u = Y - X @ b; br = np.linalg.pinv(X.T @ X); M = np.zeros((len(cols),) * 2)
    for _, ix in D.groupby("ilce_key").indices.items(): sc = X[ix].T @ u[ix]; M += np.outer(sc, sc)
    G = D.ilce_key.nunique(); return b, (G / (G - 1)) * br @ M @ br
b, V = feC(e, ["alevi"] + LL, "ly", "cell"); nc = e.groupby("cell").alevi.agg(["sum", "count"]); two = nc[(nc["sum"] > 0) & (nc["sum"] < nc["count"])]
print("  ilçe × nüfus çeyreği sabit etkisi      ", st(b, V, 0), f"(iki gruplu hücre {len(two)}, içlerindeki Alevi {int(two['sum'].sum())}; küme: ilçe)")
e["lg11"] = np.log(e.gec11.clip(lower=1)); f = e.dropna(subset=["gec11"]); b, V = feV(f, ["alevi"] + LL, "ly"); a0 = st(b, V, 0); b, V = feV(f, ["alevi", "lg11"] + LL, "ly")
print("  ölçü: 2011 geçerli oy — kontrolsüz", a0, "| + log(oy)", st(b, V, 0), pay(f))
print("\n=== 3. Fark köy büyüklüğüne göre değişiyor mu? ===")
e["lpc"] = e.log_pop - e[e.alevi == 1].log_pop.mean(); e["aXp"] = e.alevi * e.lpc
b, V = feV(e, ["alevi", "aXp", "lpc"] + LL, "ly"); print("  Alevi (Alevi ort. büyüklüğünde)", st(b, V, 0), "| nüfus iki kat → fark", f"{100*b[1]*math.log(2):+.2f} puan (p={pz(b[1], math.sqrt(V[1,1])):.3f})", pay(e))
t = pd.qcut(e["pop"], 3, labels=False); nm = ["küçük", "orta", "büyük"]
for j in range(3): e[f"t{j}"] = e.alevi * (t == j); e[f"u{j}"] = (t == j).astype(float)
b, V = feV(e, ["t0", "t1", "t2", "u1", "u2"] + LL, "ly"); print("  nüfus üçte birlikleri: " + " | ".join(f"{nm[j]} (medyan {e[t==j]['pop'].median():.0f}; Alevi={int(e[f't{j}'].sum())}): {100*b[j]:+.2f} ({100*math.sqrt(V[j,j]):.2f})" for j in range(3)))
print("\n=== 4. Diğer sonuçlar, nüfus kontrolüyle (kontrolsüz → + log nüfus) ===")
b, V = feV(e, ["alevi"] + LL, "pace"); a0 = st(b, V, 0, 1); b, V = feV(e, ["alevi", "log_pop"] + LL, "pace"); print("  pace sn/km:", a0, "→", st(b, V, 0, 1), pay(e))
e["shc"] = e.share - e[e.alevi == 1].share.mean(); e["aXsh"] = e.alevi * e.shc
b, V = feV(e, ["alevi", "aXsh", "shc"] + LL, "ly"); a0 = st(b, V, 1); b, V = feV(e, ["alevi", "aXsh", "shc", "log_pop"] + LL, "ly"); print("  spur payı doz-tepkisi (0→1, puan):", a0, "→", st(b, V, 1), pay(e))
x = e[e.k_il != "SIVAS"]; b, V = feV(x, ["alevi"] + LL, "ly"); a0 = st(b, V, 0); b, V = feV(x, ["alevi", "log_pop"] + LL, "ly"); print("  Sivas hariç:", a0, "→", st(b, V, 0), pay(x))
b, V = feV(e, ["alevi"] + SN, "duration_s"); a0 = st(b, V, 0, 1); b, V = feV(e, ["alevi", "log_pop"] + SN, "duration_s"); print("  saniye (SN) sn:", a0, "→", st(b, V, 0, 1), pay(e))
print("\n=== 5. Geçerli oy 2011 → 2023 ===")
g = d[(d.gec11 > 0) & (d.gec23 > 0)].copy(); g["dl"] = np.log(g.gec23 / g.gec11)
print(f"  2011 ve 2023 geçerli oyu olan {pay(g)}; medyan değişim Alevi {100*(np.exp(g[g.alevi==1].dl.median())-1):+.0f}%, kontrol {100*(np.exp(g[g.alevi==0].dl.median())-1):+.0f}%")
b, V = feV(g, ["alevi"], "dl"); print("  ilçe-içi Alevi − kontrol, log(2023/2011 geçerli oy), log puan x100:", st(b, V, 0))
g["lg11"] = np.log(g.gec11); b, V = feV(g, ["alevi", "lg11"], "dl"); print("  + 2011 büyüklüğü sabitken:", st(b, V, 0))
miss = d[d.log_pop.isna() & (d.alevi == 1)]; ok = d[d.log_pop.notna() & (d.alevi == 1)]
print(f"  nüfusu olmayan Alevi köyü {len(miss)}: il dağılımı (ilk 6) {miss.k_il.value_counts().head(6).to_dict()}; medyan rota km {miss.km.median():.1f} (nüfusu olan Alevi {ok.km.median():.1f})")
