#!/usr/bin/env python3
"""ll18_osrm_hiz_ayristirma.py — OSRM süre farkı rotanın hangi hız diliminden geliyor (2026-11-19)
Girdi: cikti/ham/osrm_hiz/osrm_hiz.jsonl (ll17; OSRM demo sunucusu, annotations=speed,distance,duration). Her köy için rota km'si,
toplam süre, parça sürelerinin toplamı ve atanmış hıza (km/sa, tam sayı) göre km ve saniye.
OSRM hızı OSM yol etiketlerinden atar (car profili: sınıf varsayılanı, maxspeed ve yüzey etiketleri). Dilimler atanmış hıza göre:
  <=30 (unclassified/residential, varsayılan 25) | 31-47 (tertiary 40) | 48-60 (secondary 55) | 61-78 (primary 65, maxspeed 90) | >=79 (trunk/otoyol)
Sorular: (1) rota km'sinin dilimlere dağılımında Alevi farkı; (2) OSRM sn/km farkının bileşimi: dilim payı farkı x dilimin ortalama
temposu (bileşim) + dilim içi tempo farkı + kavşak/dönüş cezası.
Kontroller: EX = kuş uçuşu mesafe (log, kare) + site arazisi; LLO = OSRM'nin kendi rota geometrisi + site; LL = Google rota geometrisi + site.
Hepsi ilçe FE, ilçe kümeli SE. Kullanım: LL_ORNEKLEM=A PYTHONPATH=/tmp/pylib python3 ll18_osrm_hiz_ayristirma.py <repo kökü> > A/ll18_osrm_hiz_A.txt
"""
import sys, os, json, math
import numpy as np, pandas as pd
REPO = os.path.abspath(sys.argv[1]); HK = os.path.join(REPO, "analysis"); sys.path.insert(0, HK); AT = os.path.join(REPO, "scripts/outcome/access_time")
from ll_ortak import *
d = yukle(REPO); n = lambda D: f"[N={len(D)}, Alevi={int(D.alevi.sum())}, ilçe={D.ilce_key.nunique()}]"
DIL = [("<=30", 0, 30), ("31-47", 31, 47), ("48-60", 48, 60), ("61-78", 61, 78), (">=79", 79, 999)]
rows, hist_km = {}, {}
for ln_ in open(os.path.join(REPO, "cikti/ham/osrm_hiz/osrm_hiz.jsonl")):
    try: r = json.loads(ln_)
    except Exception: continue
    if not r.get("km") or not r.get("hiz_km"): continue
    o = dict(koy_id=str(r["koy_id"]), km_r=r["km"], sure_r=r["sure_s"], parca_r=r["parca_sure_s"])
    for lb, lo, hi in DIL:
        o["km_" + lb] = sum(v for k, v in r["hiz_km"].items() if lo <= int(k) <= hi); o["sn_" + lb] = sum(v for k, v in r["hiz_sn"].items() if lo <= int(k) <= hi)
    for k, v in r["hiz_km"].items(): hist_km[int(k)] = hist_km.get(int(k), 0) + v
    rows[o["koy_id"]] = o
R = pd.DataFrame(rows.values()); print(f"jsonl: {len(R)} köy (tekil)"); tot = sum(hist_km.values())
print("atanmış hıza göre toplam km payı, dilim sınırları çevresi:", {k: f"%{100*v/tot:.1f}" for k, v in sorted(hist_km.items()) if 100 * v / tot >= 0.5})
o = pd.read_parquet(os.path.join(AT, "osrm/osrm_headtohead_panel.parquet")); o["koy_id"] = o.koy_id.astype(str)
Y = d.merge(R, on="koy_id").merge(o[["koy_id", "dur_o", "km_o", "circ_o", "turn_o", "sharp_o"]].drop_duplicates("koy_id"), on="koy_id"); print("A örneklemi ile eşleşen:", n(Y), "| örneklem", len(d))
Y["lgc2"] = Y.lgc ** 2; Y["lkmo"] = np.log(Y.km_o); Y["lkmo2"] = Y.lkmo ** 2; Y["lcirco"] = np.log(Y.circ_o.clip(lower=1)); Y["lkr"] = np.log(Y.km_r); Y["lkr2"] = Y.lkr ** 2
EX = ["lgc", "lgc2"] + SITE; LLO = ["lkmo", "lkmo2", "lcirco", "gain_pk", "max_grade_pct", "turn_o", "sharp_o"] + SITE; SPEC = [("EX", EX), ("LLO", LLO), ("LL", LL)]
print(f"yeniden çekim ile Haziran çekimi: km r={Y.km_r.corr(Y.km_o):.4f}, süre r={Y.sure_r.corr(Y.dur_o):.4f}; medyan süre oranı {np.median(Y.sure_r / Y.dur_o):.3f}")
Y["ls"] = np.log(Y.sure_r); Y["lso"] = np.log(Y.dur_o); Y["lp"] = np.log(Y.sure_r / Y.km_r); Y["pace"] = Y.sure_r / Y.km_r; Y["pace_parca"] = Y.parca_r / Y.km_r; Y["pace_kavsak"] = (Y.sure_r - Y.parca_r) / Y.km_r
print("\n=== 0. OSRM farkı yeniden çekimde ===")
for l, y in [("log süre, yeniden çekim", "ls"), ("log süre, Haziran", "lso")]:
    b, V = feV(Y, ["alevi"] + LLO, y); print(f"  {l} | LLO: {yaz(b, V)}")
b, V = feV(Y, ["alevi"] + EX, "lp"); print(f"  log sn/km, yeniden çekim | EX: {yaz(b, V)}   [makale Tablo 4: +2.63 (0.93)]")
print("\n=== 1. rota km'sinin hız dilimlerine dağılımı (pay, yüzde puan) ===")
for lb, _, _ in DIL: Y["pay_" + lb] = 100 * Y["km_" + lb] / Y.km_r; Y["tempo_" + lb] = Y["sn_" + lb] / Y["km_" + lb].where(Y["km_" + lb] > 0.05)
print(f"  {'dilim':7s} {'Alevi':>7s} {'diğer':>7s} | " + " | ".join(f"Alevi farkı, {s}" for s, _ in SPEC))
for lb, _, _ in DIL:
    c = [yaz(*feV(Y, ["alevi"] + sp, "pay_" + lb), k=1, birim="") for _, sp in SPEC]; print(f"  {lb:7s} {Y[Y.alevi==1]['pay_'+lb].mean():7.1f} {Y[Y.alevi==0]['pay_'+lb].mean():7.1f} | " + " | ".join(c))
print("\n=== 2. OSRM sn/km farkının ayrıştırması (düzey, sn/km) ===")
pbar = {lb: Y["sn_" + lb].sum() / Y["km_" + lb].sum() for lb, _, _ in DIL}; print("  dilimlerin havuz temposu (sn/km):", {k: round(v, 1) for k, v in pbar.items()}, "| karşılık gelen hız km/sa:", {k: round(3600 / v, 1) for k, v in pbar.items()})
Y["bilesim"] = sum(Y["pay_" + lb] / 100 * pbar[lb] for lb, _, _ in DIL); Y["dilim_ici"] = Y.pace_parca - Y.bilesim
for lb, _, _ in DIL: Y["kat_" + lb] = Y["pay_" + lb] / 100 * pbar[lb]
print(f"  ortalama tempo sn/km: Alevi {Y[Y.alevi==1].pace.mean():.1f}, diğer {Y[Y.alevi==0].pace.mean():.1f}")
for s, sp in SPEC:
    print(f"  --- kontrol: {s}")
    bt, Vt = feV(Y, ["alevi"] + sp, "pace"); T = bt[0]
    for l, y in [("toplam sn/km", "pace"), ("  parça süreleri (hız ataması)", "pace_parca"), ("    bileşim: dilim payları x havuz temposu", "bilesim"), ("    dilim içi tempo", "dilim_ici"), ("  kavşak/dönüş cezası", "pace_kavsak")]:
        b, V = feV(Y, ["alevi"] + sp, y); print(f"    {l:44s} {yaz(b, V, k=1, birim=' sn/km')} | toplamın %{100*b[0]/T:.0f}'i")
    print("    bileşimin dilimlere dağılımı (pay farkı x havuz temposu, sn/km): " + ", ".join(f"{lb}: {feV(Y, ['alevi'] + sp, 'kat_' + lb)[0][0]:+.2f}" for lb, _, _ in DIL))
print("\n=== 3. dilim içi tempo: aynı dilimde Alevi rotaları daha mı yavaş atanmış (sn/km; dilimde >50 m yolu olan köyler) ===")
for lb, _, _ in DIL:
    Q = Y.dropna(subset=["tempo_" + lb]); b, V = feV(Q, ["alevi"] + EX, "tempo_" + lb); print(f"  {lb:7s} {n(Q)}: {yaz(b, V, k=1, birim=' sn/km')} | ort. {Q['tempo_'+lb].mean():.1f}")
print("\n=== 4. en yavaş dilimdeki km (düzey) ===")
for lb in ["<=30", "31-47"]:
    for s, sp in SPEC: b, V = feV(Y, ["alevi"] + sp, "km_" + lb); print(f"  {lb} km | {s}: {yaz(b, V, k=1, birim=' km')} | ort. Alevi {Y[Y.alevi==1]['km_'+lb].mean():.2f}, diğer {Y[Y.alevi==0]['km_'+lb].mean():.2f}")
print("\n=== 5. Google farkı yol sınıfı bileşiminden mi geliyor (log süre x100, Google; kontrol LL + ilçe FE) ===")
PAY = ["pay_" + lb for lb, _, _ in DIL[1:]]   # <=30 referans
Y["lpo"] = np.log(Y.sure_r / Y.km_r); Y["fark_go"] = Y.ly - Y.ls
for l, ek in [("LL (ana spesifikasyon)", []), ("+ OSRM hız dilimi payları (4)", PAY), ("+ log OSRM sn/km", ["lpo"]), ("+ paylar + log OSRM sn/km", PAY + ["lpo"]), ("+ bağlantı yolu payı (share)", ["share"])]:
    Q = Y.dropna(subset=ek); b, V = feV(Q, ["alevi"] + ek + LL, "ly"); print(f"  {l:34s} {n(Q)}: {yaz(b, V)}")
b, V = feV(Y, ["alevi"] + LL, "fark_go"); print(f"  log Google - log OSRM süresi ~ Alevi + LL: {yaz(b, V)}")
b, V = feV(Y, ["alevi"] + EX, "fark_go"); print(f"  log Google - log OSRM süresi ~ Alevi + EX: {yaz(b, V)}")
print("  Google sn/km (düzey) ~ Alevi + EX, sonra + paylar:")
Y["gpace"] = Y.duration_s / Y.km
b, V = feV(Y, ["alevi"] + EX, "gpace"); print(f"    EX: {yaz(b, V, k=1, birim=' sn/km')}"); b, V = feV(Y, ["alevi"] + PAY + EX, "gpace"); print(f"    EX + paylar: {yaz(b, V, k=1, birim=' sn/km')}")
print("\n=== 6. bileşim farkı konumdan mı: bağlantı yolu payı ve hızlı yol payı (EX kontrolleri) ===")
for l, y, k in [("bağlantı yolu payı (share, 0-1) x100", "share", 100), ("hızlı yol (>=79) payı, puan", "pay_>=79", 1), ("hızlı yol km", "km_>=79", 1), ("hızlı yolu hiç kullanmayan köy (%)", "hizsiz", 1)]:
    if y == "hizsiz": Y[y] = 100.0 * (Y["km_>=79"] < 0.05)
    Q = Y.dropna(subset=[y]); b, V = feV(Q, ["alevi"] + EX, y); print(f"  {l:38s}: {yaz(b, V, k=k, birim='')} | ort. Alevi {k*Q[Q.alevi==1][y].mean():.1f}, diğer {k*Q[Q.alevi==0][y].mean():.1f}")
print("  hızlı yolu kullanan / kullanmayan köylerde Google farkı (LL):")
for t, Q in [("kullanan", Y[Y["km_>=79"] >= 0.05]), ("kullanmayan", Y[Y["km_>=79"] < 0.05])]:
    b, V = feV(Q, ["alevi"] + LL, "ly"); b2, V2 = feV(Q, ["alevi"] + LLO, "ls"); print(f"    {t:12s} {n(Q)}: Google {yaz(b, V)} | OSRM {yaz(b2, V2)}")
print("\n=== 7. Tablo 2 için: sınıf bileşimi tutulmuş sütun ve sağlamlık ===")
def r2w(D, cols, y):
    g = D.groupby("ilce_key"); yy = (D[y] - g[y].transform("mean")).values; X = np.column_stack([(D[c] - g[c].transform("mean")).values for c in cols]); b = np.linalg.lstsq(X, yy, rcond=None)[0]; return 1 - ((yy - X @ b) ** 2).sum() / (yy ** 2).sum()
b, V = feV(Y, ["alevi"] + PAY + LL, "ly"); print(f"  Google, LL + OSRM dilim payları {n(Y)}: {yaz(b, V)} | ilçe içi R² {r2w(Y, ['alevi'] + PAY + LL, 'ly'):.3f} (LL tek başına {r2w(Y, ['alevi'] + LL, 'ly'):.3f})")
Y["uyum"] = np.abs(np.log(Y.km_r / Y.km)); print(f"  OSRM ve Google rota uzunluğu: |log oran| medyan {Y.uyum.median():.3f}; <=0.02 olan köy %{100*(Y.uyum<=.02).mean():.0f}, <=0.05 %{100*(Y.uyum<=.05).mean():.0f}")
for e in [0.05, 0.02]:
    Q = Y[Y.uyum <= e]; b, V = feV(Q, ["alevi"] + LL, "ly"); b2, V2 = feV(Q, ["alevi"] + PAY + LL, "ly"); print(f"  iki rota uzunluğu %{int(100*e)} içinde uyuşan köyler {n(Q)}: LL {yaz(b, V)} | + paylar {yaz(b2, V2)}")
Y["share_main"] = Y.spur_km_main / (Y.spur_km_main + Y.trunk_km_main).clip(lower=1e-6)
for l, ek in [("+ Google rotasında bağlantı payı (share)", ["share"]), ("+ share + share_main", ["share", "share_main"]), ("+ share + share_main + OSRM payları", ["share", "share_main"] + PAY)]:
    Q = Y.dropna(subset=ek); b, V = feV(Q, ["alevi"] + ek + LL, "ly"); print(f"  {l:42s} {n(Q)}: {yaz(b, V)}")
print("  payların kendi katsayıları (LL + paylar; log süre x100, pay puanı başına; referans <=30):"); b, V = feV(Y, ["alevi"] + PAY + LL, "ly")
print("   ", ", ".join(f"{c[4:]}: {100*b[i+1]:+.3f} (SE {100*math.sqrt(V[i+1,i+1]):.3f})" for i, c in enumerate(PAY)))
print("\n=== 8. bağlantı payı üçte birlikleri, sınıf bileşimi tutulmuş ve tutulmamış (ll1c ile aynı kurgu) ===")
q = pd.qcut(Y.share, 3, labels=False)
for j in range(3): Y[f"q{j}"] = ((q == j) & (Y.alevi == 1)).astype(float); Y[f"t{j}"] = (q == j).astype(float)
for l, ek in [("LL", []), ("LL + OSRM dilim payları", PAY)]:
    b, V = feV(Y, ["q0", "q1", "q2", "t1", "t2"] + ek + LL, "ly"); c = b[2] - b[0]; s = math.sqrt(V[2, 2] + V[0, 0] - 2 * V[0, 2])
    print(f"  {l:26s}: " + " | ".join(f"{nm} (pay %{100*Y[q==j].share.mean():.0f}): {100*b[j]:+.2f} ({100*math.sqrt(V[j,j]):.2f})" for j, nm in enumerate(["düşük", "orta", "yüksek"])) + f" | yüksek-düşük {100*c:+.2f} (SE {100*s:.2f}, p={pz(c, s):.3f})")
