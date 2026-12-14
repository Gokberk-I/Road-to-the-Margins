#!/usr/bin/env python3
"""ll10_dagiliklik_nvi.py — yerleşim dağınıklığı (Shankland rakip açıklaması) süre farkını açıklıyor mu? (2026-11-19)

Ölçü   : NVI adres kaydındaki köy bağlıları (cikti/tam/nvi_mahalle_tum.csv; birim_tip = MEZRA, DİĞER_4/5/6 = mevki, yayla evleri,
         küme evleri). Köy başına bağlı sayısı, mezra sayısı, bağlısı var (0/1). İdari kayıt; fiziksel yayılım ölçüsü değil.
Eşleme : panel (ll_ortak, N=7.733) ile NVI köyleri il|ilçe|köy adı üzerinden (İ↔I ve aksan temizliği); ilçede adı tek olan NVI köyleri.
         Eşleşme oranı çıktıda (Alevi ve kontrol ayrı).
Bölüm  : 1 Alevi köyleri bu ölçüyle daha dağınık mı; 2 süre farkı dağınıklık (ve nüfus) eklenince; 3 bağlısı/mezrası olmayan köylerde fark.
Tahmin : log-log (LL), ilçe FE, ilçe-kümeli CR1 SE, normal yaklaşım p; log sonuçlar x100. Bölüm 3 alt örneklem, betimsel.
Kullanım: PYTHONPATH=/tmp/pylib python3 ll10_dagiliklik_nvi.py <repo kökü>   (çıktı: ll10_cikti.txt)
"""
import sys, os, math, re, unicodedata
import numpy as np, pandas as pd
REPO = os.path.abspath(sys.argv[1]); HK = os.path.join(REPO, "analysis"); sys.path.insert(0, HK)
from ll_ortak import *
d = yukle(REPO)
TR = str.maketrans({"İ": "I", "ı": "I", "i": "I", "Ş": "S", "ş": "S", "Ğ": "G", "ğ": "G", "Ü": "U", "ü": "U", "Ö": "O", "ö": "O", "Ç": "C", "ç": "C", "Â": "A", "â": "A", "Î": "I", "î": "I", "Û": "U", "û": "U"})
def nz(s):
    s = unicodedata.normalize("NFKD", str(s).translate(TR).upper()); s = "".join(ch for ch in s if not unicodedata.combining(ch)); return re.sub(r"[^A-Z0-9]", "", s)
n = pd.read_csv(os.path.join(REPO, "cikti/tam/nvi_mahalle_tum.csv"), dtype=str)
for t in ["DİĞER_4", "DİĞER_5", "DİĞER_6", "MEZRA"]: print(t, "örnek:", n[n.birim_tip == t].bilesen_adi.head(4).tolist())
n = n[n.koy_adi.notna() & (n.koy_adi != "MERKEZ")].copy(); n["k"] = n.il_adi.map(nz) + "|" + n.ilce_adi.map(nz) + "|" + n.koy_adi.map(nz)
koy = n[n.birim_tip == "KÖY"].groupby("k").size().rename("n_koy")
cnt = n[n.birim_tip != "KÖY"].groupby(["k", "birim_tip"]).size().unstack(fill_value=0)
T = pd.concat([koy, cnt], axis=1).fillna(0); T = T[T.n_koy == 1]      # ilçe içinde adı tek olan köyler
print("NVI köy (adı ilçede tek):", len(T), "| sütunlar", list(T.columns))
print("panel name örnek:", d[["ilce_key", "name"]].head(3).values.tolist())
d["k"] = d.ilce_key.map(lambda s: "|".join(nz(p) for p in s.split("|"))) + "|" + d["name"].map(nz)
d["k2"] = d.k.str.replace(r"(KOYU|KOY|MAHALLESI|MAH)$", "", regex=True)
hit = d.k.isin(T.index); hit2 = d.k2.isin(T.index); print(f"eşleşme: ad doğrudan %{100*hit.mean():.1f}; ek temizliğiyle %{100*(hit|hit2).mean():.1f}; Alevi %{100*(hit|hit2)[d.alevi==1].mean():.1f} / kontrol %{100*(hit|hit2)[d.alevi==0].mean():.1f}")
d["kk"] = np.where(hit, d.k, np.where(hit2, d.k2, None)); dup = d.kk.notna() & d.kk.duplicated(keep=False); print("panelde aynı NVI köyüne düşen satır:", int(dup.sum()))
M = d[d.kk.notna() & ~dup].merge(T, left_on="kk", right_index=True).reset_index(drop=True)
for c in ["MEZRA", "DİĞER_4", "DİĞER_5", "DİĞER_6", "MAHALLE"]:
    if c not in M: M[c] = 0
M["n_mez"] = M["MEZRA"]; M["n_dig"] = M["DİĞER_4"] + M["DİĞER_5"] + M["DİĞER_6"] + M["MAHALLE"]; M["n_bag"] = M.n_mez + M.n_dig
M["l_mez"] = np.log1p(M.n_mez); M["l_dig"] = np.log1p(M.n_dig); M["l_bag"] = np.log1p(M.n_bag); M["v_bag"] = (M.n_bag > 0).astype(float); M["v_mez"] = (M.n_mez > 0).astype(float)
nn = lambda D: f"[N={len(D)}, A={int(D.alevi.sum())}, ilçe={D.ilce_key.nunique()}]"
print("eşleşen örneklem", nn(M))
print(f"  ham: bağlısı olan köy Alevi %{100*M[M.alevi==1].v_bag.mean():.0f} / kontrol %{100*M[M.alevi==0].v_bag.mean():.0f}; ort. bağlı sayısı {M[M.alevi==1].n_bag.mean():.2f} / {M[M.alevi==0].n_bag.mean():.2f}; mezrası olan %{100*M[M.alevi==1].v_mez.mean():.0f} / %{100*M[M.alevi==0].v_mez.mean():.0f}; ort. mezra {M[M.alevi==1].n_mez.mean():.2f} / {M[M.alevi==0].n_mez.mean():.2f}")
print("\n=== 1. Alevi köyleri bu ölçüyle daha dağınık mı? (ilçe FE + LL) ===")
for lbl, y, k, u in [("bağlısı var (puan)", "v_bag", 100, " puan"), ("bağlı sayısı", "n_bag", 1, ""), ("mezrası var (puan)", "v_mez", 100, " puan"), ("mezra sayısı", "n_mez", 1, ""), ("log(1+bağlı)", "l_bag", 1, "")]:
    b, V = feV(M, ["alevi"] + LL, y); print(f"  {lbl:22s}: {yaz(b, V, k=k, birim=u)}")
print("\n=== 2. Süre farkı: dağınıklık eklenince (log-log, ilçe FE) ===")
b, V = feV(M, ["alevi"] + LL, "ly"); a0 = b[0]; print(f"  taban (eşleşen örneklem)              : Alevi {yaz(b, V)} {nn(M)}")
for lbl, ex in [("+ log(1+bağlı sayısı)", ["l_bag"]), ("+ log(1+mezra) + log(1+diğer bağlı)", ["l_mez", "l_dig"]), ("+ bağlısı var (0/1)", ["v_bag"])]:
    b, V = feV(M, ["alevi"] + ex + LL, "ly"); print(f"  {lbl:38s}: Alevi {yaz(b, V)} | değişim %{100*(1-b[0]/a0):+.0f} | " + " ; ".join(f"{e} {yaz(b, V, 1+i)}" for i, e in enumerate(ex)))
P = M[M.log_pop.notna()]; b, V = feV(P, ["alevi"] + LL, "ly"); p0 = b[0]; print(f"  nüfusu olan taban                     : Alevi {yaz(b, V)} {nn(P)}")
b, V = feV(P, ["alevi", "log_pop"] + LL, "ly"); print(f"  + log nüfus                           : Alevi {yaz(b, V)} | değişim %{100*(1-b[0]/p0):+.0f}")
b, V = feV(P, ["alevi", "log_pop", "l_mez", "l_dig"] + LL, "ly"); print(f"  + log nüfus + mezra + diğer bağlı     : Alevi {yaz(b, V)} | değişim %{100*(1-b[0]/p0):+.0f} | log nüfus {yaz(b, V, 1)} ; mezra {yaz(b, V, 2)} ; diğer {yaz(b, V, 3)}")
P = P.assign(lppn=P.log_pop - np.log1p(P.n_bag)); b, V = feV(P, ["alevi", "log_pop", "lppn"] + LL, "ly"); print(f"  + log nüfus + log(nüfus / (1+bağlı))  : Alevi {yaz(b, V)} | çekirdek başına nüfus {yaz(b, V, 2)}")
print("\n=== 3. Bağlısı olmayan (tek çekirdekli) köylerde Alevi farkı ===")
for lbl, D in [("bağlısı yok", M[M.n_bag == 0]), ("bağlısı var", M[M.n_bag > 0]), ("mezrası yok", M[M.n_mez == 0]), ("mezrası var", M[M.n_mez > 0])]:
    b, V = feV(D, ["alevi"] + LL, "ly"); print(f"  {lbl:12s} {nn(D)}: Alevi {yaz(b, V)}")
