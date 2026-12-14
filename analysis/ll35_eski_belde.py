"""ll35 — 6360/5747 ile köye dönen eski beldeler: kukla kontrol ve dışlama. Eski belde = 2007-2012 ADNKS belediye listesinde
belde (ilçe merkezi değil) olup 2025 listesinde olmayan birim; ad + il + ilçe ile panele eşlenir.
Kullanım: LL_ORNEKLEM=A PYTHONPATH=/tmp/pylib python3 ll35_eski_belde.py <repo> > A/ll35_eski_belde_A.txt"""
import sys, os, re, unicodedata
import numpy as np, pandas as pd
REPO = os.path.abspath(sys.argv[1]); sys.path.insert(0, os.path.join(REPO, "analysis"))
from ll_ortak import *
TR = str.maketrans({"İ": "I", "ı": "I", "i": "I", "Ş": "S", "ş": "S", "Ğ": "G", "ğ": "G", "Ü": "U", "ü": "U", "Ö": "O", "ö": "O", "Ç": "C", "ç": "C", "Â": "A", "â": "A", "Î": "I", "î": "I", "Û": "U", "û": "U"})
def nz(x):
    if not isinstance(x, str): return ""
    x = unicodedata.normalize("NFKD", x.translate(TR).upper()); x = "".join(c for c in x if not unicodedata.combining(c))
    x = re.sub(r"\b(BEL\.?|BELEDIYESI|KOYU|KOY|MAHALLESI|MAH\.?)\b", " ", x); return re.sub(r"[^A-Z0-9]", "", x)
d = yukle(REPO); d["il"] = d.ilce_key.str.split("|").str[0]
B = pd.read_csv(os.path.join(REPO, "medas_data/merged/adnks_belediye.csv")); B = B[B.birim.str.endswith("Bel.", na=False)]
B["k"] = B.il.map(nz) + "|" + B.ilce.map(nz) + "|" + B.birim.map(nz); merkez = B.birim.map(nz) == B.ilce.map(nz)
once = set(B[(B.yil <= 2012) & ~merkez].k); simdi = set(B[B.yil == 2025].k); eski = once - simdi
d["k"] = d.k_il.map(nz) + "|" + d.k_ilce.map(nz) + "|" + d.name.map(nz); d["belde"] = d.k.isin(eski).astype(float)
print(f"eski belde (2007-12'de belde, 2025'te yok): {len(eski)} | panelde eşlenen {int(d.belde.sum())} köy (Alevi {int(d[d.belde==1].alevi.sum())}, diğer {int(d[(d.belde==1)&(d.alevi==0)].shape[0])})")
print(f"  ilçe içi eski belde payı farkı (Alevi - diğer): ", end=""); b, V = feV(d, ["alevi"], "belde"); print(f"{100*b[0]:+.2f} puan (SE {100*np.sqrt(V[0,0]):.2f})")
R = pd.read_csv(os.path.join(REPO, "cikti/tam/koy_asfalt_rota_4il.csv"), dtype={"koy_id": str})[["koy_id", "pct5_100"]]; d = d.merge(R, on="koy_id", how="left"); d["y_t"] = 100 * d.ly
def n(D): return f"[N={len(D)}, Alevi={int(D.alevi.sum())}, ilçe={D.ilce_key.nunique()}]"
def s(b, V, i=0): se = float(np.sqrt(V[i, i])); return f"{b[i]:+.2f} (SE {se:.2f}, p={pz(b[i], se):.3f})"
for lab, y, D in [("süre (log x100)", "y_t", d), ("asfalt en yakın 5 km", "pct5_100", d.dropna(subset=["pct5_100"]))]:
    b0, V0 = feV(D, ["alevi"] + LL, y); b1, V1 = feV(D, ["alevi", "belde"] + LL, y); E = D[D.belde == 0]; b2, V2 = feV(E, ["alevi"] + LL, y)
    print(f"  {lab}: taban {n(D)} {s(b0, V0)} | + eski belde kuklası {s(b1, V1)} (kukla {s(b1, V1, 1)}) | eski beldeler hariç {n(E)} {s(b2, V2)}")
