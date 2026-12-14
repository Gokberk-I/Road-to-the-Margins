# -*- coding: utf-8 -*-
"""
16a — Panelin TUM koylerini (teyitli Alevi + tum kontrol) 2011 ve 2023 milletvekili
secim sonuclarina koy duzeyinde esle.

Neden yeniden: vote/koy_vote_matched.csv eski kontrol evreninden kurulmus; mevcut
panelin kontrol koylerinin yalniz %15'ini kapsiyor ve WRatio>=90 bulanik esleme
"TASLIYAYLA -> YAYLA KOYU" gibi yanlis eslesmeler uretiyor.

Esleme kurali (muhafazakar):
  1) il+ilce icinde, bosluk/nokta/ek ('KOYU','MAH.' ...) atilmis ad TAM esit -> 'exact'
     (YSK tarafinda ayni anahtarla birden fazla birim varsa KOYU olani; yine coksa atla)
  2) yoksa ayni il icinde ad TEK ise -> 'il_unique' (ilce degismis koyler icin)
  3) yoksa il+ilce icinde fuzz.ratio >= 92, en iyi aday tek (ikinci < en iyi - 4),
     ad uzunlugu >= 5 -> 'fuzzy'
  Panel tarafinda ayni il+ilce'de ayni anahtara sahip iki koy varsa ikisi de eslesmez.
  Iki panel koyu ayni YSK birimine dusmusse ikisi de atilir.

Partiler: 2011 AKP, CHP, MHP, bagimsiz (aday adlariyla gelen satirlar; BDP blogu agirlikli);
          2023 AKP, CHP, MHP, YSP, IYI.
Kullanim: python3 -I 16a_koy_oy_esle.py <access_time_dir> <secim_dir> <out.csv>
"""
import sys, os, io, contextlib, unicodedata, re
import pandas as pd, numpy as np
from rapidfuzz import fuzz

AT, SEC, OUT = sys.argv[1], sys.argv[2], sys.argv[3]

TR = str.maketrans({"İ": "I", "I": "I", "Ş": "S", "Ğ": "G", "Ü": "U", "Ö": "O", "Ç": "C",
                    "ı": "I", "i": "I", "ş": "S", "ğ": "G", "ü": "U", "ö": "O", "ç": "C"})
SUF = ["MERKEZ MAHALLESI", "MAHALLESI", "MAH.", "MAH", "KOYU", "KOY", "BELDESI"]
def norm(s):
    s = str(s).strip().upper().translate(TR)
    s = "".join(c for c in unicodedata.normalize("NFKD", s) if not unicodedata.combining(c))
    return re.sub(r"\s+", " ", s)
def key(s):
    n = norm(s)
    for suf in SUF:
        if n.endswith(" " + suf) or n == suf:
            n = n[: -len(suf)].strip(); break
    return re.sub(r"[^A-Z0-9]", "", n)
def is_koy(s): return norm(s).endswith("KOYU")

def load(fname, parties):
    d = pd.read_csv(os.path.join(SEC, fname), low_memory=False,
                    usecols=["il", "ilce", "mahalle", "parti", "oy", "gecerli_oy_toplami"])
    d = d[d.mahalle.notna() & d.ilce.notna()]
    known = set(d.parti[d.parti.str.isupper() & ~d.parti.str.contains(" ")].unique()) | {"AK PARTİ", "YEŞİL SOL PARTİ", "İYİ PARTİ", "YENİDEN REFAH", "SAADET", "HAS PARTİ"}
    d["col"] = d.parti.map(parties)
    ind = ~d.parti.isin(known) & ~d.parti.str.contains("İTTİFAKI|PARTİ", regex=True)
    d.loc[ind & d.col.isna(), "col"] = "ind"
    g = d.groupby(["il", "ilce", "mahalle"])
    gec = g.gecerli_oy_toplami.max()
    p = d.dropna(subset=["col"]).pivot_table(index=["il", "ilce", "mahalle"], columns="col", values="oy", aggfunc="sum").reindex(gec.index).fillna(0)
    p = p.div(gec.replace(0, np.nan), axis=0) * 100
    p["gec"] = gec
    p = p.reset_index()
    p["nil"] = p.il.map(key); p["nilce"] = p.ilce.map(key); p["k"] = p.mahalle.map(key); p["koyu"] = p.mahalle.map(is_koy)
    return p

E11 = load("tum_iller_2011-milletvekilligi-genel-secimleri_uzun.csv.gz", {"AK PARTİ": "akp", "CHP": "chp", "MHP": "mhp"})
E23 = load("tum_iller_2023-milletvekilligi-genel-secimleri_uzun.csv.gz", {"AK PARTİ": "akp", "CHP": "chp", "MHP": "mhp", "YEŞİL SOL PARTİ": "ysp", "İYİ PARTİ": "iyi"})
if "ind" not in E23: E23["ind"] = np.nan

# --- panel names ---
sys.path.insert(0, AT); os.chdir(AT)
with contextlib.redirect_stdout(io.StringIO()):
    from alevi_ethnic_split import label
    el = label(pd.read_parquet("allvillage_stratumA_panel.parquet"))
el["koy_id"] = el.koy_id.astype(str)
tv = pd.read_csv("treatment_villages_relaxed.csv", dtype={"koy_id": str})[["koy_id", "k_koy"]].rename(columns={"k_koy": "name"})
cg = pd.concat([pd.read_csv(f, dtype={"ctrl_koy_id": str})[["ctrl_koy_id", "ctrl_koy"]] for f in ("control_uniq_stratumA.csv", "control_geocoded_stratumA.csv")]) \
       .rename(columns={"ctrl_koy_id": "koy_id", "ctrl_koy": "name"}).drop_duplicates("koy_id")
nm = pd.concat([tv, cg]).drop_duplicates("koy_id")
P = el[["koy_id", "k_il", "k_ilce", "alevi", "alevi_nomatch"]].merge(nm, on="koy_id", how="left")
P["nil"] = P.k_il.map(key); P["nilce"] = P.k_ilce.map(key); P["k"] = P.name.map(lambda x: key(x) if isinstance(x, str) else "")
dupP = P.duplicated(["nil", "nilce", "k"], keep=False) & (P.k != "")

def match(E, tag):
    byd = {kk: g for kk, g in E.groupby(["nil", "nilce"])}
    byil = {kk: g for kk, g in E.groupby("nil")}
    rows = []
    for r in P.itertuples():
        res = (None, "no_name" if not r.k else "unmatched", np.nan)
        if r.k and not dupP[r.Index]:
            cand = byd.get((r.nil, r.nilce))
            if cand is not None:
                ex = cand[cand.k == r.k]
                if len(ex) > 1: ex = ex[ex.koyu]
                if len(ex) == 1: res = (ex.index[0], "exact", 100.0)
            if res[0] is None:
                ci = byil.get(r.nil)
                if ci is not None:
                    ex = ci[ci.k == r.k]
                    if len(ex) > 1: ex = ex[ex.koyu]
                    if len(ex) == 1: res = (ex.index[0], "il_unique", 100.0)
            if res[0] is None and cand is not None and len(r.k) >= 5:
                sc = np.array([fuzz.ratio(r.k, c) for c in cand.k])
                o = np.argsort(-sc)
                if sc[o[0]] >= 92 and (len(sc) == 1 or sc[o[1]] < sc[o[0]] - 4):
                    res = (cand.index[o[0]], "fuzzy", float(sc[o[0]]))
        rows.append((r.koy_id,) + res)
    M = pd.DataFrame(rows, columns=["koy_id", "eidx", f"m{tag}", f"s{tag}"])
    # one-to-one: drop YSK units claimed by >1 panel village
    clash = M.eidx.notna() & M.duplicated("eidx", keep=False)
    M.loc[clash, f"m{tag}"] = "clash"; M.loc[clash, "eidx"] = np.nan
    cols = [c for c in ["akp", "chp", "mhp", "ysp", "iyi", "ind", "gec"] if c in E]
    V = E.loc[M.eidx.dropna().astype(int), cols].set_axis(M.index[M.eidx.notna()])
    V.columns = [f"{c}{tag}" for c in cols]
    return pd.concat([M.drop(columns="eidx"), V], axis=1)

M11 = match(E11, "11"); M23 = match(E23, "23")
out = P[["koy_id", "k_il", "k_ilce", "name", "alevi", "alevi_nomatch"]].merge(M11, on="koy_id").merge(M23, on="koy_id")
out.to_csv(OUT, index=False)
c = out[~((out.alevi == 1) & (out.alevi_nomatch == 1))]
for tag in ["11", "23"]:
    print(f"== {tag}: match methods by group (corroborated panel)")
    print(pd.crosstab(c[f"m{tag}"], c.alevi, margins=True).to_string())
print("valid votes 2011 median:", c.gec11.median(), "| share with gec11<30:", round((c.gec11 < 30).mean(), 3))
print("2011 CHP share median: Alevi", c[c.alevi == 1].chp11.median().round(1), "| control", c[c.alevi == 0].chp11.median().round(1))
print("corr chp11 vs chp23 (both matched):", round(c[["chp11", "chp23"]].corr().iloc[0, 1], 3), "| akp:", round(c[["akp11", "akp23"]].corr().iloc[0, 1], 3))
f = c[c.m11 == "fuzzy"].sample(min(20, (c.m11 == "fuzzy").sum()), random_state=3)
print("fuzzy 2011 examples:\n", f[["k_ilce", "name", "s11"]].to_string())
