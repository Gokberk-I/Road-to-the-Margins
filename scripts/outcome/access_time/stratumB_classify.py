#!/usr/bin/env python3
"""Stratum B (büyükşehir) örneklem sınıflandırıcı — ESKİ-KÖY × GECE-IŞIĞI.

`pop<5000` vekilini İKİ tanımsal sinyalle değiştirir (hem treatment hem kontrol):

  1) former_koy  — yerleşim 6360-ÖNCESİ (ADNKS 2007–2012) büyükşehir KÖY
     sicilinde miydi? Tanımsal "eski köy" çerçevesi. Eşleşme tier'ları:
       exact   : (il, ilçe, isim) birebir
       il_name : (il, isim)  — 6360 ilçe sınırı değişmiş olabilir
       fuzzy   : il içinde rapidfuzz token_sort_ratio >= --fuzzy-min
     İsim normalizasyonu: Türkçe İ↔I fold + ek-strip (köyü/mahallesi/mah).

  2) urban_bright — VIIRS gece-ışığı ntl_mean > --ntl-thr → kentsel doku.
     Outcome geçerlilik kapısı: "şu an hâlâ kırsal mı görünüyor?"

classB (2×2):
  clean_former_village  eski köy + sönük    → TUT   [primary Stratum B]
  engulfed_village      eski köy + parlak   → ayrı/at (kentleşmeyle yutulmuş)
  urban_quarter         hep mahalle + parlak→ kapsam dışı (kentsel Alevi mahallesi)
  ambiguous_dark        hep mahalle + sönük → recover-aday (büyük olasılıkla
                                              isim-eşleşme kaçağı; karanlık=kırsal)

keep_B      = clean_former_village                       (muhafazakâr örneklem)
keep_B_incl = clean_former_village + ambiguous_dark      (kapsayıcı örneklem)

Treatment = treatment_villages_relaxed.csv  (stratum == B_metro, 961)
Kontrol   = build_allvillage_control.build_universe() metro altkümesi (~9575)
            (ADNKS-2024 mahalle, pop<5000, anti-join Kenanoğlu)

Çıktı: stratumB_treatment_classified.csv, stratumB_control_classified.csv,
       stratumB_sample_summary.md   — SIFIR Routes API (sadece sınıflandırma).

Çalıştır:  python3 stratumB_classify.py            (eşikler: fuzzy 85, ntl 5)
           python3 stratumB_classify.py --fuzzy-min 92 --ntl-thr 3
"""
from __future__ import annotations
import argparse
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd
from rapidfuzz import fuzz, process

import build_allvillage_control as bac  # build_universe(), BUYUKSEHIR

ADNKS_KOY = Path("../../../medas_data/merged/adnks_koy.csv")
NIGHTLIGHT = Path("../../../cikti/tam/koy_nightlight.csv")
TREAT = "treatment_villages_relaxed.csv"
REGISTRY_YEARS = list(range(2007, 2013))  # 2007..2012 — büyükşehir köyünün son yılı 2012


def norm(s) -> str:
    if s is None or (isinstance(s, float) and pd.isna(s)):
        return ""
    s = str(s).strip().upper()
    tr = {"İ": "I", "I": "I", "Ş": "S", "Ğ": "G", "Ü": "U", "Ö": "O", "Ç": "C"}
    s = "".join(tr.get(c, c) for c in s)
    s = "".join(c for c in unicodedata.normalize("NFKD", s) if not unicodedata.combining(c))
    return " ".join(s.split())


def stem(s: str) -> str:
    for suf in (" KOYU", " MAHALLESI", " MAH", " MH"):
        if s.endswith(suf):
            s = s[: -len(suf)]
    return s.strip()


# ---------------------------------------------------------------- registry
def load_registry():
    k = pd.read_csv(ADNKS_KOY, usecols=["il", "ilce", "birim", "birim_tipi", "yil"])
    k = k[k.yil.isin(REGISTRY_YEARS)].copy()
    k["ki"] = k.il.map(norm)
    k["kic"] = k.ilce.map(norm)
    k["kk"] = k.birim.map(norm)
    k = k[k.ki.isin(bac.BUYUKSEHIR)]
    exact = set(zip(k.ki, k.kic, k.kk))
    ilname = set(zip(k.ki, k.kk))
    by_il = {il: sorted({stem(x) for x in g.kk.unique()}) for il, g in k.groupby("ki")}
    return exact, ilname, by_il


def match_koy(il, ilce, name, exact, ilname, by_il, fuzzy_min):
    if (il, ilce, name) in exact:
        return True, "exact", 100.0
    if (il, name) in ilname:
        return True, "il_name", 100.0
    cands = by_il.get(il)
    if not cands:
        return False, "none", 0.0
    r = process.extractOne(stem(name), cands, scorer=fuzz.token_sort_ratio)
    if r and r[1] >= fuzzy_min:
        return True, "fuzzy", float(r[1])
    return False, "none", float(r[1]) if r else 0.0


# ---------------------------------------------------------------- nightlight
def load_nightlight():
    nl = pd.read_csv(NIGHTLIGHT, usecols=["il", "ilce", "koy", "ntl_mean"])
    nl["ki"] = nl.il.map(norm)
    nl["kic"] = nl.ilce.map(norm)
    nl["kk"] = nl.koy.map(norm)
    full = nl.groupby(["ki", "kic", "kk"]).ntl_mean.max().to_dict()
    loose = nl.groupby(["ki", "kk"]).ntl_mean.max().to_dict()
    return full, loose


def get_ntl(il, ilce, name, full, loose):
    v = full.get((il, ilce, name))
    if v is None:
        v = loose.get((il, name))
    return v


# ---------------------------------------------------------------- classify
def classify(df, reg, nl, fuzzy_min, ntl_thr):
    exact, ilname, by_il = reg
    full, loose = nl
    fk, tier, score, ntl = [], [], [], []
    for il, ilce, name in zip(df.ki, df.kic, df.kk):
        ok, tr, sc = match_koy(il, ilce, name, exact, ilname, by_il, fuzzy_min)
        fk.append(ok); tier.append(tr); score.append(sc)
        ntl.append(get_ntl(il, ilce, name, full, loose))
    df = df.copy()
    df["former_koy"] = fk
    df["match_tier"] = tier
    df["match_score"] = score
    df["ntl_mean"] = ntl
    df["ntl_missing"] = df.ntl_mean.isna()
    df["urban_bright"] = df.ntl_mean.gt(ntl_thr)  # NaN -> False

    def cls(r):
        if r.former_koy and not r.urban_bright:
            return "clean_former_village"
        if r.former_koy and r.urban_bright:
            return "engulfed_village"
        if (not r.former_koy) and r.urban_bright:
            return "urban_quarter"
        return "ambiguous_dark"

    df["classB"] = df.apply(cls, axis=1)
    df["keep_B"] = df.classB.eq("clean_former_village")
    df["keep_B_incl"] = df.classB.isin(["clean_former_village", "ambiguous_dark"])
    return df


# ---------------------------------------------------------------- loaders
def load_treatment():
    tv = pd.read_csv(TREAT, dtype=str)
    tv = tv[tv.stratum == "B_metro"].copy()
    tv["ki"] = tv.k_il.map(norm)
    tv["kic"] = tv.k_ilce.map(norm)
    tv["kk"] = tv.k_koy.map(norm)
    tv["unit_id"] = tv.koy_id
    tv["name_disp"] = tv.k_koy
    return tv


def load_control():
    U, _ = bac.build_universe()
    U = U[U.metro].copy()
    U["ki"] = U.k_il.map(norm)
    U["kic"] = U.k_ilce.map(norm)
    U["kk"] = U.ctrl_koy.map(norm)
    U["unit_id"] = U.ctrl_koy_id
    U["name_disp"] = U.ctrl_birim_disp
    return U


# ---------------------------------------------------------------- summary
def two_by_two(df):
    a = pd.crosstab(
        df.former_koy.map({True: "eski_KOY", False: "hep_mahalle"}),
        df.urban_bright.map({True: "parlak", False: "sonuk"}),
    )
    for c in ("parlak", "sonuk"):
        if c not in a:
            a[c] = 0
    for r in ("eski_KOY", "hep_mahalle"):
        if r not in a.index:
            a.loc[r] = 0
    return a.loc[["eski_KOY", "hep_mahalle"], ["parlak", "sonuk"]]


def block_md(name, df):
    n = len(df)
    tb = two_by_two(df)
    cov = 100 * (1 - df.ntl_missing.mean())
    keep = int(df.keep_B.sum())
    keepi = int(df.keep_B_incl.sum())
    L = [f"### {name}  (n={n})", ""]
    L.append(f"- nightlight kapsamı: {cov:.0f}%  | eski-köy eşleşme: "
             f"{100*df.former_koy.mean():.0f}%")
    L.append(f"- **keep_B (clean_former_village): {keep} ({100*keep/n:.0f}%)**  | "
             f"keep_B_incl (+ambiguous_dark): {keepi} ({100*keepi/n:.0f}%)")
    L.append("")
    L.append("| former_koy \\ ışık | parlak (kentsel) | sönük (kırsal) |")
    L.append("|---|---|---|")
    L.append(f"| **eski KÖY** | {tb.loc['eski_KOY','parlak']} engulfed → at | "
             f"{tb.loc['eski_KOY','sonuk']} **clean → TUT** |")
    L.append(f"| **hep mahalle** | {tb.loc['hep_mahalle','parlak']} urban_quarter → at | "
             f"{tb.loc['hep_mahalle','sonuk']} ambiguous_dark → recover |")
    L.append("")
    L.append("match_tier dağılımı (former_koy=True içinde): "
             + ", ".join(f"{k}={v}" for k, v in
                         df[df.former_koy].match_tier.value_counts().items()))
    L.append("")
    return "\n".join(L)


def fe_check(t, c, col):
    tk = set(zip(t[t[col]].ki, t[t[col]].kic))
    ck = set(zip(c[c[col]].ki, c[c[col]].kic))
    both = tk & ck
    return len(tk), len(ck), len(both)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fuzzy-min", type=float, default=85.0)
    ap.add_argument("--ntl-thr", type=float, default=5.0)
    args = ap.parse_args()

    print(">> registry + nightlight yükleniyor")
    reg = load_registry()
    nl = load_nightlight()

    print(">> treatment sınıflandırılıyor")
    t = classify(load_treatment(), reg, nl, args.fuzzy_min, args.ntl_thr)
    print(">> kontrol sınıflandırılıyor")
    c = classify(load_control(), reg, nl, args.fuzzy_min, args.ntl_thr)

    keep_t = ["unit_id", "k_il", "k_ilce", "name_disp", "former_koy", "match_tier",
              "match_score", "ntl_mean", "urban_bright", "ntl_missing", "classB",
              "keep_B", "keep_B_incl"]
    t[keep_t].to_csv("stratumB_treatment_classified.csv", index=False)
    c[keep_t + ["pop"]].to_csv("stratumB_control_classified.csv", index=False)

    # ilçe-FE kimliği: ≥1 keep treatment & ≥1 keep kontrolü olan ilçe
    ft = fe_check(t, c, "keep_B")
    fti = fe_check(t, c, "keep_B_incl")

    md = [f"# Stratum B örneklem — eski-köy × gece-ışığı sınıflandırması",
          "",
          f"Parametre: registry yıl=2007–2012 (büyükşehir köy), fuzzy_min="
          f"{args.fuzzy_min:g}, ntl_thr={args.ntl_thr:g}. SIFIR Routes API.",
          "", block_md("TREATMENT (Alevi, B_metro)", t),
          block_md("KONTROL (non-Alevi metro mahalle)", c),
          "### İlçe-FE kimliği (her iki sınıf da olan ilçe)",
          "",
          f"- keep_B (muhafazakâr): treatment-ilçe={ft[0]}, kontrol-ilçe={ft[1]}, "
          f"**çift-sınıflı ilçe={ft[2]}**",
          f"- keep_B_incl (kapsayıcı): treatment-ilçe={fti[0]}, kontrol-ilçe={fti[1]}, "
          f"**çift-sınıflı ilçe={fti[2]}**",
          ""]

    # il bazında survivor
    pt = t[t.keep_B].groupby("k_il").size().rename("treat_keep")
    pc = c[c.keep_B].groupby("k_il").size().rename("ctrl_keep")
    per = pd.concat([pt, pc], axis=1).fillna(0).astype(int).sort_values("treat_keep", ascending=False)
    md.append("### İl bazında temiz (keep_B) survivor")
    md.append("")
    md.append("| il | treat_keep | ctrl_keep |")
    md.append("|---|---|---|")
    for il, r in per.iterrows():
        md.append(f"| {il} | {r.treat_keep} | {r.ctrl_keep} |")
    md.append("")

    cov_c = 100 * (1 - c.ntl_missing.mean())
    md += [
        "### Bilinen sınır / sonraki adım",
        "",
        f"- **Treatment nightlight kapsamı %100** (her iki sinyal tam uygulandı).",
        f"- **Kontrol nightlight kapsamı yalnız %{cov_c:.0f}** — `koy_nightlight.csv`'in "
        "S3 kaynağı metro kontrollerin çoğunu kapsamıyor. Bu yüzden kontrol tarafında "
        "MEDAS eski-köy çerçevesi TAM, ama kentsel-ışık kapısı eksik: nightlight'ı olmayan "
        "kontrol 'sönük' varsayıldı (urban_bright=False). Yani kontrol keep_B bir ÜST sınır; "
        "parlak (engulfed/urban) kontroller henüz tam ayıklanmadı.",
        "- **Düzeltme (Routes fetch'inden ÖNCE, GEE işi):** metro kontrol koordinatlarına "
        "`scripts/scope/nightlight_gee.py` mantığıyla VIIRS çek → kontrol kentsel-kapısını "
        "treatment'la simetrik tamamla. Routes API DEĞİL; ucuz GEE.",
        "- MEDAS eşleşme exact+il_name+fuzzy ile %82 (treatment); fuzzy_min düşürülürse "
        "ambiguous_dark küçülür (re-threshold için match_score sütunu çıktıda).",
        "",
    ]

    Path("stratumB_sample_summary.md").write_text("\n".join(md), encoding="utf-8")

    # konsol özeti
    print("\n" + "=" * 60)
    print(f"TREATMENT: {len(t)}  keep_B={int(t.keep_B.sum())}  "
          f"keep_incl={int(t.keep_B_incl.sum())}")
    print(f"KONTROL  : {len(c)}  keep_B={int(c.keep_B.sum())}  "
          f"keep_incl={int(c.keep_B_incl.sum())}")
    print(f"Çift-sınıflı ilçe (keep_B): {ft[2]}  | (incl): {fti[2]}")
    print("Çıktı: stratumB_treatment_classified.csv, stratumB_control_classified.csv, "
          "stratumB_sample_summary.md")


if __name__ == "__main__":
    main()
