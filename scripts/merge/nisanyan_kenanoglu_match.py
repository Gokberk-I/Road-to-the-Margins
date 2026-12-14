#!/usr/bin/env python3
"""
nisanyan_kenanoglu_match.py — Nişanyan Alevi listesini Kenanoğlu listesiyle eşle.

İki bağımsız Alevi-köy kaynağının kesişimini bulur (ensemble'a giriş).
  Input:
    cikti/tam/nisanyan_alevi.csv        (3844 yerleşim, community.after=Alevi)
    cikti/tam/kenanoglu_normalized.csv  (~4416 benzersiz köy/mahalle)

Normalize: normalize_isim.py ile aynı Türkçe-doğru mantık (İ→i, I→ı) +
eşleşme için agresif temizlik (aksan KORUNUR, noktalama/suffix sıyrılır).

Eşleşme tier'ları (Nişanyan satırı perspektifinden, ilk eşleşen kazanır):
  A  — (il, ilçe, ad) exact
  B  — (il, ilçe) exact + ad fuzzy ≥ 90 (token_set_ratio)
  C  — (il, ad) exact, ilçe yok say  → 6360/Merkez/ilçe-yeniden-adlandırma
  D  — (il, eski_ad) exact  → Nişanyan eski adlarından biri Kenanoğlu adıyla eşleşir
  E  — (il, ad) fuzzy ≥ 88, FLAG'li (gözden geçir)
  MISS — eşleşme yok

Çıktı:
  cikti/tam/nisanyan_kenanoglu_eslesme.csv  (her Nişanyan satırı + eşleşen Kenanoğlu)
  Konsola özet: kesişim, sadece-Nişanyan, sadece-Kenanoğlu + tier dağılımı.

Kullanım:
    cd ~/Desktop/alevi-yol
    python3 scripts/merge/nisanyan_kenanoglu_match.py
"""

import csv
import re
import sys
import unicodedata
from collections import defaultdict
from pathlib import Path

from rapidfuzz import fuzz, process

ROOT = Path(__file__).resolve().parents[2]
NISANYAN_IN = ROOT / "cikti" / "tam" / "nisanyan_alevi.csv"
KENANOGLU_IN = ROOT / "cikti" / "tam" / "kenanoglu_normalized.csv"
OUT_PATH = ROOT / "cikti" / "tam" / "nisanyan_kenanoglu_eslesme.csv"

FUZZ_BILCE = 90   # tier B köy fuzzy eşiği (il+ilçe içinde)
FUZZ_E = 88       # tier E köy fuzzy eşiği (il içinde, flag'li)


def tr_lower(s: str) -> str:
    if not s:
        return ""
    return s.replace("İ", "i").replace("I", "ı").lower()


def norm(s: str) -> str:
    """Eşleşme normalize: tr-lower, NFKC, noktalama→boşluk, collapse. Aksan korunur."""
    if not s:
        return ""
    s = tr_lower(s.strip())
    s = unicodedata.normalize("NFKC", s)
    s = re.sub(r"[.,;:()\[\]\"'`/]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


_SUFFIXES = (" mahallesi", " mah", " köyü", " koyu", " beldesi",
             " kasabası", " mezrası", " çiftliği", " bucak merkezi")


def strip_suffix(s: str) -> str:
    s = norm(s)
    for suf in _SUFFIXES:
        if s.endswith(suf):
            s = s[: -len(suf)].rstrip()
    return s


def main() -> None:
    # ---- Kenanoğlu indeksi ----
    ken_rows = list(csv.DictReader(KENANOGLU_IN.open(encoding="utf-8")))
    # (il, ilçe) → {ad_norm: row}, ayrıca il → {ad_norm: row} ve il → [ad_norm,…]
    by_il_ilce: dict[tuple, dict[str, dict]] = defaultdict(dict)
    by_il: dict[str, dict[str, dict]] = defaultdict(dict)
    il_adlist: dict[str, list[str]] = defaultdict(list)
    for r in ken_rows:
        if r.get("is_duplicate") == "1":
            continue
        il = norm(r["il_norm"])
        ilce = norm(r["ilce_norm"])
        for ad in (strip_suffix(r["koy_norm"]), strip_suffix(r.get("koy_alt", ""))):
            if not ad:
                continue
            by_il_ilce[(il, ilce)].setdefault(ad, r)
            by_il[il].setdefault(ad, r)
    for il, d in by_il.items():
        il_adlist[il] = list(d.keys())

    matched_ken_keys: set[tuple] = set()   # eşleşen kenanoğlu (il,ilçe,köy_ham)

    def ken_key(r: dict) -> tuple:
        return (r["il_norm"], r["ilce_norm"], r["koy_norm"])

    # ---- Nişanyan satırlarını eşle ----
    nis_rows = list(csv.DictReader(NISANYAN_IN.open(encoding="utf-8")))
    out_rows = []
    stats = defaultdict(int)

    for r in nis_rows:
        il = norm(r["il"])
        ilce = norm(r["ilce"])
        ad = strip_suffix(r["modern_ad"])
        eski = [strip_suffix(x) for x in (r.get("eski_adlar") or "").split(";") if x.strip()]

        tier = "MISS"
        score = ""
        matched_on = ""
        km = None  # matched kenanoğlu row

        # A: il+ilçe+ad exact
        km = by_il_ilce.get((il, ilce), {}).get(ad)
        if km:
            tier, score, matched_on = "A", 100, "modern_ad"

        # B: il+ilçe exact + ad fuzzy
        if km is None and ad:
            pool = by_il_ilce.get((il, ilce))
            if pool:
                cand = process.extractOne(ad, pool.keys(), scorer=fuzz.token_set_ratio)
                if cand and cand[1] >= FUZZ_BILCE:
                    km = pool[cand[0]]
                    tier, score, matched_on = "B", int(cand[1]), f"modern_ad~{cand[0]}"

        # C: il+ad exact (ilçe yok say)
        if km is None and ad:
            km = by_il.get(il, {}).get(ad)
            if km:
                tier, score, matched_on = "C", 100, "modern_ad(il-only)"

        # D: il + eski_ad exact
        if km is None and eski:
            for e in eski:
                cand = by_il.get(il, {}).get(e)
                if cand:
                    km = cand
                    tier, score, matched_on = "D", 100, f"eski_ad={e}"
                    break

        # E: il+ad fuzzy (flag'li)
        if km is None and ad and il_adlist.get(il):
            cand = process.extractOne(ad, il_adlist[il], scorer=fuzz.token_set_ratio)
            if cand and cand[1] >= FUZZ_E:
                km = by_il[il][cand[0]]
                tier, score, matched_on = "E", int(cand[1]), f"modern_ad~{cand[0]}(il-only)"

        stats[tier] += 1
        if km is not None:
            matched_ken_keys.add(ken_key(km))

        out_rows.append({
            **r,
            "match_tier": tier,
            "match_score": score,
            "matched_on": matched_on,
            "ken_il": km["il_norm"] if km else "",
            "ken_ilce": km["ilce_norm"] if km else "",
            "ken_koy": km["koy_ham"] if km else "",
        })

    # ---- Çıktı ----
    cols = list(nis_rows[0].keys()) + ["match_tier", "match_score", "matched_on",
                                       "ken_il", "ken_ilce", "ken_koy"]
    with OUT_PATH.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(out_rows)

    # ---- Özet ----
    n_nis = len(nis_rows)
    n_hit = sum(stats[t] for t in ("A", "B", "C", "D", "E"))
    ken_unique = {ken_key(r) for r in ken_rows if r.get("is_duplicate") != "1"}
    n_ken = len(ken_unique)
    only_ken = n_ken - len(matched_ken_keys)

    print("=== NİŞANYAN ↔ KENANOĞLU EŞLEŞME ===")
    print(f"Nişanyan toplam      : {n_nis}")
    print(f"Kenanoğlu benzersiz  : {n_ken}")
    print(f"")
    print(f"Eşleşen Nişanyan     : {n_hit}  (%{100*n_hit/n_nis:.1f})")
    for t in ("A", "B", "C", "D", "E"):
        print(f"    tier {t}: {stats[t]}")
    print(f"Sadece Nişanyan(MISS): {stats['MISS']}  (%{100*stats['MISS']/n_nis:.1f})")
    print(f"")
    print(f"Kesişimde Kenanoğlu  : {len(matched_ken_keys)}  (%{100*len(matched_ken_keys)/n_ken:.1f})")
    print(f"Sadece Kenanoğlu     : {only_ken}  (%{100*only_ken/n_ken:.1f})")
    print(f"")
    print(f"Çıktı: {OUT_PATH}")


if __name__ == "__main__":
    main()
