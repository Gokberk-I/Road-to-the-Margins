#!/usr/bin/env python3
"""
kenanoglu_nvi_eslestir.py — Kenanoğlu normalize listesini NVI'ye eşle.

Input:
  cikti/tam/kenanoglu_normalized.csv (4416 benzersiz alevi köy/mahalle)
  cikti/tam/nvi_mahalle_tum.csv (73,496 NVI kaydı)

Aşamalar:
  1) İl normalize (Kenanoğlu il_norm zaten standart, NVI il_adi de standart)
  2) İlçe match: il içinde ilçe_adi'na exact match
  3) Köy/mahalle match: (il, ilçe) içinde NVI adaylarına karşı:
     - Tier A — exact: koy_norm == NVI adı (adi VEYA koy_adi)
     - Tier B — case/aksan/whitespace temizlenmiş exact
     - Tier C — fuzzy match (token_set_ratio ≥ 90)
     - Tier D — fuzzy daha düşük eşik (≥ 80) FLAG'li
  4) Çoklu eşleşme tespit: aynı il/ilçe içinde aynı adda > 1 NVI kaydı?

Output: cikti/tam/kenanoglu_nvi_eslesme.csv
  Kolonlar: ...kenanoglu kolonları... + nvi_kimlikNo, nvi_il_id, nvi_ilce_id,
            nvi_ilce_adi, nvi_mahalle_adi, nvi_koy_adi, nvi_bilesen_adi,
            nvi_birim_tip, match_tier (A/B/C/D/MISS), match_score, multi_match
"""

import csv
import re
import sys
import unicodedata
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
KENANOGLU_IN = ROOT / "cikti" / "tam" / "kenanoglu_normalized.csv"
NVI_IN = ROOT / "cikti" / "tam" / "nvi_mahalle_tum.csv"
OUT_PATH = ROOT / "cikti" / "tam" / "kenanoglu_nvi_eslesme.csv"

# rapidfuzz varsa kullan, yoksa difflib (yavaş ama stdlib)
try:
    from rapidfuzz import fuzz
    HAS_RAPIDFUZZ = True
except ImportError:
    from difflib import SequenceMatcher
    HAS_RAPIDFUZZ = False


def tr_lower(s):
    if not s:
        return ""
    return s.replace("İ", "i").replace("I", "ı").lower()


def normalize_for_match(s):
    """Eşleşme için agresif normalize: trim, lowercase-tr, aksan-temizleme, noktalama."""
    if not s:
        return ""
    s = tr_lower(s.strip())
    # NFKD normalize → birleştir
    s = unicodedata.normalize("NFKC", s)
    # Noktalama temizle (ama Türkçe karakterleri koru)
    s = re.sub(r"[.,;:()\[\]\"'`/]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def strip_suffix(s):
    """NVI verisinde de aynı suffix'leri temizle (köyü, mahallesi, beldesi, mezrası)."""
    s = normalize_for_match(s)
    for suf in [" mahallesi", " mah", " köyü", " koyu", " beldesi",
                " kasabası", " mezrası", " çiftliği", " bucak merkezi"]:
        if s.endswith(suf):
            s = s[: -len(suf)].rstrip()
    return s


def similarity(a, b):
    if HAS_RAPIDFUZZ:
        return fuzz.token_set_ratio(a, b)
    return int(SequenceMatcher(None, a, b).ratio() * 100)


def main():
    # NVI verisini il/ilçe gruplarına göre indeksle
    print("NVI verisini indeksliyorum...", file=sys.stderr)
    # key: (il_norm, ilce_norm) → list of dict
    nvi_idx = defaultdict(list)
    with NVI_IN.open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            il_norm = r["il_adi"]
            ilce_norm = r["ilce_adi"]
            # NVI'de mahalle adı için en iyi aday seçimi
            # mahalle_adi (adi) varsa onu, yoksa koy_adi'ni kullan
            primary = r["mahalle_adi"] or r["koy_adi"]
            r["_primary_norm"] = strip_suffix(primary)
            r["_il_norm"] = il_norm
            r["_ilce_norm"] = ilce_norm
            nvi_idx[(il_norm, ilce_norm)].append(r)
    print(f"NVI: {sum(len(v) for v in nvi_idx.values())} kayıt, "
          f"{len(nvi_idx)} il/ilçe grubu", file=sys.stderr)

    # İlçe adlarını da indeksle (Kenanoğlu ilçe adı yanlış yazılmış olabilir)
    ilceler_per_il = defaultdict(set)
    for (il, ilce) in nvi_idx.keys():
        ilceler_per_il[il].add(ilce)

    print("Kenanoğlu eşleştirme başlıyor...", file=sys.stderr)
    out_rows = []
    stats = {"A": 0, "B": 0, "C": 0, "D": 0, "MISS": 0,
             "MULTI": 0, "ILCE_MISS": 0}

    with KENANOGLU_IN.open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            il = r["il_norm"]
            ilce = r["ilce_norm"]
            koy = r["koy_norm"]
            koy_target = strip_suffix(koy)

            # İlçe adı NVI'de var mı?
            if (il, ilce) not in nvi_idx:
                # Belki ilçe adı yanlış. İl içinde fuzzy ilçe match dene.
                ilce_candidates = ilceler_per_il.get(il, set())
                best_ilce = None
                best_ilce_score = 0
                for cand in ilce_candidates:
                    s = similarity(normalize_for_match(ilce),
                                   normalize_for_match(cand))
                    if s > best_ilce_score:
                        best_ilce_score = s
                        best_ilce = cand
                if best_ilce and best_ilce_score >= 85:
                    ilce = best_ilce  # fuzzy düzelttik
                else:
                    stats["ILCE_MISS"] += 1
                    out_rows.append({
                        **r,
                        "nvi_kimlikNo": "", "nvi_il_id": "", "nvi_ilce_id": "",
                        "nvi_ilce_adi": "", "nvi_mahalle_adi": "",
                        "nvi_koy_adi": "", "nvi_bilesen_adi": "",
                        "nvi_birim_tip": "", "match_tier": "ILCE_MISS",
                        "match_score": "", "multi_match": "0",
                    })
                    continue

            candidates = nvi_idx[(il, ilce)]

            # Tier A: exact
            exact_matches = [c for c in candidates if c["_primary_norm"] == koy_target]
            if exact_matches:
                tier = "A"
                score = 100
                chosen = exact_matches
            else:
                # Tier B: aksan-temizlik karşılaştırması (zaten _primary_norm'da var)
                # NB: A ile B fiili olarak aynı çünkü ikisi de strip_suffix kullanıyor.
                # Fuzzy aşamasına geçelim.
                # Tier C/D: fuzzy
                scored = []
                for c in candidates:
                    s = similarity(koy_target, c["_primary_norm"])
                    if s >= 80:
                        scored.append((s, c))
                if not scored:
                    tier = "MISS"
                    score = 0
                    chosen = []
                else:
                    scored.sort(key=lambda x: -x[0])
                    best_score = scored[0][0]
                    if best_score >= 95:
                        tier = "B"
                        chosen = [c for s, c in scored if s == best_score]
                    elif best_score >= 90:
                        tier = "C"
                        chosen = [c for s, c in scored if s == best_score]
                    else:
                        tier = "D"
                        chosen = [c for s, c in scored if s >= best_score - 2]
                    score = best_score

            stats[tier] = stats.get(tier, 0) + 1
            multi = "1" if len(chosen) > 1 else "0"
            if multi == "1":
                stats["MULTI"] += 1

            if chosen:
                # En iyi adayı seç (eğer çoklu varsa ilki ama multi=1 flag'i var)
                c = chosen[0]
                out_rows.append({
                    **r,
                    "nvi_kimlikNo": c["kimlikNo"],
                    "nvi_il_id": c["il_id"],
                    "nvi_ilce_id": c["ilce_id"],
                    "nvi_ilce_adi": c["ilce_adi"],
                    "nvi_mahalle_adi": c["mahalle_adi"],
                    "nvi_koy_adi": c["koy_adi"],
                    "nvi_bilesen_adi": c["bilesen_adi"],
                    "nvi_birim_tip": c["birim_tip"],
                    "match_tier": tier,
                    "match_score": str(score),
                    "multi_match": multi,
                })
            else:
                out_rows.append({
                    **r,
                    "nvi_kimlikNo": "", "nvi_il_id": "", "nvi_ilce_id": "",
                    "nvi_ilce_adi": "", "nvi_mahalle_adi": "",
                    "nvi_koy_adi": "", "nvi_bilesen_adi": "",
                    "nvi_birim_tip": "", "match_tier": tier,
                    "match_score": str(score), "multi_match": "0",
                })

    # Yaz
    cols = list(out_rows[0].keys())
    with OUT_PATH.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(out_rows)

    print(f"\n=== EŞLEŞME ÖZETİ ({len(out_rows)} kayıt) ===")
    for tier in ["A", "B", "C", "D", "MISS", "ILCE_MISS"]:
        c = stats.get(tier, 0)
        pct = 100 * c / len(out_rows) if out_rows else 0
        print(f"  {tier}: {c} ({pct:.1f}%)")
    print(f"  Çoklu eşleşme (multi_match=1): {stats['MULTI']}")
    print(f"\nÇıktı: {OUT_PATH}")
    print(f"rapidfuzz kullanıldı: {HAS_RAPIDFUZZ}")


if __name__ == "__main__":
    main()
