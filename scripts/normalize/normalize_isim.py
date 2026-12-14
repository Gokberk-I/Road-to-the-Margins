#!/usr/bin/env python3
"""
normalize_isim.py — Kenanoğlu parsed CSV'sini normalize eder.

İşlemler:
1. Türkçe karakter-doğru lowercase (str.lower YANLIŞ — İ → i̇ yapar).
   Doğrusu: İ→i, I→ı, sonra .lower().
2. Trim + collapse whitespace.
3. Suffix temizliği: "Mah." "Mahallesi" "Köyü" "Beldesi" "Kasabası" sonu kırpılır,
   ham forma `koy_suffix` kolonunda saklanır.
4. Parantez içi alternatif ad → `koy_alt` kolonu.
5. İl alias düzeltmesi: ANTEP → GAZİANTEP, MARAŞ → KAHRAMANMARAŞ, Ş.URFA → ŞANLIURFA.
6. İlçe alias düzeltmesi: M.KEMALPAŞA → MUSTAFAKEMALPAŞA, Ş.KOÇHİSAR → ŞEREFLİKOÇHİSAR.
7. Slash ayrımları: "KEMER / GÖYNÜK" → ilçe=KEMER, koy_subdistrict=GÖYNÜK.

Çıktı: cikti/tam/kenanoglu_normalized.csv
Kolonlar: il_norm, ilce_norm, koy_norm, koy_alt, koy_suffix, il_ham, ilce_ham,
          koy_ham, karisik, anomali_flag, duplicate_in_group
"""

import csv
import re
import unicodedata
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
IN_PATH = ROOT / "cikti" / "tam" / "kenanoglu_parsed.csv"
OUT_PATH = ROOT / "cikti" / "tam" / "kenanoglu_normalized.csv"


def tr_lower(s: str) -> str:
    """Turkish-correct lowercase: İ→i, I→ı, then python .lower()."""
    if not s:
        return s
    return s.replace("İ", "i").replace("I", "ı").lower()


def tr_upper(s: str) -> str:
    """Turkish-correct uppercase for canonical keys: i→İ, ı→I, then python .upper()."""
    if not s:
        return s
    return s.replace("i", "İ").replace("ı", "I").upper()


# Suffix patterns (case insensitive, Turkish-aware)
SUFFIX_PATTERNS = [
    r"\s+mahallesi$",
    r"\s+mah\.?$",
    r"\s+köyü$",
    r"\s+koyu$",
    r"\s+beldesi$",
    r"\s+belde$",
    r"\s+kasabası$",
    r"\s+bucak\s+merkezi$",
    r"\s+mezrası$",
    r"\s+çiftliği$",
]


IL_ALIAS = {
    "ANTEP": "GAZİANTEP",
    "MARAŞ": "KAHRAMANMARAŞ",
    "Ş.URFA": "ŞANLIURFA",
    "AFYON": "AFYONKARAHİSAR",
}


ILCE_ALIAS = {
    "M.KEMALPAŞA": "MUSTAFAKEMALPAŞA",
    "Ş.KOÇHİSAR": "ŞEREFLİKOÇHİSAR",
    "K.EREĞLİ": "KARADENİZEREĞLİ",
    "MERKEZ": "MERKEZ",
    "Y.BEYOBA": "YUKARIBEYOBA",
}


def extract_alt(s: str):
    """(Köyadı) içindeki alternatif adı çıkar, ana adı geri ver."""
    m = re.search(r"^([^(]+?)\s*\(([^)]+)\)\s*$", s)
    if m:
        return m.group(1).strip(), m.group(2).strip()
    return s, ""


def split_subdistrict(ilce: str):
    """KEMER / GÖYNÜK veya KEPEZ/VARSAK gibi slash içeren ilçeleri ayır."""
    if "/" in ilce:
        parts = [p.strip() for p in ilce.split("/")]
        return parts[0], "/".join(parts[1:])
    return ilce, ""


def clean_suffix(s: str):
    """Suffix'i sıyır ve hangi suffix bulduysa onu döndür."""
    s_low = tr_lower(s)
    for pat in SUFFIX_PATTERNS:
        m = re.search(pat, s_low)
        if m:
            suffix = m.group(0).strip()
            # Original string'ten suffix'i sil (case-preserving)
            cut_idx = len(s) - (len(s_low) - m.start())
            return s[:cut_idx].rstrip(), suffix
    return s, ""


def normalize_token(s: str) -> str:
    """Boşluk normalize, trim, dönüştürülemeyen karakterleri temizle."""
    if not s:
        return ""
    s = s.strip()
    # NFC normalize
    s = unicodedata.normalize("NFC", s)
    # Çoklu boşlukları teke indir
    s = re.sub(r"\s+", " ", s)
    return s


def main():
    if not IN_PATH.exists():
        raise SystemExit(f"Input not found: {IN_PATH}")

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    rows_out = []
    with IN_PATH.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for r in reader:
            il_ham = r["il"]
            ilce_ham = r["ilce"]
            koy_ham = r["koy"]

            # İl normalize
            il_clean = normalize_token(il_ham).upper()  # ASCII upper yetmez, ama mevcut data zaten upper
            il_norm = IL_ALIAS.get(il_clean, il_clean)

            # İlçe normalize
            ilce_clean = normalize_token(ilce_ham)
            ilce_main, ilce_sub = split_subdistrict(ilce_clean)
            ilce_main_upper = tr_upper(ilce_main)
            ilce_norm = ILCE_ALIAS.get(ilce_main_upper, ilce_main_upper)

            # Köy normalize
            koy_clean = normalize_token(koy_ham)
            koy_main, koy_alt = extract_alt(koy_clean)
            koy_main, koy_suffix = clean_suffix(koy_main)
            koy_norm = tr_lower(normalize_token(koy_main))
            koy_alt = tr_lower(normalize_token(koy_alt)) if koy_alt else ""

            rows_out.append({
                "il_norm": il_norm,
                "ilce_norm": ilce_norm,
                "koy_norm": koy_norm,
                "koy_alt": koy_alt,
                "koy_suffix": koy_suffix,
                "ilce_subdistrict": ilce_sub,
                "il_ham": il_ham,
                "ilce_ham": ilce_ham,
                "koy_ham": koy_ham,
                "karisik": r["karisik"],
                "anomali_flag": r.get("anomali_flag", ""),
            })

    # Duplicate detection (il_norm, ilce_norm, koy_norm)
    key_counter = Counter((r["il_norm"], r["ilce_norm"], r["koy_norm"]) for r in rows_out)
    for r in rows_out:
        k = (r["il_norm"], r["ilce_norm"], r["koy_norm"])
        r["duplicate_count"] = key_counter[k]

    # De-dup: aynı il_norm/ilce_norm/koy_norm için ilk geçeni tut, sonrakileri DUPLICATE flag'le
    seen = set()
    for r in rows_out:
        k = (r["il_norm"], r["ilce_norm"], r["koy_norm"])
        if k in seen:
            r["is_duplicate"] = "1"
        else:
            r["is_duplicate"] = "0"
            seen.add(k)

    cols = ["il_norm", "ilce_norm", "koy_norm", "koy_alt", "koy_suffix",
            "ilce_subdistrict", "karisik", "duplicate_count", "is_duplicate",
            "anomali_flag", "il_ham", "ilce_ham", "koy_ham"]

    with OUT_PATH.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows_out)

    # Özet
    print(f"Toplam satır: {len(rows_out)}")
    print(f"Benzersiz köy kaydı (il_norm+ilce_norm+koy_norm): {len(seen)}")
    print(f"Duplicate flag'li satır: {sum(1 for r in rows_out if r['is_duplicate']=='1')}")
    print(f"Output: {OUT_PATH}")


if __name__ == "__main__":
    main()
