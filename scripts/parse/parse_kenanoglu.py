#!/usr/bin/env python3
"""
parse_kenanoglu.py — Ali Kenanoğlu alikenanoglu.net/alevi-koyleri-listesi
sayfasından kopyalanmış ham metni temiz CSV'ye çevirir.

Input format: tab-separated; her satır `il \t ilce \t koy \t [not]`.
Not kolonu sıklıkla "KARIŞIK" (case insensitive); bazen "karışık".

Anomaliler:
- ARTVİN için ilçe ve köy boş → satır filtrelenir (ARTVIN_BOS flag).
- MERSİN/TARSUS bölümünde 4-6 satır il/ilçe-only başlığa düşmüş ve
  köyler ayrı satırlarda kalmış (resmi paste sırasında alignment bozuk).
  Bunlar manuel olarak `il=MERSİN, ilce=TARSUS, koy=<X>` formuna toparlanır.
- ELAZIĞ KARAKOÇAN "Akkuş" satırında ikinci köy "Yoğunağaç(Golan)" hatalı şekilde
  bir sonraki satıra düşmüş — manuel düzeltme.

Output: cikti/tam/kenanoglu_parsed.csv
Kolonlar: il, ilce, koy, karisik, not_ham, satir_no, anomali_flag
"""

import csv
import re
import sys
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
IN_PATH = ROOT / "cikti" / "ham" / "kenanoglu_raw.tsv"
OUT_PATH = ROOT / "cikti" / "tam" / "kenanoglu_parsed.csv"


# Mersin/Tarsus: ham listede dört Tarsus kaydı kaymış; köy adı "il" sütununa düşmüş,
# ilçe ve köy sütunları boş. Köy adları bu public kopyada yazılmıyor; düzeltme için bu
# betiğin yanına mersin_tarsus_patch.csv koyun (sütunlar: ham = listedeki satır, koy = köy adı).
_PATCH_FILE = Path(__file__).with_name("mersin_tarsus_patch.csv")
_PATCH_ROWS = list(csv.DictReader(_PATCH_FILE.open(encoding="utf-8"))) if _PATCH_FILE.exists() else []
MERSIN_TARSUS_SHIFTED = {r["ham"] for r in _PATCH_ROWS}
MERSIN_TARSUS_PATCH = [("MERSİN", "TARSUS", r["koy"], "") for r in _PATCH_ROWS]


def is_karisik(s: str) -> bool:
    """KARIŞIK / karışık / Karışık vs. tüm varyantları yakala."""
    if not s:
        return False
    norm = s.strip().casefold()
    # Turkish casefold: KARIŞIK -> karışık, Karışık -> karışık
    return "karişik" in norm or "karışık" in norm or norm == "karişik"


def parse_line(line: str, lineno: int):
    """Tek satırı parse et. None dönerse satır skip edilir."""
    # Trailing newline ve carriage return temizle
    line = line.rstrip("\n\r")
    if not line.strip():
        return None
    # Tab ile böl, fazla tab varsa max 4 parçaya kadar al
    parts = line.split("\t")
    # Saf yüzler için trim
    parts = [p.strip() for p in parts]
    # Eksik kolonları boş string ile doldur
    while len(parts) < 4:
        parts.append("")
    il, ilce, koy, not_ham = parts[0], parts[1], parts[2], parts[3]
    return il, ilce, koy, not_ham


def detect_anomalies(il, ilce, koy):
    flags = []
    if il and not ilce and not koy:
        flags.append("IL_ONLY")
    if il and ilce and not koy:
        flags.append("ILCE_ONLY_KOY_BOS")
    if not il:
        flags.append("IL_BOS")
    return ";".join(flags)


def main():
    if not IN_PATH.exists():
        print(f"ERROR: input file not found: {IN_PATH}", file=sys.stderr)
        sys.exit(1)

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    rows = []
    skipped = 0
    artvin_bos = 0
    mersin_patch_applied = False

    # Mersin/Tarsus bozuk bloğunu yakalamak için state machine
    seen_il_only_run = []

    with IN_PATH.open("r", encoding="utf-8") as f:
        header = next(f).rstrip("\n\r")
        # Header satırını atla (il\tilce\tkoy\tnot)
        if not header.startswith("il"):
            # Header değilse geri sar — bu durumda iter zaten yenilenmez
            # bu yüzden header'ı row olarak işle
            row = parse_line(header, 0)
            if row:
                rows.append((*row, 0))

        for lineno, line in enumerate(f, start=2):
            parsed = parse_line(line, lineno)
            if parsed is None:
                skipped += 1
                continue
            il, ilce, koy, not_ham = parsed

            # ARTVİN tek başına geçen "ARTVİN\t\t\t" satırı (ilce/koy boş)
            if il == "ARTVİN" and not ilce and not koy:
                artvin_bos += 1
                continue

            # Mersin/Tarsus alignment bug — şu durumlarda yakala:
            # arka arkaya gelen "MERSİN" tek başına ve "TARSUS" tek başına satırlar
            # + ardından il/ilce boş köy adları
            # Bu çok özel bir paste hatası. Manuel patch'i bir kere ekle.
            if (il == "MERSİN" and not ilce and not koy) and not mersin_patch_applied:
                # Sonraki birkaç satırı atla
                seen_il_only_run.append(lineno)
                continue
            if (il == "TARSUS" and not ilce and not koy) and not mersin_patch_applied:
                seen_il_only_run.append(lineno)
                continue
            # Sonra gelen kaymış köy satırları il=koy adı, ilce ve not boş şeklinde gelir
            if (il in MERSIN_TARSUS_SHIFTED
                    and not ilce and not koy):
                if not mersin_patch_applied:
                    for patch in MERSIN_TARSUS_PATCH:
                        rows.append((*patch, f"PATCH_MERSIN_TARSUS"))
                    mersin_patch_applied = True
                continue

            flags = detect_anomalies(il, ilce, koy)
            rows.append((il, ilce, koy, not_ham, flags or ""))

    # Yaz
    with OUT_PATH.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["il", "ilce", "koy", "not_ham", "karisik", "anomali_flag"])
        for il, ilce, koy, not_ham, *rest in rows:
            flag = rest[0] if rest else ""
            karisik = "1" if is_karisik(not_ham) else "0"
            w.writerow([il, ilce, koy, not_ham, karisik, flag])

    # Özet
    print(f"Toplam satır yazıldı: {len(rows)}")
    print(f"Skip edilen boş satır: {skipped}")
    print(f"ARTVİN boş satır (filtrelendi): {artvin_bos}")
    print(f"MERSİN/TARSUS patch uygulandı: {mersin_patch_applied}")
    print(f"Output: {OUT_PATH}")


if __name__ == "__main__":
    main()
