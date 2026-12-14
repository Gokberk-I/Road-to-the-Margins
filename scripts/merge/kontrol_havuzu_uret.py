#!/usr/bin/env python3
"""
kontrol_havuzu_uret.py — Within-district matching için Sünni/kontrol köy havuzunu üret.

Filtreler:
  - İlçe seviyesi: ≥5 Alevi köy/mahalle olan 154 ilçe (S3 senaryosu)
  - Birim tipi: KÖY + MAHALLE (MEZRA, DİĞER hariç — MEDAS nüfus kapsamı zayıf)
  - Alevi-flagged kayıtlar (Kenanoğlu NVI eşleşmesi) hariç tut

Input:
  cikti/tam/nvi_mahalle_tum.csv (73,496 NVI kaydı)
  cikti/tam/kenanoglu_nvi_eslesme.csv (Alevi tarafı eşleşmeler)

Output:
  cikti/tam/kontrol_havuzu_S3.csv — geocode edilecek Sünni köy/mahalle adayları
  cikti/tam/orneklem_birlesik_S3.csv — Alevi + kontrol tek tabloda (treatment kolonu ile)
"""

import csv
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
NVI_IN = ROOT / "cikti" / "tam" / "nvi_mahalle_tum.csv"
KEN_IN = ROOT / "cikti" / "tam" / "kenanoglu_nvi_eslesme.csv"
KONTROL_OUT = ROOT / "cikti" / "tam" / "kontrol_havuzu_S3.csv"
BIRLESIK_OUT = ROOT / "cikti" / "tam" / "orneklem_birlesik_S3.csv"

MIN_ALEVI_PER_ILCE = 5
KEEP_BIRIM_TIPLERI = {"KÖY", "MAHALLE"}


def main():
    # Alevi eşleşmeleri yükle
    with KEN_IN.open(encoding="utf-8") as f:
        ken = list(csv.DictReader(f))

    # NVI tabanı yükle
    with NVI_IN.open(encoding="utf-8") as f:
        nvi = list(csv.DictReader(f))

    # İlçe başına Alevi köy sayısı (NVI-eşleşmiş Alevi kayıtlarından)
    alevi_per_ilce = Counter()
    alevi_nvi_ids = set()  # NVI kimlikNo seti — Alevi olarak flag'lenenler
    for r in ken:
        if r["match_tier"] in ("A", "B", "C", "D") and r["nvi_il_id"]:
            alevi_per_ilce[(r["nvi_il_id"], r["nvi_ilce_id"])] += 1
            if r["nvi_kimlikNo"]:
                alevi_nvi_ids.add(r["nvi_kimlikNo"])

    # Feasible ilçeler
    feasible_ilceler = {
        k for k, c in alevi_per_ilce.items() if c >= MIN_ALEVI_PER_ILCE
    }
    print(f"≥{MIN_ALEVI_PER_ILCE} Alevi köy/mah olan ilçe: {len(feasible_ilceler)}")

    # Alevi tarafı: Kenanoğlu kayıtları (NVI eşleşmesi olan)
    # Sadece feasible ilçelerdeki + KÖY/MAHALLE tipinde Alevi kayıtlarını al
    # MISS olanlar dışarı, çünkü ilçe FE garanti edilemez
    alevi_kayit = []
    for r in ken:
        if not r["nvi_il_id"]:
            continue
        if (r["nvi_il_id"], r["nvi_ilce_id"]) not in feasible_ilceler:
            continue
        if r["nvi_birim_tip"] not in KEEP_BIRIM_TIPLERI:
            continue
        alevi_kayit.append(r)
    print(f"Feasible ilçelerdeki Alevi kayıt (KÖY+MAHALLE): {len(alevi_kayit)}")

    # Kontrol pool: NVI'deki KÖY+MAHALLE, feasible ilçelerde, Alevi olmayan
    kontrol_kayit = []
    for r in nvi:
        if r["birim_tip"] not in KEEP_BIRIM_TIPLERI:
            continue
        if (r["il_id"], r["ilce_id"]) not in feasible_ilceler:
            continue
        if r["kimlikNo"] in alevi_nvi_ids:
            continue  # Alevi olarak işaretlenmiş, tedavi grubunda
        kontrol_kayit.append(r)
    print(f"Kontrol havuzu (KÖY+MAHALLE, Alevi hariç): {len(kontrol_kayit)}")

    # Kontrol kayıtlarını yaz
    with KONTROL_OUT.open("w", encoding="utf-8", newline="") as f:
        if kontrol_kayit:
            w = csv.DictWriter(f, fieldnames=list(kontrol_kayit[0].keys()))
            w.writeheader()
            w.writerows(kontrol_kayit)
    print(f"\n→ Kontrol havuzu: {KONTROL_OUT}")

    # Birleşik örneklem: Alevi (treatment=1) + Kontrol (treatment=0)
    # Tek bir tabloda, ortak kolonlarla
    birlesik = []
    for r in alevi_kayit:
        birlesik.append({
            "kimlikNo": r["nvi_kimlikNo"],
            "il_id": r["nvi_il_id"],
            "ilce_id": r["nvi_ilce_id"],
            "il_adi": r["il_norm"],
            "ilce_adi": r["nvi_ilce_adi"],
            "mahalle_adi": r["nvi_mahalle_adi"],
            "bilesen_adi": r["nvi_bilesen_adi"],
            "koy_adi": r["nvi_koy_adi"],
            "birim_tip": r["nvi_birim_tip"],
            "treatment": "1",
            "kenanoglu_karisik": r["karisik"],
            "match_tier": r["match_tier"],
        })
    for r in kontrol_kayit:
        birlesik.append({
            "kimlikNo": r["kimlikNo"],
            "il_id": r["il_id"],
            "ilce_id": r["ilce_id"],
            "il_adi": r["il_adi"],
            "ilce_adi": r["ilce_adi"],
            "mahalle_adi": r["mahalle_adi"],
            "bilesen_adi": r["bilesen_adi"],
            "koy_adi": r["koy_adi"],
            "birim_tip": r["birim_tip"],
            "treatment": "0",
            "kenanoglu_karisik": "",
            "match_tier": "",
        })

    cols = ["kimlikNo", "il_id", "ilce_id", "il_adi", "ilce_adi",
            "mahalle_adi", "bilesen_adi", "koy_adi", "birim_tip",
            "treatment", "kenanoglu_karisik", "match_tier"]
    with BIRLESIK_OUT.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(birlesik)
    print(f"→ Birleşik örneklem: {BIRLESIK_OUT}")

    # Özet
    print("\n=== ÖRNEKLEM ÖZETİ ===")
    print(f"İlçe sayısı: {len(feasible_ilceler)}")
    print(f"Treatment (Alevi): {sum(1 for r in birlesik if r['treatment']=='1')}")
    print(f"Control (Sünni): {sum(1 for r in birlesik if r['treatment']=='0')}")
    print(f"Toplam: {len(birlesik)}")

    # Birim tip dağılımı
    print("\nBirim tip × treatment dağılımı:")
    cells = Counter((r["birim_tip"], r["treatment"]) for r in birlesik)
    for (tip, tre), c in sorted(cells.items()):
        label = "Alevi" if tre == "1" else "Sünni"
        print(f"  {tip:10s} × {label}: {c}")

    # İl bazında özet
    print("\nİl bazında ilk 10 (toplam köy/mahalle):")
    il_c = Counter(r["il_adi"] for r in birlesik)
    for il, c in il_c.most_common(10):
        alevi = sum(1 for r in birlesik if r["il_adi"] == il and r["treatment"] == "1")
        print(f"  {il}: {c} ({alevi} Alevi, {c-alevi} kontrol)")


if __name__ == "__main__":
    main()
