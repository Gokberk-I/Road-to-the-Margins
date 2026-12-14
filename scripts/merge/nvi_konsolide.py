#!/usr/bin/env python3
"""
nvi_konsolide.py — Beldeciler projesindeki TÜİK NVI dump'ını tek CSV'ye birleştir.

Input: ~/Desktop/beldeciler/il-ilce-mahalle-sokak-veritabani-main/data/il-1..81/
       Her il klasöründe:
       - ilceler.jsonl: {"ilceKayitNo", "adi", "kimlikNo", "bilesenAdi", "il_id"}
       - mahalleler.jsonl: {"koyAdi", "koyKayitNo", "koyKurumBelediyeTur", "mahalleTur",
                            "bilesenAdi", "adi", "kimlikNo", "il_id", "ilce_id"}

Output: cikti/tam/nvi_mahalle_tum.csv
Kolonlar: il_id, il_adi, ilce_id, ilce_adi, kimlikNo (mahalle resmi NVI ID),
          mahalle_adi (adi), bilesen_adi, koy_adi, mahalle_tur, koy_kurum_belediye_tur,
          birim_tip (KÖY/MAHALLE/MEZRA/DİĞER)

mahalleTur kodları (gözlemden):
  0 → KÖY (muhtarlık)
  1 → MAHALLE (şehir/belde mahallesi)
  3 → MEZRA
  4,5,6 → DİĞER (mevki, küme yerleşim, alt birim)

⚠️ Büyükşehir illerinde (1=Adana, 6=Ankara, 16=Bursa, 34=İstanbul vs.) NVI'de
köy kaydı yok — sadece mahalle. Bu 6360 idari yapısının yansıması, bug değil.
"""

import csv
import os
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
# Beldeciler altyapısı: önce sandbox mount, sonra user Desktop path'ini dene
_CANDIDATES = [
    Path(os.environ.get("NVI_SOKAK_DATA", "data/il-ilce-mahalle-sokak-veritabani/data")),
    Path.home() / "Desktop" / "beldeciler" / "il-ilce-mahalle-sokak-veritabani-main" / "data",
    ROOT.parent / "beldeciler" / "il-ilce-mahalle-sokak-veritabani-main" / "data",
]
NVI_DIR = next((p for p in _CANDIDATES if p.exists()), _CANDIDATES[0])
OUT_PATH = ROOT / "cikti" / "tam" / "nvi_mahalle_tum.csv"

# Plaka kodu → il adı (resmi 81 il, standart yazım)
PLAKA_IL = {
    1: "ADANA", 2: "ADIYAMAN", 3: "AFYONKARAHİSAR", 4: "AĞRI", 5: "AMASYA",
    6: "ANKARA", 7: "ANTALYA", 8: "ARTVİN", 9: "AYDIN", 10: "BALIKESİR",
    11: "BİLECİK", 12: "BİNGÖL", 13: "BİTLİS", 14: "BOLU", 15: "BURDUR",
    16: "BURSA", 17: "ÇANAKKALE", 18: "ÇANKIRI", 19: "ÇORUM", 20: "DENİZLİ",
    21: "DİYARBAKIR", 22: "EDİRNE", 23: "ELAZIĞ", 24: "ERZİNCAN", 25: "ERZURUM",
    26: "ESKİŞEHİR", 27: "GAZİANTEP", 28: "GİRESUN", 29: "GÜMÜŞHANE", 30: "HAKKARİ",
    31: "HATAY", 32: "ISPARTA", 33: "MERSİN", 34: "İSTANBUL", 35: "İZMİR",
    36: "KARS", 37: "KASTAMONU", 38: "KAYSERİ", 39: "KIRKLARELİ", 40: "KIRŞEHİR",
    41: "KOCAELİ", 42: "KONYA", 43: "KÜTAHYA", 44: "MALATYA", 45: "MANİSA",
    46: "KAHRAMANMARAŞ", 47: "MARDİN", 48: "MUĞLA", 49: "MUŞ", 50: "NEVŞEHİR",
    51: "NİĞDE", 52: "ORDU", 53: "RİZE", 54: "SAKARYA", 55: "SAMSUN",
    56: "SİİRT", 57: "SİNOP", 58: "SİVAS", 59: "TEKİRDAĞ", 60: "TOKAT",
    61: "TRABZON", 62: "TUNCELİ", 63: "ŞANLIURFA", 64: "UŞAK", 65: "VAN",
    66: "YOZGAT", 67: "ZONGULDAK", 68: "AKSARAY", 69: "BAYBURT", 70: "KARAMAN",
    71: "KIRIKKALE", 72: "BATMAN", 73: "ŞIRNAK", 74: "BARTIN", 75: "ARDAHAN",
    76: "IĞDIR", 77: "YALOVA", 78: "KARABÜK", 79: "KİLİS", 80: "OSMANİYE",
    81: "DÜZCE",
}


def mahalle_tur_label(tur):
    if tur == 0:
        return "KÖY"
    elif tur == 1:
        return "MAHALLE"
    elif tur == 3:
        return "MEZRA"
    else:
        return f"DİĞER_{tur}"


def main():
    if not NVI_DIR.exists():
        print(f"ERROR: NVI data dizini bulunamadı: {NVI_DIR}", file=sys.stderr)
        sys.exit(1)

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    rows = []
    il_klasor_sayisi = 0
    ilce_map = {}  # (il_id, ilce_id) → ilce_adi

    for il_id in range(1, 82):
        il_dir = NVI_DIR / f"il-{il_id}"
        if not il_dir.exists():
            print(f"⚠️ Eksik: {il_dir}", file=sys.stderr)
            continue
        il_klasor_sayisi += 1

        # İlçe lookup
        ilce_file = il_dir / "ilceler.jsonl"
        with ilce_file.open(encoding="utf-8") as f:
            for line in f:
                d = json.loads(line)
                ilce_map[(d["il_id"], d["kimlikNo"])] = d["adi"]

    print(f"İlçe lookup: {len(ilce_map)} ilçe, {il_klasor_sayisi} il klasörü", file=sys.stderr)

    # Mahalleler
    for il_id in range(1, 82):
        il_dir = NVI_DIR / f"il-{il_id}"
        if not il_dir.exists():
            continue
        mah_file = il_dir / "mahalleler.jsonl"
        with mah_file.open(encoding="utf-8") as f:
            for line in f:
                d = json.loads(line)
                ilce_adi = ilce_map.get((d["il_id"], d["ilce_id"]), "?")
                rows.append({
                    "il_id": d["il_id"],
                    "il_adi": PLAKA_IL.get(d["il_id"], "?"),
                    "ilce_id": d["ilce_id"],
                    "ilce_adi": ilce_adi,
                    "kimlikNo": d["kimlikNo"],
                    "mahalle_adi": d.get("adi") or "",
                    "bilesen_adi": d.get("bilesenAdi") or "",
                    "koy_adi": d.get("koyAdi") or "",
                    "mahalle_tur": d.get("mahalleTur"),
                    "koy_kurum_belediye_tur": d.get("koyKurumBelediyeTur"),
                    "birim_tip": mahalle_tur_label(d.get("mahalleTur")),
                })

    cols = ["il_id", "il_adi", "ilce_id", "ilce_adi", "kimlikNo",
            "mahalle_adi", "bilesen_adi", "koy_adi",
            "mahalle_tur", "koy_kurum_belediye_tur", "birim_tip"]

    with OUT_PATH.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)

    print(f"Toplam mahalle/köy/mezra: {len(rows)}")
    print(f"Çıktı: {OUT_PATH}")

    # Özet: birim_tip dağılımı
    from collections import Counter
    tip_c = Counter(r["birim_tip"] for r in rows)
    print("Birim tipi dağılımı:")
    for tip, c in tip_c.most_common():
        print(f"  {tip}: {c}")


if __name__ == "__main__":
    main()
