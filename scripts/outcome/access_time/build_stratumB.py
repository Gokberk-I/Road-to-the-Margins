#!/usr/bin/env python3
"""Stratum B (büyükşehir / metro) frame'ini kur — within-district FE için.

Stratum A (non-metro köy) ile aynı mantık, üç farkla:
  1) TREATMENT = treatment_villages_relaxed.csv, stratum == "B_metro"
     (Alevi köyleri, zaten Nominatim ile geocoded + ilçe merkez koordinatlı).
  2) KONTROL EVRENİ = "former-village" frame: ADNKS köy listesinin 6360-ÖNCESi
     son temiz yılı (2012) — büyükşehir illerinde köyler o yıl hâlâ köy olarak
     raporlanıyor, 2013'ten itibaren mahalleye dönüp listeden düşüyor. Bu yüzden
     2012 köy listesi = dönüşümden hemen önceki TAM kırsal köy evreni. (Mevcut
     build_allvillage_control.py metro-branch'i pop<5000 GÜNCEL mahalle proxy'si
     kullanıyordu; bu daha gürültülü — kentsel küçük mahalleleri de alıyor.)
  3) DIŞLAMA: Hatay/Adana/Mersin. Bu illerin Alevileri ağırlıkla ARAP-ALEVİ
     (Nusayri) — teolojik/tarihsel olarak Anadolu (Kızılbaş-Bektaşi) Aleviliğinden
     ayrı bir gelenek. Treatment yapısı mezhep-eksenli tanımlandığından farklı bir
     "treatment"; construct dışında bırakılır (etnik değil, mezhep gerekçesi).

İlçe merkez koordinatları treated (B_metro) satırlarından harvest edilir
(ilce_merkezleri_genis.csv büyükşehir ilçeleri için eksik).

Çıktılar (hepsi bu dizine):
  stratumB_treated.csv              — 840 Alevi köyü, fetch-ready (access_time.py --input)
  control_uniq_stratumB.csv         — tüm kontrol evreni (anti-join sonrası)
  control_need_geocode_stratumB.csv — koordinatı olmayan kontroller (geocode_allvillage.py girdisi)
  control_have_coords_stratumB.csv  — mevcut geocode varlıklarından reuse edilen kontroller
  stratumB_feasibility_byprovince.csv — il bazında treated/control/ilçe dökümü

Kullanım:
  python3 build_stratumB.py            # kur + özet yaz
  python3 build_stratumB.py --count    # sadece say (dosya yazma)
"""
from __future__ import annotations
import argparse, unicodedata
import pandas as pd
from pathlib import Path

ADNKS_KOY = Path("../../../medas_data/merged/adnks_koy.csv")
ALEVI = Path("../../../cikti/tam/alevi_district_distance.csv")
TREATMENT = Path("treatment_villages_relaxed.csv")
REUSE_FILES = ["control_geocoded_full.csv", "control_geocoded_new.csv",
               "control_geocoded_stratumA.csv"]

# Arap-Alevi (Nusayri) illeri — construct dışı (bkz. modül docstring).
EXCLUDE_IL = {"HATAY", "ADANA", "MERSIN"}

# Pre-6360 köy listesinin büyükşehir illerinde son temiz yılı.
FORMER_VILLAGE_YEAR = 2012

# Doğu / Kürt-Zaza-Alevi karakterli büyükşehir illeri — primary spec'te ayrı
# raporlanır (paper'daki monogenic-doğu Tunceli/Bingöl/Muş büyükşehir DEĞİL;
# bu illerde Türk-Alevi ve Zaza/Kürt-Alevi karışık). AUTO-DROP YOK; sadece flag.
EAST_CANDIDATE = {"MALATYA", "ERZURUM", "DIYARBAKIR"}


def norm(s):
    if s is None:
        return ""
    s = str(s).strip().upper()
    tr = {"İ": "I", "I": "I", "Ş": "S", "Ğ": "G", "Ü": "U", "Ö": "O", "Ç": "C"}
    s = "".join(tr.get(c, c) for c in s)
    return "".join(c for c in unicodedata.normalize("NFKD", s) if not unicodedata.combining(c))


def load_treated():
    """B_metro Alevi köyleri (HMA hariç) + ilçe merkez lookup."""
    t = pd.read_csv(TREATMENT)
    b = t[t.stratum == "B_metro"].copy()
    b["ki"] = b.k_il.map(norm)
    b["kic"] = b.k_ilce.map(norm)
    b = b[~b.ki.isin(EXCLUDE_IL)].reset_index(drop=True)
    # ilçe merkez lookup (treated satırlarından harvest)
    centers = (b.dropna(subset=["ilce_center_lat"])
                 .groupby(["ki", "kic"])
                 .agg(ilce_center_lat=("ilce_center_lat", "first"),
                      ilce_center_lon=("ilce_center_lon", "first"))
                 .reset_index())
    return b, centers


def load_alevi_set():
    a = pd.read_csv(ALEVI, usecols=["il", "ilce", "koy_norm"])
    return set(zip(a.il.map(norm), a.ilce.map(norm), a.koy_norm.map(norm)))


def load_reuse_coords():
    coords = {}
    for f in REUSE_FILES:
        p = Path(f)
        if not p.exists():
            continue
        d = pd.read_csv(p)
        if "geo_status" in d:
            d = d[d.geo_status == "OK"]
        for r in d.itertuples(index=False):
            cid = str(getattr(r, "ctrl_koy_id", ""))
            if cid and pd.notna(getattr(r, "koy_lat", None)):
                coords[cid] = (r.koy_lat, r.koy_lon, getattr(r, "nm_class", None))
    return coords


def build_controls(dkeys, alevi):
    """2012 former-village köy → treatment ilçelerinde, anti-join Alevi."""
    koy = pd.read_csv(ADNKS_KOY, usecols=["il", "ilce", "birim", "yil", "deger"])
    koy = koy[koy.yil == FORMER_VILLAGE_YEAR].copy()
    koy["ki"] = koy.il.map(norm)
    koy["kic"] = koy.ilce.map(norm)
    koy["kk"] = koy.birim.map(norm)
    koy["pop"] = pd.to_numeric(koy.deger, errors="coerce")
    koy["dk"] = list(zip(koy.ki, koy.kic))
    sub = koy[koy.dk.isin(dkeys)].copy()
    sub["is_alevi"] = [(r.ki, r.kic, r.kk) in alevi for r in sub.itertuples(index=False)]
    n_drop = int(sub.is_alevi.sum())
    ctrl = sub[~sub.is_alevi].copy()
    ctrl = ctrl.drop_duplicates(["ki", "kic", "kk"]).reset_index(drop=True)
    ctrl["ctrl_koy_id"] = "CT_" + ctrl.ki + "_" + ctrl.kic + "_" + ctrl.kk
    return ctrl, n_drop


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--count", action="store_true", help="Sadece say, dosya yazma")
    args = ap.parse_args()

    treated, centers = load_treated()
    dkeys = set(zip(treated.ki, treated.kic))
    alevi = load_alevi_set()
    ctrl, n_drop = build_controls(dkeys, alevi)

    # ilçe merkezlerini kontrollere ekle (treated'dan harvest)
    ctrl = ctrl.merge(centers, on=["ki", "kic"], how="left")

    # reuse koordinatları
    coords = load_reuse_coords()
    ctrl["koy_lat"] = ctrl.ctrl_koy_id.map(lambda c: coords.get(c, (None, None, None))[0])
    ctrl["koy_lon"] = ctrl.ctrl_koy_id.map(lambda c: coords.get(c, (None, None, None))[1])
    ctrl["nm_class"] = ctrl.ctrl_koy_id.map(lambda c: coords.get(c, (None, None, None))[2])
    have = ctrl[ctrl.koy_lat.notna()].copy()
    need = ctrl[ctrl.koy_lat.isna()].copy()

    # ---- özet ----
    ctrl_d = set(zip(ctrl.ki, ctrl.kic))
    usable = dkeys & ctrl_d
    print("=" * 64)
    print("STRATUM B (büyükşehir, Hatay/Adana/Mersin HARİÇ)")
    print("=" * 64)
    print(f"Treated (Alevi) köy           : {len(treated)}  (hepsi geocoded)")
    print(f"Treatment ilçe (distinct)     : {len(dkeys)}")
    print(f"Kontrol evreni (2012 köy)     : {len(ctrl)}  (anti-join'de düşen Alevi: {n_drop})")
    print(f"  reuse koordinat HAZIR       : {len(have)}")
    print(f"  geocode GEREK               : {len(need)}")
    print(f"≥1 control olan treatment ilçe: {len(usable)} / {len(dkeys)}")
    print(f"ilçe merkez eksik (kontrol)   : {int(ctrl.ilce_center_lat.isna().sum())}")

    # il bazında döküm
    tg = treated.groupby("ki").agg(treated=("koy_id", "size"),
                                   t_ilce=("kic", "nunique"))
    cg = ctrl.groupby("ki").agg(control=("ctrl_koy_id", "size"))
    prov = tg.join(cg, how="left").fillna({"control": 0})
    prov["control"] = prov.control.astype(int)
    prov["east_candidate"] = prov.index.isin(EAST_CANDIDATE).astype(int)
    prov = prov.sort_values("treated", ascending=False)
    print("\n-- il bazında (east_candidate=1 → primary'de ayrı değerlendir) --")
    print(prov.to_string())

    if args.count:
        return 0

    # ---- çıktılar ----
    # 1) treated, fetch-ready (access_time.py --input şeması)
    tre = treated.copy()
    tre["ilce_id"] = tre.ki + "_" + tre.kic
    tre_out = tre.rename(columns={"nm_lat": "koy_lat", "nm_lon": "koy_lon"})[
        ["koy_id", "k_il", "k_ilce", "stratum", "koy_lat", "koy_lon",
         "ilce_id", "ilce_center_lat", "ilce_center_lon"]]
    tre_out.to_csv("stratumB_treated.csv", index=False)

    # 2) tüm kontrol evreni
    ctrl_out = ctrl.rename(columns={"il": "il_disp", "ilce": "ilce_disp",
                                    "birim": "ctrl_birim_disp", "kk": "ctrl_koy"})
    ctrl_out = ctrl_out[["ki", "kic", "ctrl_koy", "ctrl_koy_id", "ctrl_birim_disp",
                         "il_disp", "ilce_disp", "pop", "ilce_center_lat",
                         "ilce_center_lon", "koy_lat", "koy_lon"]].rename(
        columns={"ki": "k_il", "kic": "k_ilce"})
    ctrl_out.to_csv("control_uniq_stratumB.csv", index=False)

    # 3) geocode gerekli (geocode_allvillage.py şeması)
    need_out = need.rename(columns={"il": "il_disp", "ilce": "ilce_disp",
                                    "birim": "ctrl_birim_disp", "kk": "ctrl_koy"})
    need_out = need_out[["ki", "kic", "ctrl_koy", "ctrl_koy_id", "ctrl_birim_disp",
                         "il_disp", "ilce_disp", "ilce_center_lat", "ilce_center_lon"]
                        ].rename(columns={"ki": "k_il", "kic": "k_ilce"})
    need_out.to_csv("control_need_geocode_stratumB.csv", index=False)

    # 4) reuse koordinatlı (control_geocoded şeması)
    have_out = have.rename(columns={"kk": "ctrl_koy"})
    have_out["geo_status"] = "OK"
    have_out = have_out.rename(columns={"ki": "k_il", "kic": "k_ilce"})[
        ["k_il", "k_ilce", "ctrl_koy", "ctrl_koy_id", "koy_lat", "koy_lon",
         "nm_class", "geo_status", "ilce_center_lat", "ilce_center_lon"]]
    have_out.to_csv("control_have_coords_stratumB.csv", index=False)

    # 5) il bazında fizibilite
    prov.reset_index().rename(columns={"ki": "il"}).to_csv(
        "stratumB_feasibility_byprovince.csv", index=False)

    print("\n[build] yazıldı: stratumB_treated.csv, control_uniq_stratumB.csv,")
    print("        control_need_geocode_stratumB.csv, control_have_coords_stratumB.csv,")
    print("        stratumB_feasibility_byprovince.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
