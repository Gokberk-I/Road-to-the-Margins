#!/usr/bin/env python3
"""Tüm-ilçe-köyü (full within-district) kontrol evrenini kur.

1:1 pop-matched tasarımın ALTERNATİFİ: her Alevi köyünü TEK kontrolle eşlemek
yerine, treatment'ın bulunduğu HER ilçedeki ADNKS-2024 yerleşimlerinden
Kenanoğlu (Alevi) listesinde OLMAYAN TÜM köyleri kontrol olarak alır.

Treatment seti = treatment_villages_relaxed.csv (tier A-D, place+boundary,
center-coverage; zaten access_treatment_relaxed.parquet ile fetch'li → REUSE).

Kontrol evreni:
  - metro (büyükşehir 6360) ilçeler  -> adnks_mahalle_toplam 2024, toplam<5000
  - non-metro ilçeler                -> adnks_koy 2024
  anti-join Kenanoğlu (norm il+ilce+koy, alevi_district_distance.csv TÜM liste).

Mod:
  --count  : sadece say + stratum/il dökümü (API yok, ucuz).
  --build  : geocode girdi CSV'lerini üret (control_uniq_allvillage.csv).
"""
from __future__ import annotations
import argparse, unicodedata
import pandas as pd
from pathlib import Path

TR_DATA = Path("../../../medas_data/merged")
ADD = Path("../../../cikti/tam/alevi_district_distance.csv")

BUYUKSEHIR = {
    "ADANA","ANKARA","ANTALYA","AYDIN","BALIKESIR","BURSA","DENIZLI","DIYARBAKIR",
    "ERZURUM","ESKISEHIR","GAZIANTEP","HATAY","ISTANBUL","IZMIR","KAHRAMANMARAS",
    "KAYSERI","KOCAELI","KONYA","MALATYA","MANISA","MARDIN","MERSIN","MUGLA","ORDU",
    "SAKARYA","SAMSUN","SANLIURFA","TEKIRDAG","TRABZON","VAN",
}


def norm(s):
    if s is None:
        return ""
    s = str(s).strip().upper()
    tr = {"İ":"I","I":"I","Ş":"S","Ğ":"G","Ü":"U","Ö":"O","Ç":"C"}
    s = "".join(tr.get(c, c) for c in s)
    return "".join(c for c in unicodedata.normalize("NFKD", s) if not unicodedata.combining(c))


# Kenanoğlu ilçe yazım hataları → ADNKS doğru yazımı (norm sonrası, harf typo'su;
# diakritik DEĞİL, o yüzden norm köprüleyemiyor). Sadece ADNKS köy çekiminde
# kullanılır; çıktı k_ilce treatment yazımında kalır ki panelde aynı ilçe-FE
# hücresine join'lensin.
#   CEMISKEZEK (Kenanoğlu typo: CemişKezek) → CEMISGEZEK (Çemişgezek, ADNKS)
#   → düzeltilmeden Çemişgezek'in 37 köyü (19'u geçerli Sünni kontrol:
#     Erkalkan, Büyükörence… ) kontrol evrenine HİÇ girmiyordu (0 kontrol bug'ı).
DISTRICT_ADNKS_ALIAS = {
    ("TUNCELI", "CEMISKEZEK"): "CEMISGEZEK",
}


def load_treatment_districts():
    """treatment_villages_relaxed.csv -> distinct (k_il,k_ilce) + stratum."""
    t = pd.read_csv("treatment_villages_relaxed.csv")
    d = t[["k_il", "k_ilce", "stratum"]].drop_duplicates(["k_il", "k_ilce"]).reset_index(drop=True)
    return t, d


def load_alevi_set():
    """Anti-join için Kenanoğlu (Alevi) listesinin TAMAMI: norm(il,ilce,koy)."""
    a = pd.read_csv(ADD, usecols=["il", "ilce", "koy_norm"])
    a["ki"] = a.il.map(norm)
    a["kic"] = a.ilce.map(norm)
    a["kk"] = a.koy_norm.map(norm)
    return set(zip(a.ki, a.kic, a.kk))


def load_adnks():
    koy = pd.read_csv(TR_DATA / "adnks_koy.csv",
                      usecols=["il", "ilce", "birim", "birim_tipi", "kod", "yil", "deger"])
    koy = koy[koy.yil == 2024].copy()
    koy["pop"] = pd.to_numeric(koy.deger, errors="coerce")
    mah = pd.read_csv(TR_DATA / "adnks_mahalle_toplam.csv",
                      usecols=["il", "ilce", "birim", "birim_tipi", "kod", "yil", "toplam"])
    mah = mah[mah.yil == 2024].copy()
    mah["pop"] = pd.to_numeric(mah.toplam, errors="coerce")
    for df in (koy, mah):
        df["ki"] = df.il.map(norm)
        df["kic"] = df.ilce.map(norm)
        df["kk"] = df.birim.map(norm)
    return koy, mah


def build_universe():
    _, dist = load_treatment_districts()
    alevi = load_alevi_set()
    koy, mah = load_adnks()
    dkeys = set(zip(dist.ki if "ki" in dist else dist.k_il, dist.k_ilce))
    # dist k_il/k_ilce zaten norm'lu (treatment dosyasından)
    dkeys = set(zip(dist.k_il, dist.k_ilce))

    rows = []
    for ki, kic in sorted(dkeys):
        metro = ki in BUYUKSEHIR
        # Kenanoğlu ilçe yazım hatası varsa ADNKS çekimi için doğru yazımı kullan;
        # çıktı k_ilce=kic (treatment yazımı) kalır → panelde aynı ilçe hücresi.
        adnks_kic = DISTRICT_ADNKS_ALIAS.get((ki, kic), kic)
        if metro:
            sub = mah[(mah.ki == ki) & (mah.kic == adnks_kic) & (mah["pop"] < 5000)]
            src = "mahalle"
        else:
            sub = koy[(koy.ki == ki) & (koy.kic == adnks_kic)]
            src = "koy"
        for r in sub.itertuples(index=False):
            if (ki, kic, r.kk) in alevi:
                continue  # Kenanoğlu listesinde -> kontrol değil
            rows.append({
                "k_il": ki, "k_ilce": kic, "ctrl_koy": r.kk,
                "ctrl_birim_disp": r.birim, "il_disp": r.il, "ilce_disp": r.ilce,
                "pop": r.pop, "src": src, "metro": metro,
            })
    U = pd.DataFrame(rows).drop_duplicates(["k_il", "k_ilce", "ctrl_koy"]).reset_index(drop=True)
    U["ctrl_koy_id"] = "CT_" + U.k_il + "_" + U.k_ilce + "_" + U.ctrl_koy
    return U, dist


def attach_centers(U):
    c = pd.read_csv("ilce_merkezleri_genis.csv", usecols=["k_il", "k_ilce", "ilce_lat", "ilce_lon"])
    U = U.merge(c, on=["k_il", "k_ilce"], how="left")
    U = U.rename(columns={"ilce_lat": "ilce_center_lat", "ilce_lon": "ilce_center_lon"})
    return U


def load_reuse_coords():
    """Mevcut geocode/fetch varlıklarından kontrol koordinatlarını topla.
    Döndürür: ctrl_koy_id -> (koy_lat, koy_lon, nm_class) (yalnız OK)."""
    coords = {}
    for f in ["control_geocoded_full.csv", "control_geocoded_new.csv"]:
        p = Path(f)
        if not p.exists():
            continue
        d = pd.read_csv(p)
        d = d[d.geo_status == "OK"]
        for r in d.itertuples(index=False):
            coords[str(r.ctrl_koy_id)] = (r.koy_lat, r.koy_lon, getattr(r, "nm_class", None))
    return coords


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--count", action="store_true")
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--stratum-a", action="store_true",
                    help="Yalnız non-metro köy kontrolleri (metro mahalle hariç)")
    args = ap.parse_args()

    U, dist = build_universe()
    U = attach_centers(U)
    if args.stratum_a:
        U = U[~U.metro].reset_index(drop=True)
        dist = dist[~dist.k_il.isin(BUYUKSEHIR)].reset_index(drop=True)
        print("** STRATUM A modu: yalnız non-metro köy kontrolleri **")
    n_dist = len(dist)
    n_metro_d = dist.k_il.isin(BUYUKSEHIR).sum()
    print(f"Treatment ilçe sayısı: {n_dist} (metro {n_metro_d}, non-metro {n_dist - n_metro_d})")
    print(f"Kontrol evreni (anti-join sonrası): {len(U)} yerleşim")
    print(f"  metro mahalle (pop<5000): {(U.metro).sum()}")
    print(f"  non-metro köy:            {(~U.metro).sum()}")
    print(f"  ilçe merkez koordinatı eksik: {U.ilce_center_lat.isna().sum()}")
    print("\nİlçe başına kontrol dağılımı (describe):")
    per = U.groupby(["k_il", "k_ilce"]).size()
    print(per.describe().to_string())
    print("\nEn kalabalık 15 ilçe:")
    print(per.sort_values(ascending=False).head(15).to_string())
    print("\nİl bazında kontrol sayısı (ilk 20):")
    print(U.groupby("k_il").size().sort_values(ascending=False).head(20).to_string())

    if args.build:
        out = U[["k_il", "k_ilce", "ctrl_koy", "ctrl_koy_id", "ctrl_birim_disp",
                 "il_disp", "ilce_disp", "pop", "src", "metro",
                 "ilce_center_lat", "ilce_center_lon"]].copy()
        out = out[out.ilce_center_lat.notna()].reset_index(drop=True)
        suffix = "_stratumA" if args.stratum_a else "_allvillage"
        out.to_csv(f"control_uniq{suffix}.csv", index=False)
        print(f"\n[build] control_uniq{suffix}.csv yazıldı: {len(out)} satır "
              f"(merkez-koordinatlı).")

        # Reuse: mevcut koordinatları ekle, geocode'u kalan altkümeye indir.
        coords = load_reuse_coords()
        out["koy_lat"] = out.ctrl_koy_id.map(lambda c: coords.get(c, (None,))[0])
        out["koy_lon"] = out.ctrl_koy_id.map(lambda c: coords.get(c, (None, None))[1] if c in coords else None)
        out["nm_class"] = out.ctrl_koy_id.map(lambda c: coords.get(c, (None, None, None))[2] if c in coords else None)
        have = out[out.koy_lat.notna()].copy()
        need = out[out.koy_lat.isna()].copy()
        have.to_csv(f"control_reuse_coords{suffix}.csv", index=False)
        need[["k_il", "k_ilce", "ctrl_koy", "ctrl_koy_id", "ctrl_birim_disp",
              "il_disp", "ilce_disp", "ilce_center_lat", "ilce_center_lon"]].to_csv(
            f"control_need_geocode{suffix}.csv", index=False)
        print(f"[reuse] koordinatı hazır: {len(have)} | geocode gerek: {len(need)}")


if __name__ == "__main__":
    main()
