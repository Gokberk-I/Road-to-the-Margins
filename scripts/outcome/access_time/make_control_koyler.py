#!/usr/bin/env python3
"""Stratum A kontrol köyleri için access_time girdi CSV'sini üret.

Kaynak: control_reuse_coords_stratumA.csv (mevcut koordinat) +
control_geocoded_stratumA.csv (yeni Nominatim). place+boundary + TR bbox süzgeci
her ikisine uygulanır (geocoded'da keep=1; reuse nm_class ile süzülür).
Çıktı: koyler_control_stratumA.csv (access_time.py INPUT_COLS şeması).
"""
from __future__ import annotations
import argparse
import numpy as np, pandas as pd
from pathlib import Path

KEEP_CLASS = {"place", "boundary"}
LAT_MIN, LAT_MAX, LON_MIN, LON_MAX = 35.8, 42.2, 25.6, 44.9


def in_bbox(lat, lon):
    return (LAT_MIN <= lat <= LAT_MAX) and (LON_MIN <= lon <= LON_MAX)


def main():
    parts = []
    reuse = Path("control_reuse_coords_stratumA.csv")
    if reuse.exists():
        r = pd.read_csv(reuse)
        r = r[r.koy_lat.notna() & r.koy_lon.notna()]
        # reuse koordinatları önceki run'da place/boundary süzülmüştü; yine de
        # nm_class bilinmiyorsa (eski full csv'de boş olabilir) bbox ile koru.
        keep = r.apply(lambda x: (pd.isna(x.get("nm_class")) or x["nm_class"] in KEEP_CLASS)
                       and in_bbox(x.koy_lat, x.koy_lon), axis=1)
        r = r[keep]
        parts.append(r[["k_il", "k_ilce", "ctrl_koy_id", "koy_lat", "koy_lon",
                        "ilce_center_lat", "ilce_center_lon"]])
        print(f"reuse koordinat: {len(r)}")

    geo = Path("control_geocoded_stratumA.csv")
    if geo.exists():
        g = pd.read_csv(geo)
        g = g[(g.geo_status == "OK") & (g.keep == 1)]
        parts.append(g[["k_il", "k_ilce", "ctrl_koy_id", "koy_lat", "koy_lon",
                        "ilce_center_lat", "ilce_center_lon"]])
        print(f"yeni geocode keep=1: {len(g)}")

    allc = pd.concat(parts, ignore_index=True).drop_duplicates("ctrl_koy_id")

    ap = argparse.ArgumentParser()
    ap.add_argument("--cap", type=int, default=None,
                    help="İlçe başına maks kontrol (ücretsiz reuse'lar her zaman tutulur)")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    if args.cap:
        # Ücretsiz (zaten fetch'li) kontrolleri önce koru; kalanı ilçe-başı cap'e
        # rastgele tamamla. Maliyet = yalnız YENİ fetch'ler → cap onları sınırlar.
        fetched = set()
        for f in ["access_control_full.parquet", "access_control_relaxed.parquet"]:
            if Path(f).exists():
                d = pd.read_parquet(f)
                fetched |= set(d[d.api_status == "OK"].koy_id.astype(str))
        allc["reused"] = allc.ctrl_koy_id.astype(str).isin(fetched)
        allc["ilce_key"] = allc.k_il + "_" + allc.k_ilce
        rng = np.random.default_rng(args.seed)
        keep = []
        for _, g in allc.groupby("ilce_key"):
            free = g[g.reused]
            paid = g[~g.reused]
            room = max(args.cap - len(free), 0)
            if len(paid) > room:
                paid = paid.sample(room, random_state=int(rng.integers(1_000_000_000)))
            keep.append(pd.concat([free, paid]))
        allc = pd.concat(keep, ignore_index=True)
        print(f"[cap={args.cap}] -> {len(allc)} köy "
              f"(reuse {int(allc.reused.sum())} + yeni {int((~allc.reused).sum())})")

    out = pd.DataFrame({
        "koy_id": allc.ctrl_koy_id,
        "koy_lat": allc.koy_lat,
        "koy_lon": allc.koy_lon,
        "ilce_id": allc.k_il + "_" + allc.k_ilce,
        "ilce_center_lat": allc.ilce_center_lat,
        "ilce_center_lon": allc.ilce_center_lon,
    })
    out.to_csv("koyler_control_stratumA.csv", index=False)
    print(f"-> koyler_control_stratumA.csv: {len(out)} köy (fetch'e hazır)")


if __name__ == "__main__":
    main()
