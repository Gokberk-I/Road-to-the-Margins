#!/usr/bin/env python3
"""Geocode sonrası kontrolleri Routes-fetch girdisine çevir.

control_have_coords_stratumB.csv (reuse) + control_geocoded_stratumB.csv
(geocode_allvillage.py çıktısı, keep==1) → stratumB_control_fetch.csv
(access_time.py --input şeması: koy_id, koy_lat, koy_lon, ilce_id,
 ilce_center_lat, ilce_center_lon).

Kullanım:
  python3 assemble_stratumB_fetch.py
"""
from __future__ import annotations
import pandas as pd
from pathlib import Path

parts = []
have = Path("control_have_coords_stratumB.csv")
if have.exists():
    h = pd.read_csv(have)
    h["keep"] = 1
    parts.append(h)
geo = Path("control_geocoded_stratumB.csv")
if geo.exists():
    g = pd.read_csv(geo)
    g = g[g.get("keep", 1) == 1]
    parts.append(g)

if not parts:
    raise SystemExit("Girdi yok: önce geocode_allvillage.py çalıştır.")

c = pd.concat(parts, ignore_index=True)
c = c[c.koy_lat.notna()].drop_duplicates("ctrl_koy_id").reset_index(drop=True)
c["koy_id"] = c.ctrl_koy_id
c["ilce_id"] = c.k_il.astype(str) + "_" + c.k_ilce.astype(str)
out = c[["koy_id", "k_il", "k_ilce", "koy_lat", "koy_lon",
         "ilce_id", "ilce_center_lat", "ilce_center_lon"]]
out.to_csv("stratumB_control_fetch.csv", index=False)
print(f"stratumB_control_fetch.csv yazıldı: {len(out)} kontrol (fetch-ready)")
