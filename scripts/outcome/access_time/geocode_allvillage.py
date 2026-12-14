#!/usr/bin/env python3
"""Tüm-ilçe-köyü kontrol köylerini Nominatim ile geocode et (resumable).

Girdi: control_need_geocode_stratumA.csv (ADNKS display adları + ilçe merkez).
Çıktı: control_geocoded_stratumA.csv. Nominatim politika: 1.1 sn/istek,
User-Agent zorunlu. nm_class in {place,boundary} ve TR bbox tutulur (diğerleri
geo_status=OK ama keep=0; fetch'e yalnız keep=1 girer). geo_status OK olan
satır resume'da atlanır (NO_RESULT/ERR yeniden denenir)."""
from __future__ import annotations
import argparse, sys, time
import pandas as pd, requests
from pathlib import Path

HDR = {"User-Agent": "alevi-yol-research/1.0 (academic; access-time within-district)"}
# TR bbox (brief): lat 35.8-42.2, lon 25.6-44.9
LAT_MIN, LAT_MAX, LON_MIN, LON_MAX = 35.8, 42.2, 25.6, 44.9
KEEP_CLASS = {"place", "boundary"}


def in_bbox(lat, lon):
    return LAT_MIN <= lat <= LAT_MAX and LON_MIN <= lon <= LON_MAX


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="control_need_geocode_stratumA.csv")
    ap.add_argument("--output", default="control_geocoded_stratumA.csv")
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    df = pd.read_csv(args.input)
    if args.limit:
        df = df.head(args.limit)
    out = Path(args.output)

    rows, done = [], set()
    if out.exists():
        prev = pd.read_csv(out)
        rows = prev.to_dict("records")
        done = {str(r["ctrl_koy_id"]) for r in rows if r.get("geo_status") == "OK"}
        rows = [r for r in rows if str(r["ctrl_koy_id"]) in done]
        print(f"Resume: {len(done)} kontrol geocoded.", flush=True)

    total, new = len(df), 0
    for i, r in enumerate(df.itertuples(index=False), 1):
        cid = str(r.ctrl_koy_id)
        if cid in done:
            continue
        q = f"{r.ctrl_birim_disp}, {r.ilce_disp}, {r.il_disp}, Türkiye"
        lat = lon = None
        st, cls, keep = "NO_RESULT", None, 0
        try:
            j = requests.get("https://nominatim.openstreetmap.org/search",
                             params={"q": q, "format": "json", "limit": 1, "countrycodes": "tr"},
                             headers=HDR, timeout=20).json()
            if j:
                lat, lon, cls = float(j[0]["lat"]), float(j[0]["lon"]), j[0].get("class")
                st = "OK"
                keep = int(cls in KEEP_CLASS and in_bbox(lat, lon))
        except Exception as e:
            st = f"ERR:{type(e).__name__}"
        rows.append({
            "k_il": r.k_il, "k_ilce": r.k_ilce, "ctrl_koy": r.ctrl_koy,
            "ctrl_koy_id": cid, "koy_lat": lat, "koy_lon": lon,
            "nm_class": cls, "geo_status": st, "keep": keep,
            "ilce_center_lat": r.ilce_center_lat, "ilce_center_lon": r.ilce_center_lon,
        })
        new += 1
        if new % 50 == 0:
            pd.DataFrame(rows).to_csv(out, index=False)
            ok = sum(1 for x in rows if x["geo_status"] == "OK")
            print(f"[{i}/{total}] checkpoint | OK={ok}", flush=True)
        time.sleep(1.1)

    pd.DataFrame(rows).to_csv(out, index=False)
    G = pd.DataFrame(rows)
    print(f"Tamam: {len(G)} | OK {(G.geo_status=='OK').sum()} | "
          f"keep {(G.keep==1).sum()} | NO_RESULT {(G.geo_status=='NO_RESULT').sum()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
