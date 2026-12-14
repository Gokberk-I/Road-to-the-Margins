#!/usr/bin/env python3
"""
osrm_route_fetch.py — #9 head-to-head: köy→ilçe-merkez rotalarını BAĞIMSIZ bir
motor+harita (OSRM, OSM tabanlı) ile çek. Google'dan tamamen bağımsız geometri
kovaryatı kaynağı (route-km, circuity, turn) üretmek için.

Çıktı şeması, access_time.py'ın access parquet'iyle UYUMLU (alt-küme) → downstream
`turn_metrics.py --input` ve `slope_v2.py --input` DEĞİŞİKLİK GEREKMEDEN çalışır.

OSRM `geometries=polyline` precision-5 encoded string döndürür = Google polyline
ile aynı kodlama → mevcut decoder (slope_v2.decode) uyumlu, ekstra paket gerekmez.

OSRM süresi (duration) CLASS-DEFAULT'tur (highway-class varsayılan hızı). Bu T3
duration-contrast için tam istenen şeydir (ampirik-hızsız zemin outcome). route_km,
circuity, turn ise BAĞIMSIZ-kaynak geometri kovaryatları olarak kullanılır (T1).

Kullanım:
    # 1) OSRM server (lokal self-host ÖNERİLEN, ücretsiz, snapshot-kontrollü):
    #    bkz. osrm/README_osrm.md — Docker extract/partition/customize/routed
    # 2) ya da test için demo: --osrm-base https://router.project-osrm.org
    python osrm_route_fetch.py \
        --input ../koyler_treatment_relaxed.csv \
        --output osrm_access_treatment.parquet \
        --osrm-base http://localhost:5000 \
        --checkpoint-every 200 --sleep 0.0

Girdi CSV kolonları (access_time.py ile aynı): koy_id, koy_lat, koy_lon,
ilce_center_lat, ilce_center_lon (ilce_id opsiyonel).
Çıktı: koy_id, gc_distance_m, route_distance_m, duration_s, circuity, polyline,
       api_status, fetched_at.

Not: koy→koordinat→rota hassas veri (CLAUDE.md Etik). *.parquet git'e konmaz.
"""
from __future__ import annotations
import argparse
import math
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import requests

SCHEMA_COLS = ["koy_id", "gc_distance_m", "route_distance_m", "duration_s",
               "circuity", "polyline", "api_status", "fetched_at"]
IN_COLS = ["koy_id", "koy_lat", "koy_lon", "ilce_center_lat", "ilce_center_lon"]


def haversine_m(lat1, lon1, lat2, lon2):
    R = 6371000.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlam = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dlam / 2) ** 2
    return 2 * R * math.asin(math.sqrt(a))


def route_one(base, koy_lat, koy_lon, c_lat, c_lon, timeout=30, retries=3):
    """OSRM /route. Döner: (route_m, duration_s, polyline, status)."""
    # OSRM koordinat sırası = lon,lat
    url = (f"{base.rstrip('/')}/route/v1/driving/"
           f"{koy_lon},{koy_lat};{c_lon},{c_lat}")
    params = {"overview": "full", "geometries": "polyline", "annotations": "false",
              "steps": "false", "alternatives": "false"}
    last = "NO_ATTEMPT"
    for attempt in range(retries):
        try:
            r = requests.get(url, params=params, timeout=timeout)
        except requests.RequestException as e:
            last = f"NET:{type(e).__name__}"
            time.sleep(1.5 * (attempt + 1))
            continue
        if r.status_code == 429 or r.status_code >= 500:
            last = f"HTTP{r.status_code}"
            time.sleep(1.5 * (attempt + 1))
            continue
        try:
            d = r.json()
        except ValueError:
            last = f"PARSE_HTTP{r.status_code}"
            time.sleep(1.0)
            continue
        code = d.get("code", "NoCode")
        if code != "Ok" or not d.get("routes"):
            return (None, None, None, code)        # NoRoute vb. — kalıcı, retry etme
        rt = d["routes"][0]
        return (float(rt["distance"]), float(rt["duration"]),
                rt.get("geometry"), "OK")
    return (None, None, None, last)


def load_done(out_path):
    if not Path(out_path).exists():
        return pd.DataFrame(columns=SCHEMA_COLS), set()
    df = pd.read_parquet(out_path)
    done = set(df.loc[df.api_status == "OK", "koy_id"].astype(str))
    return df, done


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--osrm-base", default="http://localhost:5000")
    ap.add_argument("--checkpoint-every", type=int, default=200)
    ap.add_argument("--sleep", type=float, default=0.0,
                    help="çağrılar arası bekleme (demo server'a saygı için >0)")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    src = pd.read_csv(args.input, dtype=str)
    miss = [c for c in IN_COLS if c not in src.columns]
    if miss:
        sys.exit(f"HATA: girdi kolonları eksik: {miss}")
    src = src[IN_COLS].dropna(subset=["koy_lat", "koy_lon",
                                      "ilce_center_lat", "ilce_center_lon"])
    src["koy_id"] = src.koy_id.astype(str)
    for c in ["koy_lat", "koy_lon", "ilce_center_lat", "ilce_center_lon"]:
        src[c] = src[c].astype(float)

    prev, done = load_done(args.output)
    todo = src[~src.koy_id.isin(done)]
    if args.limit:
        todo = todo.head(args.limit)
    print(f"girdi={len(src)} tamamlanmış={len(done)} yapılacak={len(todo)} "
          f"→ {args.osrm_base}")

    rows, n_ok, n_fail = [], 0, 0
    t0 = time.time()
    for i, r in enumerate(todo.itertuples(), 1):
        gc = haversine_m(r.koy_lat, r.koy_lon, r.ilce_center_lat, r.ilce_center_lon)
        rm, du, poly, st = route_one(args.osrm_base, r.koy_lat, r.koy_lon,
                                     r.ilce_center_lat, r.ilce_center_lon)
        circ = (rm / gc) if (rm and gc and gc > 0) else None
        rows.append({"koy_id": r.koy_id, "gc_distance_m": gc,
                     "route_distance_m": rm, "duration_s": du, "circuity": circ,
                     "polyline": poly, "api_status": st,
                     "fetched_at": datetime.now(timezone.utc).isoformat()})
        n_ok += st == "OK"
        n_fail += st != "OK"
        if args.sleep:
            time.sleep(args.sleep)
        if i % args.checkpoint_every == 0:
            _flush(prev, rows, args.output)
            print(f"  [{i}/{len(todo)}] OK={n_ok} fail={n_fail} "
                  f"({i/(time.time()-t0):.1f}/s)")
    _flush(prev, rows, args.output)
    print(f"BİTTİ: yeni OK={n_ok} fail={n_fail} | toplam dosya={args.output}")
    if n_fail:
        bad = pd.DataFrame(rows)
        print("fail status dağılımı:",
              dict(bad.loc[bad.api_status != "OK", "api_status"].value_counts()))


def _flush(prev, rows, out_path):
    parts = [d for d in (prev, pd.DataFrame(rows)) if len(d)]
    cur = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=SCHEMA_COLS)
    cur = cur.drop_duplicates("koy_id", keep="last")[SCHEMA_COLS]
    tmp = str(out_path) + ".tmp"
    cur.to_parquet(tmp, index=False)
    Path(tmp).replace(out_path)


if __name__ == "__main__":
    raise SystemExit(main())
