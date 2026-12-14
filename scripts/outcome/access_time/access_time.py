#!/usr/bin/env python3
"""
Köy → ilçe merkezi erişim-süresi pipeline'ı (Faz 0 pilot).

Identifying logic: aynı km + aynı eğim + aynı circuity kontrolünün altında
köyden ilçe merkezine GERÇEK seyahat süresi daha uzunsa → yol daha düşük
kalitede. OSRM bunu yakalayamaz (süre = mesafe ÷ highway-class varsayılan
hızı, gerçek yüzey/bakım/viraj içermez). Google Routes API gerçek araç GPS'inden
öğrenilmiş hız modeli kullanır, bu yüzden buradaki sinyal yüzey/bakımı taşır.

Her köy için:
  1. Köy → ilçe merkezi haversine mesafesi (gc_distance_m).
  2. Google Routes API: route_distance_m, duration_s, duration_in_traffic_s,
     overview_polyline.points.
  3. circuity = route_distance_m / gc_distance_m.
  4. Google Elevation tek batch: köy + ilçe yükseklik, elev_diff, kaba avg_slope.
  5. Parquet'e yaz, her 50 köyde atomik checkpoint, api_status=OK olanları resume'da atla.

Kullanım:
    export GOOGLE_MAPS_API_KEY=...
    python access_time.py \
        --input koyler_sample.csv \
        --output access_v1.parquet \
        --departure-time "2026-06-01T12:00:00+03:00" \
        --limit 200

Not: koy → koordinat → süre eşlemesi hassas veridir (bkz. CLAUDE.md Etik).
*.parquet git'e konmaz.
"""

from __future__ import annotations

import argparse
import math
import os
import random
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import requests

# Routes API (computeRoutes) — yeni Cloud projelerinde legacy Directions kapalı.
# POST + X-Goog-Api-Key + X-Goog-FieldMask. TRAFFIC_AWARE ile gerçek trafik
# süresi (duration) + serbest-akış (staticDuration) birlikte gelir.
ROUTES_URL = "https://routes.googleapis.com/directions/v2:computeRoutes"
ROUTES_FIELD_MASK = (
    "routes.distanceMeters,routes.duration,routes.staticDuration,"
    "routes.polyline.encodedPolyline"
)
ELEVATION_URL = "https://maps.googleapis.com/maps/api/elevation/json"

# OVER_QUERY_LIMIT / REQUEST_DENIED ve Routes karşılıkları (RESOURCE_EXHAUSTED /
# PERMISSION_DENIED) pipeline'ı durdurur (kota/yetki — tek köyün sorunu değil).
STOP_STATUS = {
    "OVER_QUERY_LIMIT", "REQUEST_DENIED",  # Elevation (legacy) status'ları
    "RESOURCE_EXHAUSTED", "PERMISSION_DENIED",  # Routes API error.status'ları
}

# Parquet şeması — kolon sırası ve dtype'lar sabit (round-trip kararlılığı).
SCHEMA_COLS = [
    "koy_id",
    "gc_distance_m",
    "route_distance_m",
    "duration_s",
    "duration_in_traffic_s",
    "circuity",
    "village_elev_m",
    "district_elev_m",
    "elev_diff_m",
    "avg_slope_pct",
    "polyline",
    "departure_time_used",
    "api_status",
    "fetched_at",
]

INPUT_COLS = [
    "koy_id",
    "koy_lat",
    "koy_lon",
    "ilce_id",
    "ilce_center_lat",
    "ilce_center_lon",
]


class StopPipeline(Exception):
    """Kota/yetki hatası — tüm pipeline'ı durdur (tek köy değil)."""


class TransientError(Exception):
    """429/5xx/timeout — köy bazında retry edilir."""


# --------------------------------------------------------------------------- #
# Geometri                                                                    #
# --------------------------------------------------------------------------- #
def haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Büyük-daire mesafesi (metre). Not: beldeciler/scripts/yol/ilce_mesafe.py
    içinde aynı formül var ama o dosya import-anında CSV yükleyip analiz
    çalıştırdığı için temiz import edilemez; standart formül burada inline."""
    R = 6371000.0  # metre
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlam = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlam / 2) ** 2
    return 2 * R * math.asin(math.sqrt(a))


# --------------------------------------------------------------------------- #
# Google API çağrıları (tek deneme; retry/backoff dışarıda)                   #
# --------------------------------------------------------------------------- #
def _get_json(url: str, params: dict) -> dict:
    """HTTP GET → JSON. Transient HTTP/ağ hataları TransientError'a çevrilir."""
    try:
        resp = requests.get(url, params=params, timeout=30)
    except requests.RequestException as e:
        raise TransientError(f"ağ hatası: {type(e).__name__}: {e}") from e
    if resp.status_code == 429 or resp.status_code >= 500:
        raise TransientError(f"HTTP {resp.status_code}: {resp.text[:200]}")
    if resp.status_code != 200:
        # 4xx (403 dahil): gövdedeki status'a göre aşağıda karar verilir.
        # 403 çoğu zaman gövdede REQUEST_DENIED taşır; yine de parse et.
        try:
            return resp.json()
        except ValueError:
            raise TransientError(f"HTTP {resp.status_code} parse edilemedi: {resp.text[:200]}")
    try:
        return resp.json()
    except ValueError as e:
        raise TransientError(f"JSON parse hatası: {e}") from e


def _post_json(url: str, body: dict, headers: dict) -> tuple[int, dict]:
    """HTTP POST → (status_code, JSON). Transient HTTP/ağ hataları TransientError."""
    try:
        resp = requests.post(url, json=body, headers=headers, timeout=30)
    except requests.RequestException as e:
        raise TransientError(f"ağ hatası: {type(e).__name__}: {e}") from e
    if resp.status_code == 429 or resp.status_code >= 500:
        raise TransientError(f"HTTP {resp.status_code}: {resp.text[:200]}")
    try:
        return resp.status_code, resp.json()
    except ValueError:
        if resp.status_code == 200:
            return 200, {}  # Routes: rota yoksa boş gövde dönebilir
        raise TransientError(f"HTTP {resp.status_code} parse edilemedi: {resp.text[:200]}")


def _parse_departure(departure_iso: str) -> tuple[datetime, str]:
    """ISO-8601 (offset'li) → (datetime, RFC3339-UTC string). Routes API
    departureTime'ı RFC3339 ister; offset zorunlu, geçmiş zaman reddedilir."""
    dt = datetime.fromisoformat(departure_iso)
    if dt.tzinfo is None:
        raise ValueError(
            f"--departure-time offset içermeli (ör. ...+03:00), alınan: {departure_iso!r}"
        )
    utc = dt.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")
    return dt, utc


def _dur_to_s(val) -> int | None:
    """Routes süre alanı '900s' biçiminde string. → int saniye."""
    if val is None:
        return None
    if isinstance(val, (int, float)):
        return int(val)
    return int(str(val).rstrip("s"))


def fetch_route(koy_lat, koy_lon, ilce_lat, ilce_lon, departure_iso, api_key) -> dict:
    """Tek Routes API (computeRoutes) çağrısı. Döndürür: status + metrikler.

    TRAFFIC_AWARE: duration = trafikli süre, staticDuration = serbest-akış.
    Şema eşlemesi: duration_s ← staticDuration, duration_in_traffic_s ← duration."""
    _, dep_utc = _parse_departure(departure_iso)
    body = {
        "origin": {"location": {"latLng": {"latitude": koy_lat, "longitude": koy_lon}}},
        "destination": {"location": {"latLng": {"latitude": ilce_lat, "longitude": ilce_lon}}},
        "travelMode": "DRIVE",
        "routingPreference": "TRAFFIC_AWARE",
        "departureTime": dep_utc,
        "polylineEncoding": "ENCODED_POLYLINE",
        "regionCode": "TR",
    }
    headers = {
        "Content-Type": "application/json",
        "X-Goog-Api-Key": api_key,
        "X-Goog-FieldMask": ROUTES_FIELD_MASK,
    }
    code, data = _post_json(ROUTES_URL, body, headers)

    if code != 200:
        # Routes hata gövdesi: {"error": {"status": "...", "message": "..."}}
        err = data.get("error", {}) if isinstance(data, dict) else {}
        status = err.get("status", f"HTTP_{code}")
        msg = err.get("message", "")[:200]
        if status in STOP_STATUS or code == 403:
            raise StopPipeline(f"Routes {status} (HTTP {code}): {msg}")
        return {"status": status}  # INVALID_ARGUMENT / NOT_FOUND vb. — retry yok

    routes = data.get("routes") if isinstance(data, dict) else None
    if not routes:
        return {"status": "ZERO_RESULTS"}

    route = routes[0]
    return {
        "status": "OK",
        "route_distance_m": float(route["distanceMeters"]),
        "duration_s": _dur_to_s(route.get("staticDuration")),
        "duration_in_traffic_s": _dur_to_s(route.get("duration")),
        "polyline": route.get("polyline", {}).get("encodedPolyline"),
    }


def fetch_elevation(koy_lat, koy_lon, ilce_lat, ilce_lon, api_key) -> dict:
    """Tek batch Elevation çağrısı (iki nokta). Döndürür: status + yükseklikler."""
    params = {
        "locations": f"{koy_lat},{koy_lon}|{ilce_lat},{ilce_lon}",
        "key": api_key,
    }
    data = _get_json(ELEVATION_URL, params)
    status = data.get("status", "UNKNOWN")
    if status in STOP_STATUS:
        raise StopPipeline(f"Elevation {status}: {data.get('error_message', '')[:200]}")
    if status != "OK":
        return {"status": status}
    results = data.get("results", [])
    if len(results) < 2:
        return {"status": "INVALID_REQUEST"}
    return {
        "status": "OK",
        "village_elev_m": float(results[0]["elevation"]),
        "district_elev_m": float(results[1]["elevation"]),
    }


# --------------------------------------------------------------------------- #
# Retry / backoff (transient'ler için, köy bazında)                           #
# --------------------------------------------------------------------------- #
def _with_retry(fn, *, koy_id, label, max_attempts=5, base_delay=2.0, max_delay=90.0):
    """fn'i transient hatalarda exponential backoff + jitter ile dener.
    StopPipeline ve dönen-status (NO_RETRY) yukarı geçer; retry edilmez."""
    last = None
    for attempt in range(max_attempts):
        try:
            return fn()
        except TransientError as e:
            last = e
            if attempt < max_attempts - 1:
                delay = min(base_delay * 2 ** attempt, max_delay) + random.uniform(0, 1)
                print(
                    f"  retry {attempt + 1}/{max_attempts} koy={koy_id} {label} "
                    f"({e}) {delay:.1f}s",
                    flush=True,
                )
                time.sleep(delay)
    raise last


# --------------------------------------------------------------------------- #
# Tek köy işleme                                                              #
# --------------------------------------------------------------------------- #
def _empty_metrics() -> dict:
    """OK olmayan köyler için NaN/None metrik bloğu."""
    return {
        "route_distance_m": float("nan"),
        "duration_s": pd.NA,
        "duration_in_traffic_s": pd.NA,
        "circuity": float("nan"),
        "village_elev_m": float("nan"),
        "district_elev_m": float("nan"),
        "elev_diff_m": float("nan"),
        "avg_slope_pct": float("nan"),
        "polyline": None,
    }


def process_village(r, departure_iso: str, api_key: str) -> dict:
    """Bir köyü işle → SCHEMA_COLS uyumlu dict. StopPipeline yukarı kaçar."""
    koy_id = str(r.koy_id)
    gc_m = haversine_m(r.koy_lat, r.koy_lon, r.ilce_center_lat, r.ilce_center_lon)

    row = {
        "koy_id": koy_id,
        "gc_distance_m": gc_m,
        "departure_time_used": departure_iso,
        "fetched_at": datetime.now(timezone.utc).isoformat(),
        **_empty_metrics(),
    }

    dir_res = _with_retry(
        lambda: fetch_route(
            r.koy_lat, r.koy_lon, r.ilce_center_lat, r.ilce_center_lon, departure_iso, api_key
        ),
        koy_id=koy_id,
        label="routes",
    )
    if dir_res["status"] != "OK":
        row["api_status"] = dir_res["status"]
        return row

    route_m = dir_res["route_distance_m"]
    row["route_distance_m"] = route_m
    row["duration_s"] = dir_res["duration_s"] if dir_res["duration_s"] is not None else pd.NA
    row["duration_in_traffic_s"] = (
        dir_res["duration_in_traffic_s"] if dir_res["duration_in_traffic_s"] is not None else pd.NA
    )
    row["circuity"] = route_m / gc_m if gc_m > 0 else float("nan")
    row["polyline"] = dir_res["polyline"]

    elev_res = _with_retry(
        lambda: fetch_elevation(
            r.koy_lat, r.koy_lon, r.ilce_center_lat, r.ilce_center_lon, api_key
        ),
        koy_id=koy_id,
        label="elevation",
    )
    if elev_res["status"] != "OK":
        # Route var ama yükseklik yok — kısmi sonuç; status bunu işaretler.
        row["api_status"] = f"OK_DIR/ELEV_{elev_res['status']}"
        return row

    v_elev = elev_res["village_elev_m"]
    d_elev = elev_res["district_elev_m"]
    elev_diff = v_elev - d_elev
    row["village_elev_m"] = v_elev
    row["district_elev_m"] = d_elev
    row["elev_diff_m"] = elev_diff
    # Kaba yaklaşım: |yükseklik farkı| / yol mesafesi. Polyline-sampled slope v2'ye.
    row["avg_slope_pct"] = abs(elev_diff) / route_m * 100 if route_m > 0 else float("nan")
    row["api_status"] = "OK"
    return row


# --------------------------------------------------------------------------- #
# Parquet checkpoint / resume                                                 #
# --------------------------------------------------------------------------- #
def _to_frame(rows: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame(rows, columns=SCHEMA_COLS)
    # Nullable int dtype'lar: duration kolonları NaN içerebilir.
    df["duration_s"] = df["duration_s"].astype("Int64")
    df["duration_in_traffic_s"] = df["duration_in_traffic_s"].astype("Int64")
    df["koy_id"] = df["koy_id"].astype(str)
    return df


def save_parquet(rows: list[dict], path: Path) -> None:
    df = _to_frame(rows)
    tmp = path.with_suffix(path.suffix + ".tmp")
    df.to_parquet(tmp, engine="pyarrow", index=False)
    os.replace(tmp, path)  # atomik: yarım dosya bırakma


def load_processed(path: Path) -> tuple[list[dict], set]:
    """Mevcut parquet'i yükle. Sadece api_status=OK olanlar 'işlenmiş' sayılır
    (ZERO_RESULTS/transient-fail satırları resume'da yeniden denenir)."""
    if not path.exists():
        return [], set()
    df = pd.read_parquet(path)
    rows = df.to_dict("records")
    done = {str(rr["koy_id"]) for rr in rows if rr.get("api_status") == "OK"}
    return rows, done


# --------------------------------------------------------------------------- #
# Ana akış                                                                    #
# --------------------------------------------------------------------------- #
def main() -> int:
    ap = argparse.ArgumentParser(description="Köy → ilçe erişim-süresi pipeline (Faz 0)")
    ap.add_argument("--input", required=True, help="CSV: koy_id,koy_lat,koy_lon,ilce_id,ilce_center_lat,ilce_center_lon")
    ap.add_argument("--output", required=True, help="Çıktı parquet yolu")
    ap.add_argument(
        "--departure-time",
        required=True,
        help='Yerel TR saati, offsetli ISO (orn. 2026-06-01T12:00:00+03:00)',
    )
    ap.add_argument("--limit", type=int, default=None, help="İlk N köy")
    ap.add_argument("--checkpoint-every", type=int, default=50)
    ap.add_argument(
        "--no-resume", action="store_true", help="Mevcut parquet'i yok say, baştan işle"
    )
    args = ap.parse_args()

    # --departure-time'ı erkenden doğrula (offset var mı, gelecekte mi).
    try:
        dep_dt, _ = _parse_departure(args.departure_time)
    except ValueError as e:
        print(f"HATA: {e}", file=sys.stderr)
        return 2
    if dep_dt <= datetime.now(timezone.utc):
        print(
            f"HATA: --departure-time gelecekte olmalı (TRAFFIC_AWARE geçmiş zamanı "
            f"reddeder). Alınan: {args.departure_time}",
            file=sys.stderr,
        )
        return 2

    df_in = pd.read_csv(args.input, dtype={"koy_id": str, "ilce_id": str})
    missing = [c for c in INPUT_COLS if c not in df_in.columns]
    if missing:
        print(f"HATA: girdi CSV'sinde eksik kolon(lar): {missing}", file=sys.stderr)
        return 2

    # İlçe merkez koordinatı eksikse açık hata (brief: kullanıcı sağlar).
    bad = df_in[df_in["ilce_center_lat"].isna() | df_in["ilce_center_lon"].isna()]
    if not bad.empty:
        ids = ", ".join(bad["koy_id"].astype(str).head(10))
        print(
            f"HATA: {len(bad)} köyde ilçe merkez koordinatı (ilce_center_lat/lon) yok: {ids}"
            + (" ..." if len(bad) > 10 else "")
            + "\nBu pipeline ilçe geocode etmez; koordinatları girdi CSV'sinde sağlayın.",
            file=sys.stderr,
        )
        return 2

    if args.limit:
        df_in = df_in.head(args.limit)

    api_key = os.environ.get("GOOGLE_MAPS_API_KEY")
    if not api_key:
        print("HATA: GOOGLE_MAPS_API_KEY tanımlı değil", file=sys.stderr)
        return 2

    out_path = Path(args.output)
    rows, processed = ([], set()) if args.no_resume else load_processed(out_path)
    if processed:
        print(f"Resume: {len(processed)} köy zaten OK, atlanıyor.")
    # Resume'da yeniden denenecek (OK olmayan) eski satırları düşür; yenisi eklenecek.
    if not args.no_resume and rows:
        rows = [rr for rr in rows if str(rr["koy_id"]) in processed]

    new_since_ckpt = 0
    failed: list[tuple] = []
    total = len(df_in)

    for i, r in enumerate(df_in.itertuples(index=False), start=1):
        koy_id = str(r.koy_id)
        if koy_id in processed:
            continue
        print(f"[{i}/{total}] koy={koy_id}", flush=True)
        try:
            row = process_village(r, args.departure_time, api_key)
        except StopPipeline as e:
            print(f"\nDURDURULDU (kota/yetki): {e}", file=sys.stderr)
            save_parquet(rows, out_path)
            print(f"Ara kayıt yazıldı: {len(rows)} satır -> {out_path}", file=sys.stderr)
            return 3
        except TransientError as e:  # retry tükendi
            failed.append((koy_id, str(e)[:200]))
            print(f"  başarısız (retry tükendi): {e}", file=sys.stderr)
            continue

        rows.append(row)
        if row["api_status"] == "OK":
            processed.add(koy_id)
            print(
                f"  -> dur={row['duration_s']}s route={row['route_distance_m']:.0f}m "
                f"circ={row['circuity']:.2f} slope={row['avg_slope_pct']:.1f}%",
                flush=True,
            )
        else:
            print(f"  -> api_status={row['api_status']} (metrikler NaN)", flush=True)
        new_since_ckpt += 1
        if new_since_ckpt >= args.checkpoint_every:
            save_parquet(rows, out_path)
            new_since_ckpt = 0
            print(f"  [checkpoint] {len(rows)} satır -> {out_path}", flush=True)

    save_parquet(rows, out_path)
    ok = sum(1 for rr in rows if rr["api_status"] == "OK")
    print(f"\nTamam: {len(rows)} satır ({ok} OK) -> {out_path}")
    if failed:
        print(
            f"Transient retry tükenen {len(failed)} köy (parquet'e yazılmadı, "
            f"sonraki çalıştırmada resume eder): "
            + ", ".join(k for k, _ in failed[:10]),
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
