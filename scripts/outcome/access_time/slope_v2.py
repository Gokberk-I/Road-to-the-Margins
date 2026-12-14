#!/usr/bin/env python3
"""
v2 slope: rota boyunca örneklenmiş eğim profili (access_time pilotunun eki).

access_time.py'ın kaba uçtan-uca eğimi (|net Δyükseklik| / mesafe) arazi
profilini taşımaz; uzun bir düz-sonra-dik rota ile düzgün yokuş aynı kaba
değeri verebilir. Bu script her rotanın `polyline`'ını DECODE eder, vertex'leri
Elevation API'den (locations batch) yükseklikle eşler ve segment-bazlı gerçek
tırmanış metriklerini çıkarır (toplam iniş+çıkış, segment eğim dağılımı).

Neden path=enc: değil: Elevation `path` modunun vertex/karmaşıklık limiti var;
uzun rotalar (~27 km+) INVALID_REQUEST veriyor — ki en yüksek sinyalli köyler
bunlar. Decode + locations yaklaşımı limiti aşar ve segment mesafelerini
haversine ile gerçek ölçer (eşit-aralık varsayımından daha doğru).

Amaç: erişim-süresi regresyonunda geometri kontrolünü güçlendirmek. Süre ~ km +
mean_abs_grade_pct + circuity kontrolünden sonra residual hayatta kalırsa, o
residual yol kalitesi proxy'sine daha yakın olur (arazi-artefaktından arınmış).

Kullanım:
    export GOOGLE_MAPS_API_KEY=...
    python slope_v2.py --input access_v1.parquet --output access_v1_slope.parquet

Çıktı, koy_id üzerinden access parquet'ine join edilir (ayrı dosya — orijinali
bozmaz). Yalnızca api_status=OK ve polyline'ı dolu satırlar işlenir.
"""

from __future__ import annotations

import argparse
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

# access_time importable (top-level side-effect yok, main __main__ guard'lı).
# Retry/backoff, hata sınıfları, Elevation URL, haversine ve stop-status'lar.
import access_time as at

# Decode edilen vertex'ler bu kapağı aşarsa eşit-index stride ile seyreltilir
# (Elevation locations limiti 512 + URL uzunluğu güvenliği). 256 vertex bir
# 75 km rotada ~290 m çözünürlük verir — eğim profili için yeterli.
MAX_POINTS = 256
# Elevation locations çağrısı başına nokta (URL uzunluğunu güvende tut).
ELEV_BATCH = 200
# Eğim istatistikleri için minimum segment uzunluğu: çok kısa segmentlerde
# (viraj vertex'leri, birkaç metre) yükseklik gürültüsü sahte dik eğim üretir.
MIN_SEG_M = 30.0

OUT_COLS = [
    "koy_id",
    "n_points",
    "elev_min_m",
    "elev_max_m",
    "elev_gain_m",
    "elev_loss_m",
    "mean_abs_grade_pct",
    "max_grade_pct",
    "std_grade_pct",
    "slope_status",
    "fetched_at",
]

# Elevation'a özgü, retry edilmeyen ama durdurmayan status'lar (köy yazılır, NaN).
ELEV_NO_RETRY = {"INVALID_REQUEST", "DATA_NOT_AVAILABLE"}
# Durdurucu: kota/günlük limit/yetki (access_time.STOP_STATUS'a OVER_DAILY ekle).
ELEV_STOP = at.STOP_STATUS | {"OVER_DAILY_LIMIT"}


def decode_polyline(enc: str) -> list[tuple[float, float]]:
    """Google encoded polyline → [(lat, lon), ...] (precision 1e5, standart)."""
    coords, index, lat, lng, length = [], 0, 0, 0, len(enc)
    while index < length:
        for is_lat in (True, False):
            result, shift = 0, 0
            while True:
                b = ord(enc[index]) - 63
                index += 1
                result |= (b & 0x1F) << shift
                shift += 5
                if b < 0x20:
                    break
            d = ~(result >> 1) if (result & 1) else (result >> 1)
            if is_lat:
                lat += d
            else:
                lng += d
        coords.append((lat * 1e-5, lng * 1e-5))
    return coords


def _subsample(points: list, cap: int) -> list:
    """Vertex sayısı cap'i aşarsa uçları koruyarak eşit-index stride ile seyrelt."""
    n = len(points)
    if n <= cap:
        return points
    idx = np.linspace(0, n - 1, cap).round().astype(int)
    idx = sorted(set(idx.tolist()))
    return [points[i] for i in idx]


def fetch_elevations(points: list[tuple[float, float]], api_key: str) -> dict:
    """Vertex'lerin yüksekliklerini Elevation `locations` ile (batch'li) çek."""
    elevs: list[float] = []
    for start in range(0, len(points), ELEV_BATCH):
        chunk = points[start:start + ELEV_BATCH]
        loc = "|".join(f"{lat},{lon}" for lat, lon in chunk)
        data = at._get_json(at.ELEVATION_URL, {"locations": loc, "key": api_key})
        status = data.get("status", "UNKNOWN")
        if status in ELEV_STOP:
            raise at.StopPipeline(
                f"Elevation {status}: {data.get('error_message', '')[:200]}"
            )
        if status != "OK":
            return {"status": status}
        results = data.get("results", [])
        if len(results) != len(chunk):
            return {"status": "INVALID_REQUEST"}
        elevs.extend(float(r["elevation"]) for r in results)
    return {"status": "OK", "elevations": elevs}


def slope_metrics(points: list[tuple[float, float]], elevations: list[float]) -> dict:
    """Vertex yükseklikleri + gerçek segment mesafelerinden eğim profili.

    mean_abs_grade_pct = Σ|Δyükseklik| / Σmesafe × 100 (toplam dikey değişim/
    uzunluk; net değil — düz+dik ile düzgün yokuşu ayırır). max/std yalnız
    MIN_SEG_M üstü segmentlerde (kısa-segment gürültüsünü dışla)."""
    elev = np.asarray(elevations, dtype=float)
    pts = np.asarray(points, dtype=float)
    seg = np.array([
        at.haversine_m(pts[i, 0], pts[i, 1], pts[i + 1, 0], pts[i + 1, 1])
        for i in range(len(pts) - 1)
    ])
    delev = np.diff(elev)
    total_dist = seg.sum()
    big = seg >= MIN_SEG_M  # eğim istatistiği için anlamlı segmentler
    grades = np.abs(delev[big]) / seg[big] * 100.0 if big.any() else np.array([0.0])
    return {
        "n_points": int(len(pts)),
        "elev_min_m": float(elev.min()),
        "elev_max_m": float(elev.max()),
        "elev_gain_m": float(delev[delev > 0].sum()),
        "elev_loss_m": float(-delev[delev < 0].sum()),
        "mean_abs_grade_pct": float(np.abs(delev).sum() / total_dist * 100.0)
        if total_dist > 0 else float("nan"),
        "max_grade_pct": float(grades.max()),
        "std_grade_pct": float(grades.std()),
    }


def _empty_metrics() -> dict:
    return {
        "n_points": pd.NA,
        "elev_min_m": float("nan"),
        "elev_max_m": float("nan"),
        "elev_gain_m": float("nan"),
        "elev_loss_m": float("nan"),
        "mean_abs_grade_pct": float("nan"),
        "max_grade_pct": float("nan"),
        "std_grade_pct": float("nan"),
    }


def _to_frame(rows: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame(rows, columns=OUT_COLS)
    df["koy_id"] = df["koy_id"].astype(str)
    df["n_points"] = df["n_points"].astype("Int64")
    return df


def save_parquet(rows: list[dict], path: Path) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    _to_frame(rows).to_parquet(tmp, engine="pyarrow", index=False)
    os.replace(tmp, path)


def load_processed(path: Path) -> tuple[list[dict], set]:
    if not path.exists():
        return [], set()
    df = pd.read_parquet(path)
    rows = df.to_dict("records")
    done = {str(r["koy_id"]) for r in rows if r.get("slope_status") == "OK"}
    return rows, done


def process_row(koy_id, polyline, api_key) -> dict:
    row = {"koy_id": str(koy_id), "fetched_at": datetime.now(timezone.utc).isoformat(),
           **_empty_metrics()}
    pts = _subsample(decode_polyline(polyline), MAX_POINTS)
    if len(pts) < 2:
        row["slope_status"] = "DECODE_FAILED"
        return row
    res = at._with_retry(
        lambda: fetch_elevations(pts, api_key),
        koy_id=koy_id,
        label="elev_loc",
    )
    if res["status"] != "OK":
        row["slope_status"] = res["status"]
        return row
    row.update(slope_metrics(pts, res["elevations"]))
    row["slope_status"] = "OK"
    return row


def main() -> int:
    ap = argparse.ArgumentParser(description="v2 polyline-sampled slope (access_time eki)")
    ap.add_argument("--input", required=True, help="access_time parquet (koy_id, route_distance_m, polyline, api_status)")
    ap.add_argument("--output", required=True, help="Çıktı slope parquet yolu")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--no-resume", action="store_true")
    args = ap.parse_args()

    api_key = os.environ.get("GOOGLE_MAPS_API_KEY")
    if not api_key:
        print("HATA: GOOGLE_MAPS_API_KEY tanımlı değil", file=sys.stderr)
        return 2

    in_path = Path(args.input)
    if not in_path.exists():
        print(f"HATA: girdi parquet yok: {in_path}", file=sys.stderr)
        return 2
    df_in = pd.read_parquet(in_path)
    need = {"koy_id", "route_distance_m", "polyline", "api_status"}
    missing = need - set(df_in.columns)
    if missing:
        print(f"HATA: girdi parquet'te eksik kolon(lar): {sorted(missing)}", file=sys.stderr)
        return 2

    # Yalnızca rota başarılı + polyline dolu satırlar slope'a uygun.
    df_in = df_in[(df_in["api_status"] == "OK") & df_in["polyline"].notna()].copy()
    df_in["koy_id"] = df_in["koy_id"].astype(str)
    if args.limit:
        df_in = df_in.head(args.limit)

    out_path = Path(args.output)
    rows, processed = ([], set()) if args.no_resume else load_processed(out_path)
    if not args.no_resume and rows:
        rows = [r for r in rows if str(r["koy_id"]) in processed]
    if processed:
        print(f"Resume: {len(processed)} köy zaten OK, atlanıyor.")

    total = len(df_in)
    new_since_ckpt = 0
    for i, r in enumerate(df_in.itertuples(index=False), start=1):
        koy_id = str(r.koy_id)
        if koy_id in processed:
            continue
        print(f"[{i}/{total}] koy={koy_id}", flush=True)
        try:
            row = process_row(koy_id, r.polyline, api_key)
        except at.StopPipeline as e:
            print(f"\nDURDURULDU (kota/yetki): {e}", file=sys.stderr)
            save_parquet(rows, out_path)
            print(f"Ara kayıt: {len(rows)} satır -> {out_path}", file=sys.stderr)
            return 3
        except at.TransientError as e:
            print(f"  başarısız (retry tükendi): {e}", file=sys.stderr)
            continue
        rows.append(row)
        if row["slope_status"] == "OK":
            processed.add(koy_id)
            print(f"  -> mean|grade|={row['mean_abs_grade_pct']:.1f}% "
                  f"max={row['max_grade_pct']:.1f}% gain={row['elev_gain_m']:.0f}m "
                  f"n={row['n_points']}", flush=True)
        else:
            print(f"  -> slope_status={row['slope_status']} (NaN)", flush=True)
        new_since_ckpt += 1
        if new_since_ckpt >= 50:
            save_parquet(rows, out_path)
            new_since_ckpt = 0
            print(f"  [checkpoint] {len(rows)} satır -> {out_path}", flush=True)

    save_parquet(rows, out_path)
    ok = sum(1 for r in rows if r["slope_status"] == "OK")
    print(f"\nTamam: {len(rows)} satır ({ok} OK) -> {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
