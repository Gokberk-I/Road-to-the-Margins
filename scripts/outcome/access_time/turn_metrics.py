#!/usr/bin/env python3
"""Viraj (turn/sinüzite) metrikleri — access parquet polyline'larından (API yok).

Her rotanın encoded polyline'ı decode edilir; ardışık segmentlerin forward-azimuth
(bearing) farkları dönüş açısı [0,180]'e normalize edilir.
  turn_deg_per_km = Σ(dönüş açısı) / route_km
  sharp_per_km    = (>45° viraj sayısı) / route_km
route_km = route_distance_m / 1000 (modeldeki km ile aynı taban).

Kullanım:
    python turn_metrics.py --input access_x.parquet --output access_x_turn.parquet
Çıktı: koy_id, n_turns, total_turn_deg, turn_deg_per_km, sharp_per_km, turn_status.
"""
from __future__ import annotations
import argparse, math
import numpy as np, pandas as pd
from pathlib import Path
import slope_v2 as sv  # decode_polyline; access_time'ı import eder (side-effect yok)

OUT_COLS = ["koy_id", "n_turns", "total_turn_deg", "turn_deg_per_km",
            "sharp_per_km", "turn_status"]
SHARP_DEG = 45.0
# Çok kısa segmentlerde bearing gürültülü → bearing yalnız bu uzunluğun üstündeki
# segmentlerden hesaplanır (eğim v2'deki MIN_SEG_M mantığıyla aynı).
MIN_SEG_M = 30.0


def bearing(lat1, lon1, lat2, lon2):
    """Forward azimuth (derece, 0-360), (lat1,lon1)->(lat2,lon2)."""
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dl = math.radians(lon2 - lon1)
    x = math.sin(dl) * math.cos(p2)
    y = math.cos(p1) * math.sin(p2) - math.sin(p1) * math.cos(p2) * math.cos(dl)
    return (math.degrees(math.atan2(x, y)) + 360.0) % 360.0


def turn_profile(pts, route_m):
    """pts=[(lat,lon)...] -> dönüş metrikleri. route_m=modeldeki yol uzunluğu."""
    # Kısa segmentleri ele: ardışık noktalar arası mesafe >= MIN_SEG_M olan
    # kenarlardan bearing dizisi kur (gürültü filtresi).
    bearings = []
    for i in range(len(pts) - 1):
        d = sv.at.haversine_m(pts[i][0], pts[i][1], pts[i + 1][0], pts[i + 1][1])
        if d >= MIN_SEG_M:
            bearings.append(bearing(pts[i][0], pts[i][1], pts[i + 1][0], pts[i + 1][1]))
    if len(bearings) < 2:
        return {"n_turns": 0, "total_turn_deg": 0.0,
                "turn_deg_per_km": 0.0, "sharp_per_km": 0.0}
    b = np.asarray(bearings)
    diff = np.abs(np.diff(b)) % 360.0
    turn = np.where(diff > 180.0, 360.0 - diff, diff)  # [0,180]'e normalize
    km = route_m / 1000.0 if route_m and route_m > 0 else float("nan")
    return {
        "n_turns": int(len(turn)),
        "total_turn_deg": float(turn.sum()),
        "turn_deg_per_km": float(turn.sum() / km) if km and km > 0 else float("nan"),
        "sharp_per_km": float((turn > SHARP_DEG).sum() / km) if km and km > 0 else float("nan"),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()

    d = pd.read_parquet(args.input)
    d = d[(d.api_status == "OK") & d.polyline.notna()].copy()
    d["koy_id"] = d.koy_id.astype(str)

    rows = []
    for r in d.itertuples(index=False):
        try:
            pts = sv.decode_polyline(r.polyline)
        except Exception:
            rows.append({"koy_id": str(r.koy_id), "n_turns": pd.NA,
                         "total_turn_deg": float("nan"), "turn_deg_per_km": float("nan"),
                         "sharp_per_km": float("nan"), "turn_status": "DECODE_FAILED"})
            continue
        if len(pts) < 3:
            rows.append({"koy_id": str(r.koy_id), "n_turns": 0, "total_turn_deg": 0.0,
                         "turn_deg_per_km": 0.0, "sharp_per_km": 0.0, "turn_status": "TOO_SHORT"})
            continue
        m = turn_profile(pts, r.route_distance_m)
        m["koy_id"] = str(r.koy_id)
        m["turn_status"] = "OK"
        rows.append(m)

    out = pd.DataFrame(rows, columns=OUT_COLS)
    out["koy_id"] = out.koy_id.astype(str)
    out["n_turns"] = out["n_turns"].astype("Int64")
    out.to_parquet(args.output, engine="pyarrow", index=False)
    ok = (out.turn_status == "OK").sum()
    print(f"Tamam: {len(out)} satır ({ok} OK) -> {args.output}")
    print(out[out.turn_status == "OK"][["turn_deg_per_km", "sharp_per_km"]].describe().to_string())


if __name__ == "__main__":
    raise SystemExit(main())
