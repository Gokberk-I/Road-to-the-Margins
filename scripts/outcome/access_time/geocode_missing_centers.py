#!/usr/bin/env python3
"""Eksik ilçe merkezlerini NOMINATIM ile çek (Google Geocoding kapalı). Resume'lu.
Çıktı: kurt_extra_centers.csv (nil,nilce,k_il,k_ilce,ilce_lat,ilce_lon)"""
import sys, time, os
from pathlib import Path
import requests, pandas as pd
sys.path.insert(0, str(Path("vote").resolve()))
from build_vote_match import norm

URL = "https://nominatim.openstreetmap.org/search"
HDR = {"User-Agent": "alevi-yol-research/1.0 (academic)"}
OUT = "kurt_extra_centers.csv"


def geocode(q):
    try:
        r = requests.get(URL, params={"q": q, "format": "json", "limit": 1, "countrycodes": "tr"},
                         headers=HDR, timeout=20)
        j = r.json()
        if j:
            return float(j[0]["lat"]), float(j[0]["lon"])
    except Exception:
        pass
    return None, None


def main():
    m = pd.read_csv("kurt_vote_scoped.csv")
    mix = m[m.scope].drop_duplicates(["nil", "nilce"])[["il", "ilce", "nil", "nilce"]]
    cen = pd.read_csv("ilce_merkezleri_genis.csv")
    have = set(zip(cen.k_il.map(norm), cen.k_ilce.map(norm)))
    miss = mix[~mix.apply(lambda r: (r.nil, r.nilce) in have, axis=1)].copy()

    done = {}
    if os.path.exists(OUT):
        prev = pd.read_csv(OUT)
        done = {(r.nil, r.nilce): r for r in prev.itertuples()}
    rows = list(pd.read_csv(OUT).to_dict("records")) if os.path.exists(OUT) else []
    todo = miss[~miss.apply(lambda r: (r.nil, r.nilce) in done, axis=1)]
    print(f"eksik: {len(miss)} | kalan: {len(todo)}")

    for r in todo.itertuples():
        ilce = str(r.ilce).strip()
        q = f"{r.il}, Türkiye" if ilce.lower() in ("merkez", "nan", "") else f"{ilce}, {r.il}, Türkiye"
        lat, lon = geocode(q)
        print(f"  {r.il:<12} {ilce:<16} -> {'%.4f,%.4f'%(lat,lon) if lat else 'FAIL'}", flush=True)
        if lat:
            rows.append({"nil": r.nil, "nilce": r.nilce, "k_il": r.il, "k_ilce": ilce,
                         "ilce_lat": lat, "ilce_lon": lon})
            pd.DataFrame(rows).to_csv(OUT, index=False)  # checkpoint
        time.sleep(1.1)
    print(f"\ntoplam geocoded: {len(rows)}/{len(miss)} -> {OUT}")


if __name__ == "__main__":
    raise SystemExit(main())
