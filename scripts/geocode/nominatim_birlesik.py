#!/usr/bin/env python3
"""
nominatim_birlesik.py — Birleşik Alevi + Kontrol örneklemini Nominatim ile geocode et.

Input: cikti/tam/orneklem_birlesik_S3.csv (11143 NVI kaydı)
Output: cikti/tam/orneklem_geocoded_S3.csv

Tüm kayıtlarda NVI bilgisi var, query daha temiz:
  Trial 1: "{bilesen_adi}, {ilce_adi}, {il_adi}, Türkiye"
  Trial 2: "{mahalle_adi or koy_adi}, {ilce_adi}, {il_adi}, Türkiye"
  Trial 3: "{ilce_adi} merkezi, {il_adi}, Türkiye" (fallback)

Cache: cikti/tam/nominatim_birlesik_cache.jsonl (devam-edilebilir)
Rate limit: 1 req/s. 11143 kayıt = ~3 saat 5 dk lokalde.

Kullanım (lokalde):
    cd ~/Desktop/alevi-yol
    python3 scripts/geocode/nominatim_birlesik.py
"""

import csv
import json
import sys
import time
from pathlib import Path
import urllib.parse
import urllib.request

ROOT = Path(__file__).resolve().parents[2]
IN_PATH = ROOT / "cikti" / "tam" / "orneklem_birlesik_S3.csv"
OUT_PATH = ROOT / "cikti" / "tam" / "orneklem_geocoded_S3.csv"
CACHE_PATH = ROOT / "cikti" / "tam" / "nominatim_birlesik_cache.jsonl"

NOMINATIM_URL = "https://nominatim.openstreetmap.org/search"
USER_AGENT = "alevi-yol-research/0.1 (academic; contact: gokberkiba@gmail.com)"
RATE_LIMIT_S = 1.05
TIMEOUT = 15
MAX_RETRIES = 3


def load_cache():
    cache = {}
    if CACHE_PATH.exists():
        with CACHE_PATH.open(encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                d = json.loads(line)
                cache[d["query"]] = d
    return cache


def append_cache(d):
    CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    with CACHE_PATH.open("a", encoding="utf-8") as f:
        f.write(json.dumps(d, ensure_ascii=False) + "\n")


def nominatim_query(query, session_state):
    cache = session_state["cache"]
    if query in cache:
        session_state["cache_hits"] += 1
        return cache[query]

    params = {
        "q": query,
        "format": "json",
        "limit": 1,
        "countrycodes": "tr",
        "accept-language": "tr",
        "addressdetails": 1,
    }
    url = NOMINATIM_URL + "?" + urllib.parse.urlencode(params)
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})

    for attempt in range(MAX_RETRIES):
        try:
            now = time.monotonic()
            wait = session_state["next_call_at"] - now
            if wait > 0:
                time.sleep(wait)
            session_state["next_call_at"] = time.monotonic() + RATE_LIMIT_S

            with urllib.request.urlopen(req, timeout=TIMEOUT) as resp:
                data = json.loads(resp.read().decode("utf-8"))

            result = {"query": query, "status": "OK", "raw": data}
            if data:
                first = data[0]
                result["lat"] = float(first["lat"])
                result["lon"] = float(first["lon"])
                result["display_name"] = first.get("display_name", "")
                result["class"] = first.get("class", "")
                result["type"] = first.get("type", "")
                result["importance"] = float(first.get("importance", 0))
                result["place_rank"] = int(first.get("place_rank", -1))
                addr = first.get("address", {})
                result["addr_state"] = addr.get("state") or addr.get("province") or ""
                result["addr_county"] = addr.get("county") or addr.get("district") or ""
                result["addr_town"] = addr.get("town") or addr.get("village") or \
                                     addr.get("hamlet") or addr.get("suburb") or \
                                     addr.get("city_district") or ""
            else:
                result["status"] = "NO_RESULT"

            append_cache(result)
            cache[query] = result
            return result

        except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError) as e:
            if attempt < MAX_RETRIES - 1:
                time.sleep(2 ** attempt)
            else:
                result = {"query": query, "status": f"REQ_ERR_{type(e).__name__}",
                          "raw": str(e)[:200]}
                append_cache(result)
                cache[query] = result
                return result


def build_queries(row):
    """Her NVI kaydı için 3 fallback sorgu."""
    il = row["il_adi"]
    ilce = row["ilce_adi"]
    bilesen = row["bilesen_adi"]
    mahalle = row["mahalle_adi"] or row["koy_adi"]

    queries = []
    if bilesen:
        queries.append(f"{bilesen}, {ilce}, {il}, Türkiye")
    if mahalle and mahalle.lower() != bilesen.lower():
        queries.append(f"{mahalle}, {ilce}, {il}, Türkiye")
    # Suffix-stripped variant
    if bilesen:
        b = bilesen
        for sfx in (" MAHALLESİ", " KÖYÜ", " BELDESİ", " KASABASI", " MEZRASI"):
            if b.upper().endswith(sfx):
                b = b[: -len(sfx)].strip()
                if b and b != mahalle:
                    queries.append(f"{b}, {ilce}, {il}, Türkiye")
                break
    # Son fallback: ilçe merkezi
    queries.append(f"{ilce} merkezi, {il}, Türkiye")

    # Dedup, sıra koru
    seen = set()
    uniq = []
    for q in queries:
        q = q.strip()
        if q and q not in seen:
            uniq.append(q)
            seen.add(q)
    return uniq


def main():
    if not IN_PATH.exists():
        print(f"ERROR: input bulunamadı: {IN_PATH}", file=sys.stderr)
        sys.exit(1)

    rows_in = []
    with IN_PATH.open(encoding="utf-8") as f:
        rows_in = list(csv.DictReader(f))

    session_state = {
        "cache": load_cache(),
        "cache_hits": 0,
        "next_call_at": time.monotonic(),
    }
    print(f"Cache yüklendi: {len(session_state['cache'])} kayıt", file=sys.stderr)
    print(f"Toplam {len(rows_in)} kayıt sorgulanacak", file=sys.stderr)
    print(f"Tahmini süre: {len(rows_in) * RATE_LIMIT_S / 60:.0f} dakika", file=sys.stderr)

    out_rows = []
    n_ok = n_no = n_err = 0

    for i, r in enumerate(rows_in, 1):
        queries = build_queries(r)
        result = None
        for q in queries:
            res = nominatim_query(q, session_state)
            if res.get("status") == "OK" and "lat" in res:
                result = res
                result["query_used"] = q
                break
        if result is None:
            result = {"status": "NO_RESULT", "query_used": queries[-1] if queries else ""}

        out = dict(r)
        out["nm_status"] = result.get("status", "")
        out["nm_lat"] = result.get("lat", "")
        out["nm_lon"] = result.get("lon", "")
        out["nm_display_name"] = result.get("display_name", "")
        out["nm_class"] = result.get("class", "")
        out["nm_type"] = result.get("type", "")
        out["nm_importance"] = result.get("importance", "")
        out["nm_place_rank"] = result.get("place_rank", "")
        out["nm_addr_state"] = result.get("addr_state", "")
        out["nm_addr_county"] = result.get("addr_county", "")
        out["nm_addr_town"] = result.get("addr_town", "")
        out["nm_query_used"] = result.get("query_used", "")
        out_rows.append(out)

        if result.get("status") == "OK":
            n_ok += 1
        elif result.get("status") == "NO_RESULT":
            n_no += 1
        else:
            n_err += 1

        if i % 200 == 0:
            cached = session_state["cache_hits"]
            net = i - cached
            pct = 100 * i / len(rows_in)
            print(f"[{i}/{len(rows_in)} {pct:.1f}%] "
                  f"OK={n_ok} no_result={n_no} err={n_err} "
                  f"cache_hits={cached} net_req={net}", file=sys.stderr)

    cols = list(out_rows[0].keys())
    with OUT_PATH.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(out_rows)

    print(f"\n=== BİTTİ ===")
    print(f"OK: {n_ok} ({100*n_ok/len(rows_in):.1f}%)")
    print(f"NO_RESULT: {n_no}")
    print(f"REQ_ERR: {n_err}")
    print(f"Output: {OUT_PATH}")


if __name__ == "__main__":
    main()
