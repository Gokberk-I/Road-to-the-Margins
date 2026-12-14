#!/usr/bin/env python3
"""
nominatim_geocode.py — Tüm Kenanoğlu kayıtlarını OSM Nominatim ile geocode et.

Input: cikti/tam/kenanoglu_nvi_eslesme.csv (4487 kayıt; NVI eşleşmesi varsa onu kullan)
Output: cikti/tam/kenanoglu_geocoded_nominatim.csv

Strateji:
  - NVI eşleşeni varsa query: "{bilesen_adi}, {nvi_ilce_adi}, {il_norm}, Türkiye"
  - MISS varsa query: "{koy_ham}, {ilce_ham}, {il_norm}, Türkiye"
  - Trial 1 başarısız → suffix temizlenmiş daha kısa sorgu

Cache: cikti/tam/nominatim_cache.jsonl (her satır = bir query + raw response).
  Tekrar çalıştırıldığında cache'ten okur, sadece eksikleri sorgular.

Rate limit: 1 req/s (Nominatim politik kullanım). 4487 kayıt ~75 dk.
User-Agent: zorunlu, identifying contact içermeli.
"""

import csv
import json
import sys
import time
import math
from pathlib import Path
import urllib.parse
import urllib.request

ROOT = Path(__file__).resolve().parents[2]
IN_PATH = ROOT / "cikti" / "tam" / "kenanoglu_nvi_eslesme.csv"
OUT_PATH = ROOT / "cikti" / "tam" / "kenanoglu_geocoded_nominatim.csv"
CACHE_PATH = ROOT / "cikti" / "tam" / "nominatim_cache.jsonl"

NOMINATIM_URL = "https://nominatim.openstreetmap.org/search"
USER_AGENT = "alevi-yol-research/0.1 (academic; contact: gokberkiba@gmail.com)"
RATE_LIMIT_S = 1.05  # 1 req/s politik + ufak güvenlik payı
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
    """Tek query gönder, en iyi sonucu döndür. Cache'liyse cache döndürür."""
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
        "extratags": 0,
    }
    url = NOMINATIM_URL + "?" + urllib.parse.urlencode(params)
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})

    for attempt in range(MAX_RETRIES):
        try:
            # Rate limit (her gerçek HTTP isteğinden önce)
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
    """Her satır için sırayla denenecek query string'leri (en spesifikten en geneliğe)."""
    il = row["il_norm"]
    queries = []

    if row["match_tier"] in ("A", "B", "C", "D") and row["nvi_bilesen_adi"]:
        # NVI eşleşen: "<KÖY> MAHALLESİ, <İL>, <İLÇE>, Türkiye"
        bilesen = row["nvi_bilesen_adi"]
        ilce = row["nvi_ilce_adi"]
        queries.append(f"{bilesen}, {ilce}, {il}, Türkiye")
        # Suffix'siz fallback
        koy = row["nvi_mahalle_adi"] or row["nvi_koy_adi"]
        if koy:
            queries.append(f"{koy}, {ilce}, {il}, Türkiye")
    else:
        ilce = row["ilce_ham"] or row["ilce_norm"]
        koy_ham = row["koy_ham"].strip()
        koy_low = koy_ham.lower()
        # ÖZEL: koy_ham "Merkez" ise direkt ilçe merkez mahallesi sorgusu
        if koy_low in ("merkez", "merkez mah.", "merkez mahallesi"):
            queries.append(f"Merkez Mahallesi, {ilce}, {il}, Türkiye")
            queries.append(f"{ilce} merkezi, {il}, Türkiye")
        elif koy_ham:
            queries.append(f"{koy_ham}, {ilce}, {il}, Türkiye")
            # Suffix temizliği
            for sfx in [" Mah.", " Mahallesi", " Mahalle", " Köyü", " Beldesi",
                        " Kasabası", " Mezrası"]:
                if koy_low.endswith(sfx.lower()):
                    bare = koy_ham[: -len(sfx)].strip()
                    queries.append(f"{bare}, {ilce}, {il}, Türkiye")
                    break
        # En son ilçe merkezi fallback
        queries.append(f"{ilce}, {il}, Türkiye")

    # Tekrarları kaldır, sırayı koru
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

    out_rows = []
    n_ok = 0
    n_no_result = 0
    n_err = 0

    for i, r in enumerate(rows_in, 1):
        queries = build_queries(r)
        result = None
        for q in queries:
            res = nominatim_query(q, session_state)
            if res.get("status") == "OK" and "lat" in res:
                result = res
                result["query_used"] = q
                break
            elif res.get("status", "").startswith("REQ_ERR"):
                # Network hatası, sonraki fallback'lere geç
                continue
        if result is None:
            # Tüm fallback'ler NO_RESULT döndü, son denenen query'yi raporla
            result = {"status": "NO_RESULT", "query_used": queries[-1] if queries else ""}

        # Çıktı satırı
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
            n_no_result += 1
        else:
            n_err += 1

        if i % 100 == 0:
            cached = session_state["cache_hits"]
            net = i - cached
            print(f"[{i}/{len(rows_in)}] OK={n_ok} no_result={n_no_result} "
                  f"err={n_err} cache_hits={cached} net_req={net}", file=sys.stderr)

    cols = list(out_rows[0].keys())
    with OUT_PATH.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(out_rows)

    print(f"\n=== ÖZET ===")
    print(f"OK: {n_ok}")
    print(f"NO_RESULT: {n_no_result}")
    print(f"REQ_ERR: {n_err}")
    print(f"Cache hits: {session_state['cache_hits']}")
    print(f"Output: {OUT_PATH}")


if __name__ == "__main__":
    main()
