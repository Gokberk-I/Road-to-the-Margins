#!/usr/bin/env python3
"""
nisanyan_alevi.py — Nişanyan Index Anatolicus'tan Alevi-etiketli yerleşimleri çek.

Kaynak site (yeni): https://www.nisanyanyeradlari.com  (eski nisanyanmap.com → 301)
Site bir SvelteKit SPA + MapLibre/PMTiles harita; ham HTML scrape EDİLMEZ.
Veri arkadaki tRPC API'sinden gelir:

    GET https://www.nisanyanyeradlari.com/api/trpc/location.getLocations
        ?batch=1&input=<superjson-encoded>

Probe ile çözülen sorgu (community.after = "Alevi" alt-string eşleşmesi):
    {"0":{"json":{"kind":"standard","input":{
        "type":"attribute","attributeType":"communities.after",
        "orderBy":"name","sort":"asc","skip":<N>,
        "value":{"name":"Alevi","country":"All"}}}}}

  - Eski URL parametresi ?eth2=al ARTIK GEÇERSİZ (yeni sitede yok); yeni codec:
    ?t=m&ty=Alevi  →  ty = communities.after, t=m = attribute araması.
  - Yanıt: {locations:[...250...], totalCount:3844, bounds:[...], error:null}
  - Her location: name, oldNames[], subdivisions{province,district,...},
    coordinates [lon,lat], communities{before,after}, tribes{before,after},
    locationType, note, userNotes. (_id bu sorguda null gelir.)
  - Sayfalama: "skip" aslında SAYFA İNDEKSİ'dir (offset değil!). skip=0,1,2,…
    her biri 250'lik sayfa. 3844 kayıt → skip 0..15 (son sayfa 94 kayıt),
    skip=16 boş döner.

Çıktı:
    cikti/tam/nisanyan_alevi.csv   (kolonlar aşağıda)
    cikti/tam/nisanyan_pages.jsonl (her sayfa ham JSON — resume cache)

CSV kolonları:
    nisanyan_id, modern_ad, eski_adlar, il, ilce, lat, lon,
    etnik_etiket, ek_etiketler, url, scraped_at
  (eski_adlar / ek_etiketler "; " ile join'li tek string.)

Bağımlılık YOK (sadece stdlib). Playwright gerekmez — saf HTTP.

Kullanım (lokalde):
    cd ~/Desktop/alevi-yol
    python3 scripts/scrape/nisanyan_alevi.py

Rate limit: 1.5 sn/sayfa (politik). User-Agent dürüst: academic, contact.
"""

from __future__ import annotations

import csv
import json
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

# ───────────────────────── Konfigürasyon ─────────────────────────

ROOT = Path(__file__).resolve().parents[2]
TAM_DIR = ROOT / "cikti" / "tam"
OUT_CSV = TAM_DIR / "nisanyan_alevi.csv"
PAGES_JSONL = TAM_DIR / "nisanyan_pages.jsonl"

BASE = "https://www.nisanyanyeradlari.com"
TRPC_URL = BASE + "/api/trpc/location.getLocations"
USER_AGENT = "alevi-yol-research/0.1 (academic; contact: gokberkiba@gmail.com)"

# community.after içinde bu alt-string'i arar (site filtresiyle birebir).
COMMUNITY_QUERY = "Alevi"
COUNTRY = "All"            # site varsayılanı; Türkiye dışı birkaç kayıt da gelebilir
PAGE_SIZE = 250           # server-side sabit
RATE_LIMIT_S = 1.5
TIMEOUT = 30
MAX_RETRIES = 3
BACKOFF_BASE_S = 5
CF_BACKOFF_S = 30         # 429/503 görünce

CSV_COLS = [
    "nisanyan_id", "modern_ad", "eski_adlar", "il", "ilce", "lat", "lon",
    "etnik_etiket", "ek_etiketler", "url", "scraped_at",
]


# ───────────────────────── Yardımcılar ─────────────────────────


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def build_input(skip: int) -> str:
    payload = {
        "0": {
            "json": {
                "kind": "standard",
                "input": {
                    "type": "attribute",
                    "attributeType": "communities.after",
                    "orderBy": "name",
                    "sort": "asc",
                    "skip": skip,  # NOT: sayfa indeksi (0,1,2,…), offset değil
                    "value": {"name": COMMUNITY_QUERY, "country": COUNTRY},
                },
            }
        }
    }
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":"))


def fetch_page(skip: int) -> dict:
    """Tek sayfa getir; tRPC json payload'unu (locations/totalCount/...) döndür."""
    qs = urllib.parse.urlencode({"batch": "1", "input": build_input(skip)})
    url = f"{TRPC_URL}?{qs}"
    req = urllib.request.Request(url, headers={
        "User-Agent": USER_AGENT,
        "Accept": "application/json",
    })
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            with urllib.request.urlopen(req, timeout=TIMEOUT) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            return data[0]["result"]["data"]["json"]
        except urllib.error.HTTPError as e:
            if e.code in (429, 503):
                print(f"  [skip={skip}] {e.code} → {CF_BACKOFF_S}s bekle "
                      f"(deneme {attempt})", file=sys.stderr)
                time.sleep(CF_BACKOFF_S)
            elif attempt < MAX_RETRIES:
                time.sleep(BACKOFF_BASE_S * (2 ** (attempt - 1)))
            else:
                raise
        except (urllib.error.URLError, TimeoutError, KeyError,
                json.JSONDecodeError) as e:
            if attempt < MAX_RETRIES:
                time.sleep(BACKOFF_BASE_S * (2 ** (attempt - 1)))
            else:
                raise RuntimeError(f"skip={skip} {MAX_RETRIES} denemede başarısız: {e!r}")
    raise RuntimeError(f"skip={skip} ulaşılamadı")


# ───────────────────────── Parse ─────────────────────────


def _community_items(node: dict | None) -> list[str]:
    if not node:
        return []
    out = []
    for it in (node.get("items") or []):
        if isinstance(it, dict):
            v = it.get("tr") or it.get("en")
        else:
            v = it
        if v:
            out.append(str(v))
    return out


def parse_location(loc: dict) -> dict:
    name = loc.get("name") or ""
    sub = loc.get("subdivisions") or {}
    il = sub.get("province") or ""
    ilce = sub.get("district") or ""

    coords = loc.get("coordinates") or []
    lon = coords[0] if len(coords) >= 2 else ""
    lat = coords[1] if len(coords) >= 2 else ""

    comm = loc.get("communities") or {}
    after_items = _community_items(comm.get("after"))
    before_items = _community_items(comm.get("before"))

    trb = (loc.get("tribes") or {}).get("after") or {}
    tribe_items = [t for t in (trb.get("items") or []) if t]

    old = []
    for on in (loc.get("oldNames") or []):
        nm = on.get("name") if isinstance(on, dict) else None
        if nm:
            old.append(nm)

    ltype = ((loc.get("locationType") or {}).get("name") or {}).get("tr") or ""

    # ek_etiketler: tarihsel cemaat, aşiret, yerleşim tipi, partOf, alt-ilçe
    ek = []
    if before_items:
        ek.append("önce:" + ",".join(before_items))
    if tribe_items:
        ek.append("aşiret:" + ",".join(tribe_items))
    if ltype:
        ek.append("tip:" + ltype)
    if sub.get("partOf"):
        ek.append("bağlı:" + sub["partOf"])
    if sub.get("subdistrict"):
        ek.append("bucak:" + sub["subdistrict"])

    # _id null geldiği için sentetik kimlik
    nid = loc.get("_id") or f"{name}|{il}|{ilce}|{lat},{lon}"

    return {
        "nisanyan_id": nid,
        "modern_ad": name,
        "eski_adlar": "; ".join(old),
        "il": il,
        "ilce": ilce,
        "lat": lat,
        "lon": lon,
        "etnik_etiket": "; ".join(after_items),
        "ek_etiketler": "; ".join(ek),
        "url": f"{BASE}/?t=q&y={urllib.parse.quote(name)}&ul=T%C3%BCrkiye",
        "scraped_at": now_iso(),
    }


# ───────────────────────── Cache (resume) ─────────────────────────


def load_done_skips() -> dict[int, list]:
    """Daha önce çekilmiş sayfaları {skip: locations} olarak yükle."""
    done: dict[int, list] = {}
    if not PAGES_JSONL.exists():
        return done
    with PAGES_JSONL.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                d = json.loads(line)
                done[int(d["skip"])] = d.get("locations") or []
            except (json.JSONDecodeError, KeyError, ValueError):
                continue
    return done


def append_page(skip: int, locations: list) -> None:
    PAGES_JSONL.parent.mkdir(parents=True, exist_ok=True)
    with PAGES_JSONL.open("a", encoding="utf-8") as f:
        f.write(json.dumps({"skip": skip, "locations": locations,
                            "fetched_at": now_iso()}, ensure_ascii=False) + "\n")


# ───────────────────────── main ─────────────────────────


def main() -> None:
    TAM_DIR.mkdir(parents=True, exist_ok=True)
    done = load_done_skips()
    if done:
        print(f"Cache: {len(done)} sayfa mevcut (atlanacak).", file=sys.stderr)

    # İlk sayfa: totalCount öğren
    if 0 in done:
        first = {"locations": done[0], "totalCount": None}
    else:
        first = fetch_page(0)
        append_page(0, first.get("locations") or [])
        time.sleep(RATE_LIMIT_S)
    total = first.get("totalCount")
    pages_loc = {0: first.get("locations") or done.get(0, [])}

    if total is None:
        # cache-only resume: totalCount yok; bilinen son sayfa indeksinden türet
        n_pages = (max(done) + 1) if done else 1
    else:
        n_pages = (total + PAGE_SIZE - 1) // PAGE_SIZE
    print(f"totalCount={total} → {n_pages} sayfa (sayfa boyu {PAGE_SIZE})",
          file=sys.stderr)

    for skip in range(1, n_pages):  # skip = sayfa indeksi (0 zaten çekildi)
        if skip in done:
            pages_loc[skip] = done[skip]
            continue
        page = fetch_page(skip)
        locs = page.get("locations") or []
        append_page(skip, locs)
        pages_loc[skip] = locs
        print(f"[{skip + 1}/{n_pages}] skip={skip} → {len(locs)} kayıt "
              f"(toplam yüklü {sum(len(v) for v in pages_loc.values())})",
              file=sys.stderr)
        if not locs:
            break
        time.sleep(RATE_LIMIT_S)

    # CSV: tüm sayfalardaki kayıtları parse et + dedup
    seen: set[str] = set()
    rows: list[dict] = []
    for skip in sorted(pages_loc):
        for loc in pages_loc[skip]:
            row = parse_location(loc)
            key = row["nisanyan_id"]
            if key in seen:
                continue
            seen.add(key)
            rows.append(row)

    with OUT_CSV.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CSV_COLS)
        w.writeheader()
        w.writerows(rows)

    print(f"\n=== BİTTİ ===")
    print(f"Benzersiz yerleşim: {len(rows)}")
    print(f"CSV:   {OUT_CSV}")
    print(f"Cache: {PAGES_JSONL}")


if __name__ == "__main__":
    main()
