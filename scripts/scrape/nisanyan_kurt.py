#!/usr/bin/env python3
"""
nisanyan_kurt.py — Nişanyan Index Anatolicus'tan KÜRT-etiketli yerleşimleri çek.

`nisanyan_alevi.py`'nin kardeşi: aynı tRPC API, sadece communities.after sorgusu
"Alevi" yerine "Kürt". Amaç: Kürt-Sünni placebo treatment'ı (hakem-zorunlu
"Kürt köylerine baksan benzer fark var mı?" sorusu — bkz. notlar paper v4 §8).

Sorgu (probe ile doğrulandı, 2026-06-08): communities.after substring = "Kürt"
  → totalCount = 13221 ; sayfa boyu 250 → ~53 sayfa (skip = sayfa indeksi).

Etiket taksonomisi (gözlenen): Kürt-Sünni, Kürt-Hanefi, Kürt-Şafii (hepsi Sünni);
  Alevi Kürt / Kürt-Alevi; Zaza-Sünni, Zaza-Alevi. Bir köyün communities.after'ı
  birden çok item taşıyabilir (karışık köyler). Sorgu en az bir "Kürt" item'i
  garanti eder; saf Zaza ayrı sorgu ister.

Çıktı:
    cikti/tam/nisanyan_kurt.csv         (nisanyan_alevi.csv şeması + mezhep sınıf.)
    cikti/tam/nisanyan_kurt_pages.jsonl (ham sayfa cache — resume)

CSV kolonları:
    nisanyan_id, modern_ad, eski_adlar, il, ilce, lat, lon,
    etnik_etiket, etnik_grup, mezhep, kurt_sunni, ek_etiketler, url, scraped_at

  - etnik_etiket : communities.after item'ları ("; " join) — ham, dokunulmamış.
  - etnik_grup   : kurt / zaza / kurt+zaza  (dil-etnik grup, item'lardan türetildi)
  - mezhep       : sunni / alevi / karisik / belirsiz
  - kurt_sunni   : 1 = Sünni (Kürt/Zaza) ve Alevi DEĞİL  → placebo treatment bayrağı

Bağımlılık YOK (stdlib). Rate limit 1.5 sn/sayfa, dürüst UA.

Kullanım:
    cd ~/Desktop/alevi-yol
    python3 scripts/scrape/nisanyan_kurt.py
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
OUT_CSV = TAM_DIR / "nisanyan_kurt.csv"
PAGES_JSONL = TAM_DIR / "nisanyan_kurt_pages.jsonl"

BASE = "https://www.nisanyanyeradlari.com"
TRPC_URL = BASE + "/api/trpc/location.getLocations"
USER_AGENT = "alevi-yol-research/0.1 (academic; contact: gokberkiba@gmail.com)"

COMMUNITY_QUERY = "Kürt"   # communities.after substring (site filtresiyle birebir)
COUNTRY = "All"
PAGE_SIZE = 250
RATE_LIMIT_S = 1.5
TIMEOUT = 30
MAX_RETRIES = 3
BACKOFF_BASE_S = 5
CF_BACKOFF_S = 30

CSV_COLS = [
    "nisanyan_id", "modern_ad", "eski_adlar", "ulke", "il", "ilce", "lat", "lon",
    "etnik_etiket", "etnik_grup", "mezhep", "kurt_sunni", "ek_etiketler",
    "url", "scraped_at",
]

# Mezhep tespiti için anahtar kelimeler (lowercase eşleşme).
_SUNNI_KW = ("sünni", "hanefi", "şafi", "şâfi", "şafii", "sunni")
_ALEVI_KW = ("alevi", "bektaşi", "kızılbaş")


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


# ───────────────────────── Fetch ─────────────────────────


def build_input(skip: int) -> str:
    payload = {"0": {"json": {"kind": "standard", "input": {
        "type": "attribute", "attributeType": "communities.after",
        "orderBy": "name", "sort": "asc", "skip": skip,
        "value": {"name": COMMUNITY_QUERY, "country": COUNTRY},
    }}}}
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":"))


def fetch_page(skip: int) -> dict:
    qs = urllib.parse.urlencode({"batch": "1", "input": build_input(skip)})
    url = f"{TRPC_URL}?{qs}"
    req = urllib.request.Request(url, headers={
        "User-Agent": USER_AGENT, "Accept": "application/json"})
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


# ───────────────────────── Parse + sınıflandırma ─────────────────────────


def _community_items(node: dict | None) -> list[str]:
    if not node:
        return []
    out = []
    for it in (node.get("items") or []):
        v = (it.get("tr") or it.get("en")) if isinstance(it, dict) else it
        if v:
            out.append(str(v))
    return out


def classify(after_items: list[str]) -> tuple[str, str, int]:
    """after item'larından (etnik_grup, mezhep, kurt_sunni) türet."""
    has_kurt = has_zaza = is_sunni = is_alevi = False
    for raw in after_items:
        s = raw.lower()
        item_kurt = "kürt" in s or "kurt" in s
        item_zaza = "zaza" in s
        if not (item_kurt or item_zaza):
            continue  # Ermeni/Türk gibi yan-item'ların mezhebini sayma
        has_kurt = has_kurt or item_kurt
        has_zaza = has_zaza or item_zaza
        if any(k in s for k in _SUNNI_KW):
            is_sunni = True
        if any(k in s for k in _ALEVI_KW):
            is_alevi = True

    if has_kurt and has_zaza:
        grup = "kurt+zaza"
    elif has_zaza:
        grup = "zaza"
    elif has_kurt:
        grup = "kurt"
    else:
        grup = "diger"

    if is_sunni and is_alevi:
        mezhep = "karisik"
    elif is_sunni:
        mezhep = "sunni"
    elif is_alevi:
        mezhep = "alevi"
    else:
        mezhep = "belirsiz"

    kurt_sunni = 1 if (is_sunni and not is_alevi and (has_kurt or has_zaza)) else 0
    return grup, mezhep, kurt_sunni


def parse_location(loc: dict) -> dict:
    name = loc.get("name") or ""
    sub = loc.get("subdivisions") or {}
    ulke = (sub.get("country") or {}).get("tr") or ""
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

    old = [on.get("name") for on in (loc.get("oldNames") or [])
           if isinstance(on, dict) and on.get("name")]

    ltype = ((loc.get("locationType") or {}).get("name") or {}).get("tr") or ""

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

    grup, mezhep, kurt_sunni = classify(after_items)
    nid = loc.get("_id") or f"{name}|{il}|{ilce}|{lat},{lon}"

    return {
        "nisanyan_id": nid,
        "modern_ad": name,
        "eski_adlar": "; ".join(old),
        "ulke": ulke,
        "il": il,
        "ilce": ilce,
        "lat": lat,
        "lon": lon,
        "etnik_etiket": "; ".join(after_items),
        "etnik_grup": grup,
        "mezhep": mezhep,
        "kurt_sunni": kurt_sunni,
        "ek_etiketler": "; ".join(ek),
        "url": f"{BASE}/?t=q&y={urllib.parse.quote(name)}&ul=T%C3%BCrkiye",
        "scraped_at": now_iso(),
    }


# ───────────────────────── Cache (resume) ─────────────────────────


def load_done_skips() -> dict[int, list]:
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

    # totalCount'u HER koşuda canlı öğren (yarım cache'ten doğru n_pages için kritik).
    live0 = fetch_page(0)
    total = live0.get("totalCount")
    if 0 not in done:
        append_page(0, live0.get("locations") or [])
        done[0] = live0.get("locations") or []
        time.sleep(RATE_LIMIT_S)
    pages_loc = {0: done.get(0) or live0.get("locations") or []}

    n_pages = (total + PAGE_SIZE - 1) // PAGE_SIZE if total else (max(done) + 1)
    print(f"totalCount={total} → {n_pages} sayfa (sayfa boyu {PAGE_SIZE})",
          file=sys.stderr)

    for skip in range(1, n_pages):
        if skip in done:
            pages_loc[skip] = done[skip]
            continue
        page = fetch_page(skip)
        locs = page.get("locations") or []
        append_page(skip, locs)
        pages_loc[skip] = locs
        print(f"[{skip + 1}/{n_pages}] skip={skip} → {len(locs)} kayıt "
              f"(toplam {sum(len(v) for v in pages_loc.values())})", file=sys.stderr)
        if not locs:
            break
        time.sleep(RATE_LIMIT_S)

    seen: set[str] = set()
    rows: list[dict] = []
    for skip in sorted(pages_loc):
        for loc in pages_loc[skip]:
            row = parse_location(loc)
            if row["nisanyan_id"] in seen:
                continue
            seen.add(row["nisanyan_id"])
            rows.append(row)

    with OUT_CSV.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CSV_COLS)
        w.writeheader()
        w.writerows(rows)

    from collections import Counter
    mz = Counter(r["mezhep"] for r in rows)
    print(f"\n=== BİTTİ ===")
    print(f"Benzersiz yerleşim: {len(rows)}")
    print(f"Mezhep dağılımı: {dict(mz)}")
    print(f"kurt_sunni=1: {sum(r['kurt_sunni'] for r in rows)}")
    print(f"CSV:   {OUT_CSV}")
    print(f"Cache: {PAGES_JSONL}")


if __name__ == "__main__":
    main()
