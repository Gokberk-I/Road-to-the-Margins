#!/usr/bin/env python3
"""Discover İl Özel İdaresi (İÖİ) ArcGIS CBS servers across provinces.

İÖİ exists only in the 51 NON-metropolitan provinces (6360 abolished it in the 30
büyükşehirs). Domain naming is inconsistent, so for each province we try slug variants
(ozelidaresi / ilozelidaresi / ozelidare / ilozelidare / il), DNS-prefilter, then probe
the REST root across web-adaptors (/arcgis, /server, /servergis) and list folders. For
reachable servers we flag whether a KOYDES / road folder is present and whether it looks
public or token-gated.

  python3 discover.py            # Alevi-relevant tier (east + belt + pockets)
  python3 discover.py --all      # also sweep remaining non-metro provinces
  python3 discover.py mus bitlis # specific provinces

Out: prints a status table + writes data/_discovery.csv
"""
import argparse
import concurrent.futures as cf
import csv
import socket

import requests

from common import DATA

UA = "Mozilla/5.0 (compatible; alevi-yol academic research)"
ADAPTORS = ["/arcgis", "/server", "/servergis"]
VARIANTS = ["{s}ozelidaresi", "{s}ilozelidaresi", "{s}ozelidare", "{s}ilozelidare", "{s}il"]
ROAD_HINT = ("koydes", "ulasim", "yol", "ysy")

# Alevi-relevant non-metro provinces (slug = ascii). east + belt + pockets.
TIER1 = {
    # Kurdish/Zaza-Alevi east (monogenic — primary'den dışlı ama haritalıyoruz)
    "tunceli": "tunceli", "bingol": "bingol", "mus": "mus", "bitlis": "bitlis",
    "elazig": "elazig", "kars": "kars", "ardahan": "ardahan", "igdir": "igdir",
    "agri": "agri",
    # Turkish-Alevi belt (Erzincan/Sivas/Tokat/Yozgat/Nevsehir/Adiyaman zaten yaml'de)
    "amasya": "amasya", "corum": "corum", "kirsehir": "kirsehir", "nigde": "nigde",
    "aksaray": "aksaray", "cankiri": "cankiri", "kirikkale": "kirikkale",
    # Alevi pockets / komşu
    "gumushane": "gumushane", "bayburt": "bayburt", "giresun": "giresun",
    "artvin": "artvin", "rize": "rize",
}
# remaining non-metro (reachability only)
TIER2 = {
    "afyon": "afyonkarahisar", "isparta": "isparta", "burdur": "burdur",
    "kutahya": "kutahya", "usak": "usak", "bilecik": "bilecik", "bolu": "bolu",
    "duzce": "duzce", "kastamonu": "kastamonu", "sinop": "sinop", "karabuk": "karabuk",
    "bartin": "bartin", "zonguldak": "zonguldak", "karaman": "karaman",
    "canakkale": "canakkale", "edirne": "edirne", "kirklareli": "kirklareli",
    "yalova": "yalova", "osmaniye": "osmaniye", "siirt": "siirt", "sirnak": "sirnak",
    "hakkari": "hakkari", "batman": "batman",
}


def resolve(host):
    try:
        return socket.gethostbyname(host)
    except OSError:
        return None


def candidate_hosts(slug):
    return [f"cbs.{v.format(s=slug)}.gov.tr" for v in VARIANTS]


def probe_host(host):
    """Return (adaptor, folders) for the first adaptor that serves a REST root, else None."""
    for ad in ADAPTORS:
        try:
            r = requests.get(f"https://{host}{ad}/rest/services",
                             params={"f": "json"}, headers={"User-Agent": UA},
                             timeout=(5, 12))
            if r.status_code == 200 and "folders" in r.text:
                return ad, r.json().get("folders", [])
        except requests.RequestException:
            continue
    return None, None


SURF_FIELD = ("KPLM", "KAPLAMA", "NITELIK")          # a real per-segment surface code
SURF_LAYER = ("kaplama", "yol kaplama", "yolkaplama")  # layer named as surface


def road_folder(host, ad, folders):
    """Find a folder that hints at road/KOYDES data + whether its services are listable."""
    hits = [f for f in folders if any(h in f.lower() for h in ROAD_HINT)]
    if not hits:
        # UYGULAMA folders often hold ULASIM services even without a hint name
        hits = [f for f in folders if f.upper().startswith(("UYGULAMA", "WEBGIS"))]
    for f in hits:
        try:
            r = requests.get(f"https://{host}{ad}/rest/services/{f}",
                             params={"f": "json"}, headers={"User-Agent": UA},
                             timeout=(5, 12))
            if r.status_code != 200:
                continue
            d = r.json()
            svcs = [s.get("name", "") for s in d.get("services", [])]
            roads = [s for s in svcs if any(h in s.lower() for h in ROAD_HINT)]
            if roads:
                return f, roads[:4], "listable"
            if svcs:
                return f, svcs[:4], "listable"
        except (requests.RequestException, ValueError):
            return f, [], "token_gated?"
    return (hits[0] if hits else None), [], "present" if hits else "none"


def _get_json(url):
    r = requests.get(url, params={"f": "json"}, headers={"User-Agent": UA},
                     timeout=(5, 12))
    r.raise_for_status()
    d = r.json()
    if isinstance(d, dict) and "error" in d:
        raise ValueError(d["error"].get("message", "error"))
    return d


def find_surface_layer(host, ad, folders, log=lambda *a: None):
    """DEEP: scan folders -> services -> layers -> fields for a real per-segment surface
    layer (KPLMTP/KAPLAMA/NITELIK field, or a layer named *kaplama*). Returns a string
    'service/Lk:field(n)' or '' . This is what the shallow folder scan misses (e.g.
    YOLSANATYAPI/Yol Kaplama, TUCBS_YOLKAPLAMA)."""
    base = f"https://{host}{ad}/rest/services"
    best = ""
    for f in folders:
        try:
            svcs = _get_json(f"{base}/{f}").get("services", [])
        except (requests.RequestException, ValueError):
            continue
        for s in svcs:
            nm, typ = s.get("name", ""), s.get("type", "")
            if not any(h in nm.lower() for h in ROAD_HINT):
                continue
            try:
                sd = _get_json(f"{base}/{nm}/{typ}")
            except (requests.RequestException, ValueError):
                continue
            layers = sd.get("layers") or ([{"id": 0, "name": sd.get("name", "")}]
                                          if sd.get("fields") else [])
            for lyr in layers:
                lid, lname = lyr.get("id"), (lyr.get("name") or "")
                try:
                    ld = _get_json(f"{base}/{nm}/{typ}/{lid}")
                except (requests.RequestException, ValueError):
                    continue
                fld = next((fn["name"] for fn in ld.get("fields", [])
                            if any(h in fn["name"].upper() for h in SURF_FIELD)), None)
                if fld or any(k in lname.lower() for k in SURF_LAYER):
                    try:
                        n = _get_json(f"{base}/{nm}/{typ}/{lid}/query"
                                      "?where=1=1&returnCountOnly=true").get("count", "?")
                    except (requests.RequestException, ValueError):
                        n = "?"
                    hit = f"{nm.split('/')[-1]}/L{lid}:{fld or lname}({n})"
                    log(f"      surface layer: {hit}")
                    if fld:
                        return hit          # field-backed = best
                    best = best or hit
    return best


def discover_one(key, slug, deep=False):
    hosts = candidate_hosts(slug)
    resolved = [(h, ip) for h in hosts if (ip := resolve(h))]
    if not resolved:
        return dict(il=key, host="", status="no-dns", adaptor="", folders="",
                    road="", surface="")
    host, ip = resolved[0]
    ad, folders = probe_host(host)
    if not folders:
        return dict(il=key, host=host, status="dns-only/down", adaptor="",
                    folders="", road="", surface="")
    rf, rsvcs, rstat = road_folder(host, ad, folders)
    surface = find_surface_layer(host, ad, folders) if deep else ""
    has_koydes = any("koydes" in f.lower() for f in folders)
    status = "UP+KOYDES" if has_koydes else "UP"
    return dict(il=key, host=host, status=status, adaptor=ad,
                folders="|".join(folders), road=f"{rf}:{rstat}" if rf else "",
                surface=surface)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("provinces", nargs="*")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--deep", action="store_true",
                    help="drill services->layers->fields for a real surface layer (slower)")
    a = ap.parse_args()
    if a.provinces:
        targets = {k: dict(TIER1, **TIER2).get(k, k) for k in a.provinces}
    else:
        targets = dict(TIER1)
        if a.all:
            targets.update(TIER2)

    print(f"== probing {len(targets)} provinces (DNS variants -> REST root -> folders"
          f"{' -> surface layer' if a.deep else ''}) ==")
    rows = []
    with cf.ThreadPoolExecutor(max_workers=10) as ex:
        futs = {ex.submit(discover_one, k, s, a.deep): k for k, s in targets.items()}
        for fut in cf.as_completed(futs):
            rows.append(fut.result())
    rows.sort(key=lambda r: (not r.get("surface"), r["status"] != "UP+KOYDES",
                             r["status"] != "UP", r["il"]))
    print(f"\n{'il':12s}{'status':14s}{'adaptor':10s}{'host':36s}"
          f"{'SURFACE LAYER (deep)' if a.deep else 'road folder'}")
    for r in rows:
        tail = r.get("surface") or "—" if a.deep else r["road"]
        print(f"{r['il']:12s}{r['status']:14s}{r['adaptor']:10s}{r['host']:36s}{tail}")
        if r["folders"] and not a.deep:
            print(f"             folders: {r['folders']}")
    out = DATA / "_discovery.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as fo:
        w = csv.DictWriter(fo, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    up = [r for r in rows if r["status"].startswith("UP")]
    print(f"\n-> {len(up)}/{len(rows)} reachable; {sum(r['status']=='UP+KOYDES' for r in rows)} "
          f"with KOYDES folder. wrote {out.relative_to(DATA.parent)}")


if __name__ == "__main__":
    main()
