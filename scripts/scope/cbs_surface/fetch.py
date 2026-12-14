#!/usr/bin/env python3
"""Fetch (or seed) one province's CBS road-surface segments into data/<il>/segments.json.

Idempotent & cached:
  - If data/<il>/segments.json exists and is non-empty -> reuse (unless --force).
  - Default source = committed raw ESRI-JSON in cikti/ham/*_cbs/ (seed_raw) -> DETERMINISTIC
    reproduction, no network. The seed files ARE prior fetches' output.
  - --live -> re-fetch from the ArcGIS REST endpoint via OBJECTID batches and overwrite raw.

Normalized segment schema (segments.json):
  {objectid, ilce, koy|null, code, length_km, paths|null}
"""
import argparse
import json
import sys

import arcgis
from common import DATA, ROOT, base_url, load_config, resolve_seed


def _normalize(features, p):
    """ESRI features -> normalized segment list using this province's fields."""
    sf, lf = p["surface_field"], p["length_field"]
    ilf, vf = p.get("ilce_field"), p.get("village_field")
    out, seen = [], set()
    for f in features:
        a = f.get("attributes", {})
        oid = a.get("OBJECTID")
        if oid is not None:
            if oid in seen:
                continue
            seen.add(oid)
        g = f.get("geometry") or {}
        paths = g.get("paths")
        out.append({
            "objectid": oid,
            "ilce": a.get(ilf) if ilf else None,
            "koy": a.get(vf) if vf else None,
            "code": a.get(sf),
            "length_km": a.get(lf),
            "paths": paths if paths else None,
        })
    return out


def _gather_raw(il, p, live, log):
    """Return raw ESRI feature list; from server (live) or committed seed."""
    rawdir = DATA / il / "raw"
    rawdir.mkdir(parents=True, exist_ok=True)
    if live:
        coll = arcgis.fetch_layer(
            base_url(p),
            out_fields=[c for c in [p["surface_field"], p["length_field"],
                                    p.get("ilce_field"), p.get("village_field"),
                                    "OBJECTID"] if c],
            geometry=bool(p.get("geometry")),
            out_sr=p["out_sr"], mao=p["max_allowable_offset"],
            ua=p["user_agent"], ct=p["connect_timeout"], rt=p["read_timeout"],
            batch=p["oid_batch"], log=log)
        (rawdir / "live.json").write_text(
            json.dumps(coll, ensure_ascii=False), encoding="utf-8")
        return coll["features"]
    seeds = resolve_seed(p)
    if not seeds:
        raise SystemExit(f"  no seed_raw for {il} and --live not set; nothing to fetch")
    feats = []
    for sp in seeds:
        feats.extend(json.load(open(sp, encoding="utf-8")).get("features", []))
    log(f"  [seed] {il}: {len(feats)} features from {len(seeds)} committed raw file(s)")
    return feats


def fetch_province(il, p, *, live=False, force=False, log=print):
    outp = DATA / il / "segments.json"
    if outp.exists() and not force:
        segs = json.load(open(outp, encoding="utf-8"))
        if segs:
            log(f"  [cache] {il}: {len(segs)} segments (use --force to refetch)")
            return segs
    feats = _gather_raw(il, p, live, log)
    segs = _normalize(feats, p)
    outp.parent.mkdir(parents=True, exist_ok=True)
    outp.write_text(json.dumps(segs, ensure_ascii=False), encoding="utf-8")
    ngeom = sum(1 for s in segs if s["paths"])
    log(f"  -> {il}: {len(segs)} segments ({ngeom} w/ geometry) -> "
        f"{outp.relative_to(ROOT)}")
    return segs


def main():
    _, provs = load_config()
    ap = argparse.ArgumentParser()
    ap.add_argument("provinces", nargs="*", help="il keys (default: fetchable ones)")
    ap.add_argument("--live", action="store_true", help="re-fetch from ArcGIS server")
    ap.add_argument("--force", action="store_true", help="ignore segments.json cache")
    a = ap.parse_args()
    targets = a.provinces or [k for k, v in provs.items()
                              if v.get("status") in ("clean", "low_confidence")]
    for il in targets:
        if il not in provs:
            print(f"!! unknown province {il}", file=sys.stderr)
            continue
        print(f"== fetch {il} ==")
        fetch_province(il, provs[il], live=a.live, force=a.force)


if __name__ == "__main__":
    main()
