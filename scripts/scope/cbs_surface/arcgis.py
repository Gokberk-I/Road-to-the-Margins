#!/usr/bin/env python3
"""Minimal ArcGIS REST client for İÖİ CBS road layers.

Public gov ArcGIS servers here mostly DISABLE pagination (resultOffset -> empty) and
some hang without a User-Agent. Strategy that works: pull the full OBJECTID list
(returnIdsOnly), then fetch in OBJECTID IN(...) batches <= maxRecordCount. No offset,
no saturation logic, deterministic windows. Returns ESRI feature collections.
"""
import time

import requests


class ArcGISError(RuntimeError):
    pass


def _get(url, params, ua, ct, rt, tries=3):
    headers = {"User-Agent": ua}
    last = None
    for i in range(tries):
        try:
            r = requests.get(url, params=params, headers=headers, timeout=(ct, rt))
            r.raise_for_status()
            d = r.json()
            if isinstance(d, dict) and "error" in d:
                raise ArcGISError(d["error"].get("message", str(d["error"])))
            return d
        except (requests.RequestException, ValueError, ArcGISError) as e:
            last = e
            time.sleep(1.5 * (i + 1))
    raise ArcGISError(f"GET failed after {tries} tries: {url} :: {last}")


def layer_meta(base, ua, ct, rt):
    d = _get(base, {"f": "json"}, ua, ct, rt)
    return {
        "name": d.get("name"),
        "type": d.get("type"),
        "maxRecordCount": d.get("maxRecordCount") or 1000,
        "fields": [f["name"] for f in d.get("fields", [])],
        "geometryType": d.get("geometryType"),
    }


def all_oids(base, ua, ct, rt, envelope=None):
    """All OBJECTIDs, optionally pre-filtered to a 4326 envelope (xmin,ymin,xmax,ymax)."""
    params = {"where": "1=1", "returnIdsOnly": "true", "f": "json"}
    if envelope:
        params.update({"geometry": ",".join(str(c) for c in envelope),
                       "geometryType": "esriGeometryEnvelope", "inSR": 4326,
                       "spatialRel": "esriSpatialRelIntersects"})
    d = _get(base + "/query", params, ua, ct, rt)
    oids = d.get("objectIds") or []
    oid_field = d.get("objectIdFieldName", "OBJECTID")
    return sorted(int(x) for x in oids), oid_field


def fetch_window(base, lo, hi, out_fields, geometry, out_sr, mao, oid_field, ua, ct, rt):
    """Features with OBJECTID BETWEEN lo AND hi (a contiguous slice of the OID list)."""
    params = {
        "where": f"{oid_field} BETWEEN {lo} AND {hi}",
        "outFields": ",".join(out_fields) if out_fields else "*",
        "returnGeometry": "true" if geometry else "false",
        "f": "json",
    }
    if geometry:
        params["outSR"] = out_sr
        params["maxAllowableOffset"] = mao
    d = _get(base + "/query", params, ua, ct, rt)
    return d.get("features", [])


def fetch_layer(base, *, out_fields, geometry, out_sr, mao, ua, ct, rt,
                batch=200, envelope=None, log=print):
    """Fetch every feature as a list of ESRI features.

    Pulls the full OBJECTID list (optionally envelope-pre-filtered), then pages by
    OBJECTID BETWEEN windows sized to maxRecordCount. Windows are contiguous slices of
    the sorted OID list, so each returns exactly its slice (handles gappy OID ranges).
    """
    meta = layer_meta(base, ua, ct, rt)
    win = min(int(meta["maxRecordCount"]), max(batch, 2000))
    oids, oid_field = all_oids(base, ua, ct, rt, envelope)
    log(f"  [arcgis] {meta['name']}: {len(oids)} OIDs"
        f"{' (envelope)' if envelope else ''}, window={win}, geom={geometry}")
    feats = []
    nwin = (len(oids) + win - 1) // win
    for k, i in enumerate(range(0, len(oids), win)):
        chunk = oids[i:i + win]
        feats.extend(fetch_window(base, chunk[0], chunk[-1], out_fields, geometry,
                                  out_sr, mao, oid_field, ua, ct, rt))
        if k % 4 == 0 or k == nwin - 1:
            log(f"  [arcgis] {len(feats)}/{len(oids)} ...")
    return {"features": feats, "_meta": meta}
