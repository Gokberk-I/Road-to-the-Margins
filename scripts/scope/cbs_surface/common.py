#!/usr/bin/env python3
"""Shared helpers for the cbs_surface pipeline: paths, config, normalization,
haversine, and the canonical Alevi+control village loader (per province)."""
import csv
import glob
import math
import unicodedata
from pathlib import Path

import numpy as np
import yaml

# ---------------------------------------------------------------- project roots
HERE = Path(__file__).resolve().parent                 # scripts/scope/cbs_surface
ROOT = Path(__file__).resolve().parents[3]
if not ROOT.exists():
    ROOT = HERE.parents[2]                             # scripts/scope/cbs_surface -> repo
DATA = HERE / "data"                                   # JSON cache (gitignored)
CONFIG = HERE / "provinces.yaml"

ALEVI_CSV = ROOT / "cikti/tam/alevi_district_distance.csv"
CONTROL_CSV = ROOT / "scripts/outcome/access_time/control_geocoded_stratumA.csv"

UNPAVED_LABELS = {"stabilize", "tesviye", "ham"}


# ---------------------------------------------------------------- config
def load_config():
    with open(CONFIG, encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    defaults = cfg.get("defaults", {})
    provs = cfg["provinces"]
    for p in provs.values():
        for k, v in defaults.items():
            p.setdefault(k, v)
    return defaults, provs


def base_url(p):
    """ArcGIS REST layer endpoint for province config `p`."""
    scheme = p.get("scheme") or "https"          # Amasya: http (provinces.yaml `scheme`)
    return f"{scheme}://{p['host']}{p['adaptor']}/rest/services/{p['service']}/{p['layer']}"


# ---------------------------------------------------------------- normalization
def norm(s):
    """İ/I/ı-safe ASCII fold (matches cikti/ham/_cbs_surface_join.py)."""
    s = str(s or "").replace("İ", "i").replace("I", "i").replace("ı", "i").lower()
    return "".join(c for c in unicodedata.normalize("NFKD", s)
                   if not unicodedata.combining(c)).strip()


# ---------------------------------------------------------------- geometry
def haversine(lat1, lon1, lat2, lon2):
    """Vectorized great-circle distance in km (numpy broadcasting friendly)."""
    R = 6371.0088
    p = math.pi / 180.0
    dla = (lat2 - lat1) * p
    dlo = (lon2 - lon1) * p
    a = (np.sin(dla / 2) ** 2
         + np.cos(lat1 * p) * np.cos(lat2 * p) * np.sin(dlo / 2) ** 2)
    return 2 * R * np.arcsin(np.sqrt(a))


# ---------------------------------------------------------------- villages
def load_villages(prov_il):
    """Canonical Alevi(=1) + control(=0) villages for a province.

    Returns list of dicts: {ilce, koy, lat, lon, alevi}. Pulled from the project
    canonical files so the spatial join is reproducible from source (not a snapshot).
    """
    p = norm(prov_il)
    out = []
    with open(ALEVI_CSV, encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            if norm(r["il"]) != p:
                continue
            try:
                out.append(dict(ilce=r["ilce"], koy=r["koy_norm"],
                                lat=float(r["nm_lat"]), lon=float(r["nm_lon"]), alevi=1))
            except (ValueError, KeyError, TypeError):
                pass
    with open(CONTROL_CSV, encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            if norm(r.get("k_il")) != p:
                continue
            try:
                out.append(dict(ilce=r.get("k_ilce"), koy=r.get("ctrl_koy"),
                                lat=float(r["koy_lat"]), lon=float(r["koy_lon"]), alevi=0))
            except (ValueError, KeyError, TypeError):
                pass
    return out


# ---------------------------------------------------------------- raw resolving
def alevi_name_keys(prov_il):
    """norm(ilce)|norm(koy) set of ALL Alevi villages (name-join; ignores geocoding,
    unlike load_villages which requires coordinates for the spatial join)."""
    p = norm(prov_il)
    keys = set()
    with open(ALEVI_CSV, encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            if norm(r["il"]) == p:
                keys.add(norm(r["ilce"]) + "|" + norm(r["koy_norm"]))
    return keys


def resolve_seed(p):
    """Expand seed_raw globs (repo-relative) to existing absolute paths."""
    files = []
    for pat in p.get("seed_raw", []) or []:
        files.extend(sorted(glob.glob(str(ROOT / pat))))
    return files
