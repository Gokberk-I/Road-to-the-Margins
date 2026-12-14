#!/usr/bin/env python3
"""Full-sample spur/trunk split for all 8058 villages.

Scales the POC (mech_split.py, 655 villages, Overpass tiles) to the full sample using a
national arterial GeoDataFrame (build_arterial_gdf.py from Geofabrik). Per district:
bbox-subset the national network via spatial index, project to a district AEQD, build an
STRtree, and partition each route polyline into spur (off-arterial) vs trunk (on-arterial)
km. Computes thresholds 40/60/100 m in one pass + a motorway/trunk/primary-only ("main")
split at 60 m. Merges panel covariates and writes the augmented panel.

Out: scripts/outcome/access_time/mechanism_spur_trunk_panel.parquet
     mechanism_coverage.csv  (per-district arterial coverage / NaN diagnostics)
"""
import sys, time
from pathlib import Path
import numpy as np, pandas as pd, polyline as pl
import shapely
from shapely import STRtree
from shapely.geometry import Point, box
import geopandas as gpd
from pyproj import Transformer

AT = Path(__file__).resolve().parents[2] / "outcome" / "access_time"
HERE = Path(__file__).resolve().parent
GDF_PATH = sys.argv[1] if len(sys.argv) > 1 else str(HERE / "tr_arterial.parquet")
PAD = 0.06            # degrees padding around district route-point bbox
THRESHS = [40, 60, 100]
MAIN_THRESH = 60
MAIN_CLASSES = {"motorway", "trunk", "primary"}


def load_inputs():
    panel = pd.read_parquet(AT / "allvillage_stratumA_panel.parquet")
    t = pd.read_parquet(AT / "access_treatment_relaxed.parquet")[["koy_id", "polyline"]]
    c = pd.read_parquet(AT / "access_control_stratumA.parquet")[["koy_id", "polyline"]]
    poly = pd.concat([t, c], ignore_index=True).drop_duplicates("koy_id")
    kt = pd.read_csv(AT / "koyler_treatment_relaxed.csv")
    kc = pd.read_csv(AT / "koyler_control_stratumA.csv")
    cc = ["koy_id", "koy_lat", "koy_lon", "ilce_center_lat", "ilce_center_lon"]
    coords = pd.concat([kt[cc], kc[cc]], ignore_index=True).drop_duplicates("koy_id")
    for col in cc[1:]:
        coords[col] = pd.to_numeric(coords[col], errors="coerce")
    df = panel.merge(poly, on="koy_id", how="left").merge(coords, on="koy_id", how="left")
    assert df["polyline"].notna().all(), "polyline join incomplete"
    return df


def decode_oriented(s, koy_lat, koy_lon, cen_lat, cen_lon):
    """Decode polyline (precision 5) -> list of (lat,lon) with village end FIRST."""
    pts = pl.decode(s)
    if len(pts) < 2:
        return pts
    a, b = pts[0], pts[-1]
    if not np.isnan(koy_lat):                       # POC-faithful: orient by village coord
        d0 = abs(a[0] - koy_lat) + abs(a[1] - koy_lon)
        d1 = abs(b[0] - koy_lat) + abs(b[1] - koy_lon)
        if d1 < d0:
            pts = pts[::-1]
    elif not np.isnan(cen_lat):                     # fallback: endpoint farther from center = village
        d0 = abs(a[0] - cen_lat) + abs(a[1] - cen_lon)
        d1 = abs(b[0] - cen_lat) + abs(b[1] - cen_lon)
        if d1 > d0:                                 # end is farther from center -> it's the village; reverse
            pts = pts[::-1]
    return pts


def main():
    t0 = time.time()
    print("loading inputs + national arterial GDF ...", flush=True)
    df = load_inputs()
    net = gpd.read_parquet(GDF_PATH)                # EPSG:4326, cols highway, geometry
    net_geom = net.geometry.to_numpy()              # object ndarray, positional w/ sindex
    net_main = (net["highway"].isin(MAIN_CLASSES)).values
    sindex = net.sindex
    print(f"  villages={len(df)}  arterial_lines={len(net)} "
          f"(main={net_main.sum()})  ({time.time()-t0:.0f}s)", flush=True)

    # pre-decode all routes (oriented) once
    routes = {}
    for r in df.itertuples(index=False):
        routes[r.koy_id] = decode_oriented(r.polyline, r.koy_lat, r.koy_lon,
                                           r.ilce_center_lat, r.ilce_center_lon)

    out, cov = [], []
    for ikey, g in df.groupby("ilce_key"):
        # district bbox from all route points (+pad) -> guarantees coverage along routes
        allpts = np.vstack([np.array(routes[k]) for k in g.koy_id if len(routes[k]) >= 2])
        la_min, lo_min = allpts[:, 0].min(), allpts[:, 1].min()
        la_max, lo_max = allpts[:, 0].max(), allpts[:, 1].max()
        lat0, lon0 = float(allpts[:, 0].mean()), float(allpts[:, 1].mean())
        bb = box(lo_min - PAD, la_min - PAD, lo_max + PAD, la_max + PAD)
        cand = sindex.query(bb, predicate="intersects")
        crs = f"+proj=aeqd +lat_0={lat0} +lon_0={lon0} +datum=WGS84 +units=m"
        tr = Transformer.from_crs("EPSG:4326", crs, always_xy=True)

        if len(cand) > 0:
            sub_geom = shapely.transform(
                net_geom[cand], lambda c: np.column_stack(tr.transform(c[:, 0], c[:, 1])))
            sub_main = net_main[cand]
            art_geoms = sub_geom
            main_geoms = sub_geom[sub_main]
            treeA = STRtree(art_geoms) if len(art_geoms) else None
            treeM = STRtree(main_geoms) if len(main_geoms) else None
        else:
            treeA = treeM = None
            art_geoms = main_geoms = np.array([])

        n_noart = 0
        for r in g.itertuples(index=False):
            pts = routes[r.koy_id]
            if len(pts) < 2:
                continue
            lat = np.array([p[0] for p in pts]); lon = np.array([p[1] for p in pts])
            x, y = tr.transform(lon, lat)
            P = shapely.points(x, y)
            seg = np.hypot(np.diff(x), np.diff(y))          # segment lengths (m)
            # nearest arterial / main distance per vertex (vectorized)
            if treeA is not None:
                ia = treeA.nearest(P); dA = shapely.distance(P, art_geoms[ia])
            else:
                dA = np.full(len(P), 1e9); n_noart += 1
            if treeM is not None:
                im = treeM.nearest(P); dM = shapely.distance(P, main_geoms[im])
            else:
                dM = np.full(len(P), 1e9)

            rec = {"koy_id": r.koy_id, "ilce_key": ikey, "route_km": seg.sum() / 1000}
            # arterial split at each threshold
            for t in THRESHS:
                on = dA <= t
                trunk_seg = on[:-1] & on[1:]                 # both endpoints near arterial
                trunk = seg[trunk_seg].sum()
                rec[f"trunk_km_{t}"] = trunk / 1000
                rec[f"spur_km_{t}"] = (seg.sum() - trunk) / 1000
            # main-only split at MAIN_THRESH
            onm = dM <= MAIN_THRESH
            trunk_m_seg = onm[:-1] & onm[1:]
            trunk_m = seg[trunk_m_seg].sum()
            rec["trunk_km_main"] = trunk_m / 1000
            rec["spur_km_main"] = (seg.sum() - trunk_m) / 1000
            # entry_km: cumulative dist to first on-arterial(60) vertex
            on60 = dA <= 60
            cum = np.concatenate([[0.0], np.cumsum(seg)])
            ent = cum[np.argmax(on60)] if on60.any() else seg.sum()
            rec["entry_km"] = ent / 1000
            out.append(rec)

        cov.append({"ilce_key": ikey, "n_vil": len(g), "n_cand_lines": int(len(cand)),
                    "n_main_lines": int(len(main_geoms)), "n_noart": n_noart,
                    "zero_main": int(len(main_geoms) == 0)})
        print(f"  {ikey:28s} n={len(g):4d} art={len(cand):5d} main={len(main_geoms):5d}",
              flush=True)

    R = pd.DataFrame(out)
    # merge panel covariates
    keep = ["koy_id", "alevi", "duration_s", "route_distance_m", "circuity", "elev_gain_m",
            "max_grade_pct", "turn_deg_per_km", "sharp_per_km", "km", "km2", "k_il", "k_ilce"]
    R = R.merge(df[keep], on="koy_id", how="left")
    # canonical primary names = 60 m threshold
    R["spur_km"] = R["spur_km_60"]; R["trunk_km"] = R["trunk_km_60"]
    R.to_parquet(AT / "mechanism_spur_trunk_panel.parquet")
    C = pd.DataFrame(cov)
    C.to_csv(AT / "mechanism_coverage.csv", index=False)
    print(f"\nDONE n={len(R)}  districts={C.shape[0]}  time={time.time()-t0:.0f}s")
    print(f"  villages with no arterial in district: {int(C.n_noart.sum())}")
    print(f"  zero-main(primary) districts: {int(C.zero_main.sum())}")
    print(R[["spur_km", "trunk_km", "spur_km_main", "trunk_km_main", "route_km",
             "route_distance_m"]].describe().round(2).to_string())


if __name__ == "__main__":
    main()
