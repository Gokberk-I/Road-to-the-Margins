#!/usr/bin/env python3
"""Parse Geofabrik Turkey PBF -> national arterial road GeoDataFrame (streaming, pyosmium).

Replaces the POC's flaky Overpass tile fetch (feas_road.py). Keeps highway in
motorway/trunk/primary/secondary (+_link). Node locations are cached by with_locations();
filters only gate iteration, so geometry assembly still works.

Output: tr_arterial.parquet  (GeoParquet, EPSG:4326, cols: highway[base class], geometry=LineString)
"""
import sys, time
import osmium
from shapely.geometry import LineString
import geopandas as gpd

PBF = sys.argv[1] if len(sys.argv) > 1 else "/tmp/turkey-latest.osm.pbf"
OUT = sys.argv[2] if len(sys.argv) > 2 else "/tmp/tr_arterial.parquet"
KEEP = {"motorway", "trunk", "primary", "secondary",
        "motorway_link", "trunk_link", "primary_link", "secondary_link"}


def base(hw):
    return hw[:-5] if hw.endswith("_link") else hw


def main():
    geoms, classes = [], []
    n_kept = n_badloc = n_short = 0
    t0 = time.time()
    # with_locations: cache node coords (flex_mem). EntityFilter(WAY)+KeyFilter('highway')
    # only gate which objects are *yielded*; node locations are still recorded.
    fp = (osmium.FileProcessor(PBF)
          .with_locations()
          .with_filter(osmium.filter.EntityFilter(osmium.osm.WAY))
          .with_filter(osmium.filter.KeyFilter("highway")))
    for obj in fp:
        hw = obj.tags.get("highway")
        if hw not in KEEP:
            continue
        coords = []
        for n in obj.nodes:
            loc = n.location
            if loc.valid():
                coords.append((loc.lon, loc.lat))
        if len(coords) < 2:
            if len(coords) == 0:
                n_badloc += 1
            else:
                n_short += 1
            continue
        geoms.append(LineString(coords))
        classes.append(base(hw))
        n_kept += 1
        if n_kept % 50000 == 0:
            print(f"  kept {n_kept} arterial ways ({time.time()-t0:.0f}s)", flush=True)

    gdf = gpd.GeoDataFrame({"highway": classes}, geometry=geoms, crs="EPSG:4326")
    gdf.to_parquet(OUT)
    print(f"DONE kept={n_kept} badloc(0coords)={n_badloc} short(1coord)={n_short} "
          f"time={time.time()-t0:.0f}s -> {OUT}")
    print(gdf["highway"].value_counts().to_string())
    # sanity: if badloc dominates, with_locations failed
    if n_kept == 0 or n_badloc > n_kept:
        print("!! WARNING: node locations look uncached -- geometry assembly failed", file=sys.stderr)


if __name__ == "__main__":
    main()
