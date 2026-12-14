#!/usr/bin/env python3
"""ll43a — envanter segment geometrisi (ll26 ile aynı sid sırası) + gerekli SRTM paftaları listesi."""
import sys, os, math, runpy, json
import numpy as np, pandas as pd
REPO = os.path.abspath(sys.argv[1]); OUT = sys.argv[2]; HK = os.path.join(REPO, "analysis")
g21 = runpy.run_path(os.path.join(HK, "ll21_envanter_esleme.py"), run_name="ll21")
noktala = g21["noktala"]; OKU = {"TOKAT": g21["tokat"], "SIVAS": g21["sivas"], "ERZINCAN": g21["erzincan"], "AMASYA": g21["amasya"]}
SG = pd.read_csv(os.path.join(REPO, "cikti/tam/envanter_segment_4il.csv"))
rows = []; tiles = set(); bad = 0
for il, f in OKU.items():
    sid = 0
    for sg in f():
        if sg["paved"] is None or sg["ici"]: continue
        P0, L = noktala(sg["paths"])
        if not len(P0) or not (0 < L <= 50): continue
        ref = SG[(SG.il == il) & (SG.sid == sid)]
        if len(ref) != 1 or int(ref.oid.iloc[0]) != int(sg["oid"]): bad += 1
        paths = [np.asarray(pa, float)[:, :2].tolist() for pa in sg["paths"] if len(pa) >= 2]
        for pa in paths:
            for lo, la in pa: tiles.add((int(math.floor(la)), int(math.floor(lo))))
        rows.append(dict(il=il, sid=sid, oid=sg["oid"], km=L, paths=json.dumps(paths)))
        sid += 1
pd.DataFrame(rows).to_csv(OUT, index=False)
print(f"segment {len(rows)} | sid/oid uyuşmazlığı {bad} | pafta {len(tiles)}")
with open(os.path.join(os.path.dirname(OUT), "tiles.txt"), "w") as fh:
    for la, lo in sorted(tiles): fh.write(f"N{la:02d}/N{la:02d}E{lo:03d}.hgt.gz\n")
