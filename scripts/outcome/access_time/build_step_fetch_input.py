#!/usr/bin/env python3
"""Powered step-fetch örneklemi: belt (mono-doğu hariç), ilçe-içi dengeli Alevi/non.
Her karışık ilçede tüm Alevi + eşit sayıda rastgele non-Alevi. route_profile_fetch.py
girdi formatı (koy_id,koy_lat,koy_lon,ilce_center_lat,ilce_center_lon) + alevi izi.
Çıktı: route_steps_belt_input.csv"""
import numpy as np, pandas as pd
from kurt_placebo import MONOGENIC_EAST

rng = np.random.default_rng(7)
p = pd.read_parquet("allvillage_stratumA_panel.parquet"); p["koy_id"] = p.koy_id.astype(str)
p = p[~p.k_il.isin(MONOGENIC_EAST)]

tv = pd.read_csv("koyler_treatment_relaxed.csv", dtype=str)[
    ["koy_id", "koy_lat", "koy_lon", "ilce_center_lat", "ilce_center_lon"]]
cv = pd.read_csv("koyler_control_stratumA.csv", dtype=str)[
    ["koy_id", "koy_lat", "koy_lon", "ilce_center_lat", "ilce_center_lon"]]
coords = pd.concat([tv, cv]).drop_duplicates("koy_id")
coords["koy_id"] = coords.koy_id.astype(str)

d = p[["koy_id", "alevi", "ilce_key"]].merge(coords, on="koy_id", how="inner").dropna(
    subset=["koy_lat", "koy_lon", "ilce_center_lat", "ilce_center_lon"])

# karışık ilçeler (hem Alevi hem non) + ilçe-içi 1:1 dengeli non örnekleme
parts = []
for ik, g in d.groupby("ilce_key"):
    a = g[g.alevi == 1]; n = g[g.alevi == 0]
    if len(a) == 0 or len(n) == 0:
        continue
    take_n = n.sample(min(len(n), len(a)), random_state=int(rng.integers(1e9)))
    parts.append(pd.concat([a, take_n]))
s = pd.concat(parts).drop_duplicates("koy_id")
out = s[["koy_id", "koy_lat", "koy_lon", "ilce_center_lat", "ilce_center_lon", "alevi"]]
out.to_csv("route_steps_belt_input.csv", index=False)
print(f">>> step-fetch örneklemi: {len(out)} köy "
      f"(Alevi {int((out.alevi==1).sum())}, non {int((out.alevi==0).sum())}), "
      f"{s.ilce_key.nunique()} ilçe")
print("Çıktı: route_steps_belt_input.csv")
