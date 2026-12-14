#!/usr/bin/env python3
"""
build_osrm_panel.py — #9 head-to-head paneli kur.

Google panelinin (allvillage_stratumA_panel) geometri kovaryatlarını BAĞIMSIZ
OSRM-kaynaklı muadilleriyle yan yana koyar. elev_gain/max_grade (arazi, kaynaktan
bağımsız) ve alevi/ilce_key korunur. Ortak-rotalanabilir altörnekleme sınırlanır
(Google OK ∩ OSRM OK).

Girdi:
  allvillage_stratumA_panel.parquet           (Google: km,circuity,turn,sharp,elev,dur,alevi,ilce)
  osrm/<osrm-access>.parquet                  (OSRM: route_distance_m,duration_s,circuity,gc)
  osrm/<osrm-turn>.parquet                    (OSRM: turn_deg_per_km,sharp_per_km)  [turn_metrics çıktısı]
  over_control/corridor_ruggedness.csv        (BAĞIMSIZ terrain: corr_*)
  kurt_placebo_panel.parquet (varsa)          (T5 placebo: kurt_sunni)

Çıktı: osrm/osrm_headtohead_panel.parquet
  koy_id, ilce_key, k_il, alevi, [kurt_sunni],
  dur_g, dur_o,
  km_g,km2_g,circ_g,turn_g,sharp_g,        (Google geometri)
  km_o,km2_o,circ_o,turn_o,sharp_o,        (OSRM geometri)
  elev_gain_m,max_grade_pct,               (arazi — paylaşılan, bağımsız)
  gc_km,gc_km2,corr_rough_m_per_km,corr_max_grade_pct,corr_tri_mean   (BAĞIMSIZ-only set)

Kullanım:
  python build_osrm_panel.py --osrm-access osrm_access_all.parquet --osrm-turn osrm_turn_all.parquet
"""
from __future__ import annotations
import argparse
import sys
from pathlib import Path
import pandas as pd

AT = Path("..")  # access_time/ (bu script osrm/ içinde)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--osrm-access", default="osrm_access_all.parquet")
    ap.add_argument("--osrm-turn", default="osrm_turn_all.parquet")
    ap.add_argument("--out", default="osrm_headtohead_panel.parquet")
    args = ap.parse_args()

    # Google panel
    P = pd.read_parquet(AT / "allvillage_stratumA_panel.parquet")
    P["koy_id"] = P.koy_id.astype(str)
    g = P[["koy_id", "ilce_key", "k_il", "alevi", "duration_s",
           "km", "km2", "circuity", "turn_deg_per_km", "sharp_per_km",
           "elev_gain_m", "max_grade_pct"]].rename(columns={
               "duration_s": "dur_g", "km": "km_g", "km2": "km2_g",
               "circuity": "circ_g", "turn_deg_per_km": "turn_g",
               "sharp_per_km": "sharp_g"})

    # OSRM geometri
    o = pd.read_parquet(args.osrm_access)
    o["koy_id"] = o.koy_id.astype(str)
    o = o[o.api_status == "OK"].copy()
    ot = pd.read_parquet(args.osrm_turn)
    ot["koy_id"] = ot.koy_id.astype(str)
    o = o.merge(ot[["koy_id", "turn_deg_per_km", "sharp_per_km"]], on="koy_id", how="left")
    o["km_o"] = o.route_distance_m / 1000.0
    o["km2_o"] = o.km_o ** 2
    o["gc_km"] = o.gc_distance_m / 1000.0
    o["gc_km2"] = o.gc_km ** 2
    o = o.rename(columns={"duration_s": "dur_o", "circuity": "circ_o",
                          "turn_deg_per_km": "turn_o", "sharp_per_km": "sharp_o"})
    o = o[["koy_id", "dur_o", "km_o", "km2_o", "circ_o", "turn_o", "sharp_o",
           "gc_km", "gc_km2"]]

    # BAĞIMSIZ terrain (GEE koridor)
    cr = pd.read_csv(AT / "over_control" / "corridor_ruggedness.csv")
    cr["koy_id"] = cr.koy_id.astype(str)
    cr = cr[["koy_id", "corr_rough_m_per_km", "corr_max_grade_pct", "corr_tri_mean"]]

    m = g.merge(o, on="koy_id", how="inner").merge(cr, on="koy_id", how="left")

    # T5 placebo etiketi (varsa)
    kp = AT / "kurt_placebo_panel.parquet"
    if kp.exists():
        k = pd.read_parquet(kp)[["koy_id", "kurt_sunni"]]
        k["koy_id"] = k.koy_id.astype(str)
        m = m.merge(k, on="koy_id", how="left")
        m["kurt_sunni"] = m.kurt_sunni.fillna(0).astype(int)
        m.loc[m.alevi == 1, "kurt_sunni"] = 0

    n_g = P.koy_id.nunique()
    print(f"Google panel: {n_g} | OSRM-OK: {o.koy_id.nunique()} | "
          f"ORTAK-rotalanabilir: {len(m)} ({len(m)/n_g*100:.1f}%)")
    print(f"  alevi={int(m.alevi.sum())} ilçe={m.ilce_key.nunique()} "
          f"{'kurt_sunni='+str(int(m.kurt_sunni.sum())) if 'kurt_sunni' in m else ''}")
    miss = m.corr_rough_m_per_km.isna().sum()
    if miss:
        print(f"  UYARI: {miss} köyde corridor terrain eksik (indep-only modelde düşer)")
    m.to_parquet(args.out, index=False)
    print(f"Çıktı: {args.out}")


if __name__ == "__main__":
    raise SystemExit(main())
