#!/usr/bin/env python3
"""Stratum A fetch çıktı parquet'lerini, ÖNCEKİ run'larda zaten fetch'lenmiş
kontrollerle SEED et. Böylece kullanıcı access_time.py/slope_v2.py'yi
koşunca resume mantığı (api_status/slope_status==OK atla) bunları tekrar
ÇEKMEZ → paralı çağrı tasarrufu.

Kaynak: access_control_{full,relaxed}.parquet (+ _slope). Hedef:
access_control_stratumA.parquet, access_control_stratumA_slope.parquet.
Yalnız koyler_control_stratumA.csv'deki koy_id'ler + status==OK seed'lenir.
"""
from __future__ import annotations
import pandas as pd
from pathlib import Path

def main():
    fetch_ids = set(pd.read_csv("koyler_control_stratumA.csv").koy_id.astype(str))

    # access (Routes) seed
    acc = []
    for f in ["access_control_full.parquet", "access_control_relaxed.parquet"]:
        if Path(f).exists():
            acc.append(pd.read_parquet(f))
    A = pd.concat(acc, ignore_index=True)
    A["koy_id"] = A.koy_id.astype(str)
    A = A[(A.api_status == "OK") & A.koy_id.isin(fetch_ids)].drop_duplicates("koy_id")
    out_a = Path("access_control_stratumA.parquet")
    if out_a.exists():
        print(f"UYARI: {out_a} zaten var — seed atlandı (resume'u bozmamak için).")
    else:
        A.to_parquet(out_a, index=False)
        print(f"seed access: {len(A)} satır -> {out_a}")

    # slope seed
    slp = []
    for f in ["access_control_full_slope.parquet", "access_control_relaxed_slope.parquet"]:
        if Path(f).exists():
            slp.append(pd.read_parquet(f))
    S = pd.concat(slp, ignore_index=True)
    S["koy_id"] = S.koy_id.astype(str)
    S = S[(S.slope_status == "OK") & S.koy_id.isin(fetch_ids)].drop_duplicates("koy_id")
    out_s = Path("access_control_stratumA_slope.parquet")
    if out_s.exists():
        print(f"UYARI: {out_s} zaten var — seed atlandı.")
    else:
        S.to_parquet(out_s, index=False)
        print(f"seed slope: {len(S)} satır -> {out_s}")

    print(f"\nFetch-set {len(fetch_ids)} | seed access {len(A)} | NET paralı Routes "
          f"~{len(fetch_ids)-len(A)} köy")

if __name__ == "__main__":
    main()
