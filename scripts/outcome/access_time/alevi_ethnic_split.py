#!/usr/bin/env python3
"""
alevi_ethnic_split.py — Kürt/Zaza-Alevi köyleri Türk-Alevi'den daha mı kötü?

Mevcut Alevi treatment'ı (Kenanoğlu, panel alevi=1) Nişanyan etnik etiketiyle
Türk-Alevi vs Kürt/Zaza-Alevi diye böl, aynı within-district FE modelde karşılaştır.

  duration_s ~ alevi_turk + alevi_kz + alevi_other + [covars] + C(ilce_key)
  baseline = non-Alevi kontrol. Test: β_alevi_kz − β_alevi_turk = 0 ?

DİKKAT: Kürt/Zaza-Alevi'nin çoğu monogenic-doğuda (Tunceli/Bingöl/Muş) — within-district
kontrol yok, paper'da §8 "güvenlik-yolu rejimi" ters-işaret. Pooled vs mono-hariç ayrı
raporlanır; mono-içi ayrıca gösterilir.

Etnik etiket: Nişanyan (nisanyan_alevi.csv etnik_etiket), koordinat eşleme (<1.5km).
Doğrulanmış within_fe_cluster (kurt_placebo.py) yeniden kullanılır.
"""
from __future__ import annotations
import math
import numpy as np
import pandas as pd
from kurt_placebo import within_fe_cluster, norm, hav, _p2, COVARS, MONOGENIC_EAST


def alevi_eth(s: str) -> str:
    s = str(s).lower()
    if "kürt" in s or "kurt" in s:
        return "kz"
    if "zaza" in s:
        return "kz"
    if "türk" in s or "turk" in s:
        return "turk"
    return "belirsiz"  # çıplak "Alevi" → belirsiz (Türk'e katma)


def label(panel):
    treat = panel[panel.alevi == 1].copy()
    tv = pd.read_csv("treatment_villages_relaxed.csv", dtype=str)[
        ["koy_id", "nm_lat", "nm_lon"]].drop_duplicates("koy_id")
    treat = treat.merge(tv, on="koy_id", how="left")
    treat["nm_lat"] = pd.to_numeric(treat.nm_lat, errors="coerce")
    treat["nm_lon"] = pd.to_numeric(treat.nm_lon, errors="coerce")
    treat["dk"] = treat.k_il.map(norm) + "|" + treat.k_ilce.map(norm)

    na = pd.read_csv("../../../cikti/tam/nisanyan_alevi.csv")
    na["eth"] = na.etnik_etiket.map(alevi_eth)
    na["lat"] = pd.to_numeric(na.lat, errors="coerce")
    na["lon"] = pd.to_numeric(na.lon, errors="coerce")
    na["dk"] = na.il.map(norm) + "|" + na.ilce.map(norm)
    na = na.dropna(subset=["lat", "lon"])
    nag = dict(tuple(na.groupby("dk")))

    eths = []
    for r in treat.itertuples():
        g = nag.get(r.dk)
        if g is None or not np.isfinite(r.nm_lat):
            eths.append("nomatch"); continue
        d = hav(r.nm_lat, r.nm_lon, g.lat.values, g.lon.values)
        j = int(np.argmin(d))
        eths.append(g.eth.values[j] if d[j] < 1.5 else "nomatch")
    treat["eth"] = eths

    print("=== Alevi treatment etnik etiket dağılımı ===")
    print(treat.eth.value_counts().to_string())
    # monogenic-doğuda etnik:
    mono = treat[treat.k_il.isin(MONOGENIC_EAST)]
    print(f"\nmonogenic-doğu (Tunceli/Bingöl/Muş) Alevi: {len(mono)} → "
          f"{mono.eth.value_counts().to_dict()}")

    m = treat.set_index("koy_id").eth
    panel = panel.copy()
    panel["eth"] = panel.koy_id.map(m).fillna("kontrol")
    panel["alevi_turk"] = (panel.eth == "turk").astype(int)
    panel["alevi_kz"] = (panel.eth == "kz").astype(int)
    panel["alevi_belirsiz"] = (panel.eth == "belirsiz").astype(int)
    panel["alevi_nomatch"] = (panel.eth == "nomatch").astype(int)
    return panel


def report(name, df):
    xs = ["alevi_turk", "alevi_kz", "alevi_belirsiz", "alevi_nomatch"] + COVARS
    nt, nk = int(df.alevi_turk.sum()), int(df.alevi_kz.sum())
    if nt < 5 or nk < 5:
        print(f"\n[{name}] yetersiz (türk={nt}, kürt/zaza={nk}) — atlandı")
        return None
    beta, se, V, meta = within_fe_cluster(df, xs)
    bt, bk = beta[0], beta[1]
    st, sk = se[0], se[1]
    pt, pk = _p2(bt / st, meta["df"]), _p2(bk / sk, meta["df"])
    diff = bk - bt
    se_d = math.sqrt(V[0, 0] + V[1, 1] - 2 * V[0, 1])
    pd_ = _p2(diff / se_d, meta["df"])
    print(f"\n[{name}] türk-alevi={nt} kürt/zaza-alevi={nk} ilçe={df.ilce_key.nunique()} "
          f"(G={meta['G']})")
    print(f"   β_Türk-Alevi       = {bt:+6.1f}s  SE={st:5.1f}  p={pt:.3f}")
    print(f"   β_Kürt/Zaza-Alevi  = {bk:+6.1f}s  SE={sk:5.1f}  p={pk:.3f}")
    print(f"   fark (KZ−Türk)     = {diff:+6.1f}s  SE={se_d:5.1f}  p={pd_:.3f}  "
          f"→ {'KÜRT-ALEVİ DAHA KÖTÜ' if (diff>0 and pd_<0.05) else ('ayırt edilemez' if pd_>=0.05 else 'KÜRT-ALEVİ DAHA İYİ')}")
    return {"set": name, "n_turk": nt, "n_kz": nk, "b_turk": round(bt, 1),
            "p_turk": round(pt, 4), "b_kz": round(bk, 1), "p_kz": round(pk, 4),
            "diff_kz_minus_turk": round(diff, 1), "p_diff": round(pd_, 4)}


def main():
    panel = pd.read_parquet("allvillage_stratumA_panel.parquet")
    panel = label(panel)

    rows = []
    rows.append(report("POOLED (tüm analitik)", panel))
    rows.append(report("monogenic-doğu HARİÇ (primary)", panel[~panel.k_il.isin(MONOGENIC_EAST)]))

    # mono-doğu içi: Kürt-Alevi gerçekten 'daha iyi' mi görünüyor (güvenlik-yolu)?
    mono = panel[panel.k_il.isin(MONOGENIC_EAST)]
    nt = int(mono.alevi_turk.sum()); nk = int(mono.alevi_kz.sum())
    print(f"\n[SADECE monogenic-doğu] türk={nt} kürt/zaza={nk} — "
          f"kontrol kıt (within-district counterfactual zayıf), ayrı bakılır")
    if nk >= 5 and mono.ilce_key.nunique() >= 2:
        b, s, V, meta = within_fe_cluster(mono, ["alevi_kz", "alevi_turk", "alevi_belirsiz", "alevi_nomatch"] + COVARS)
        print(f"   β_Kürt/Zaza-Alevi (mono) = {b[0]:+.1f}s SE={s[0]:.1f} "
              f"p={_p2(b[0]/s[0], meta['df']):.3f} (− = daha hızlı; §8 güvenlik-yolu)")

    res = pd.DataFrame([r for r in rows if r])
    res.to_csv("alevi_ethnic_split_summary.csv", index=False)
    print("\nÇıktı: alevi_ethnic_split_summary.csv")


if __name__ == "__main__":
    raise SystemExit(main())
