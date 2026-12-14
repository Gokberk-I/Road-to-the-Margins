#!/usr/bin/env python3
"""
kurt_placebo.py — Kürt-Sünni placebo: ÜÇLÜ within-district karşılaştırma.

Hakem sorusu (danışman): "Kürt köylerine baksan benzer yol-erişim farkı bulur musun?"
→ Kürt-Sünni'yi de treatment yap, aynı ilçede Alevi vs Kürt-Sünni vs Türk-Sünni-kontrol.

KEY: Kürt-Sünni köyler zaten KONTROL kümesinde (non-Alevi) → outcome'ları fetch'li.
API'ye gerek yok; mevcut paneldeki kontrolleri Nişanyan Kürt-Sünni listesiyle
eşleyip yeniden etiketliyoruz.

Eşleme: ilçe içi en-yakın-komşu koordinat (<1.5km) + isim (normalize İ↔I) sağlaması.
Model:  duration_s ~ alevi + kurt_sunni + [geometri kovaryatları] + C(ilce_key)
        ilçe-clustered SE. Baseline = Türk-Sünni vb. kontrol (alevi=0 & kurt_sunni=0).
        + = baseline'dan yavaş.

Raporlar: POOLED / monogenic-doğu hariç / 82-ilçe ÜÇLÜ altörneklem (üç grup da var) ;
ayrıca Wald: β_alevi = β_kurt_sunni mi? (etki Alevi'ye özgü mü, genel periferi mi?)

Çıktı: kurt_placebo_panel.parquet, kurt_placebo_summary.csv
"""
from __future__ import annotations
import math
import re
import numpy as np
import pandas as pd

try:
    from scipy import stats as _st
    def _p2(t, df):  # iki-yönlü t p-değeri
        return float(2 * _st.t.sf(abs(t), df))
except Exception:                       # scipy yoksa normal yaklaşımı (G büyük → ≈t)
    def _p2(t, df):
        return float(math.erfc(abs(t) / math.sqrt(2)))

MONOGENIC_EAST = {"TUNCELI", "BINGOL", "MUS"}
COORD_THRESH_KM = 1.5
COVARS = ["km", "km2", "circuity", "elev_gain_m", "max_grade_pct",
          "turn_deg_per_km", "sharp_per_km"]


def norm(s):
    s = str(s).strip().lower().replace("i̇", "i").translate(
        str.maketrans("çğıöşü", "cgiosu"))
    return re.sub(r"[^a-z0-9]", "", s)


def hav(la1, lo1, la2, lo2):
    R = 6371.0088
    p = np.pi / 180
    a = (np.sin((la2 - la1) * p / 2) ** 2
         + np.cos(la1 * p) * np.cos(la2 * p) * np.sin((lo2 - lo1) * p / 2) ** 2)
    return 2 * R * np.arcsin(np.sqrt(a))


def label_kurt_sunni(panel: pd.DataFrame) -> pd.DataFrame:
    """Panel kontrol köylerini Nişanyan Kürt-Sünni ile eşleyip etiketle."""
    ctrl = panel[panel.alevi == 0].copy()

    # Tam koordinat: koyler_control (tüm kontroller) ; isim: control_geocoded.
    coords = pd.read_csv("koyler_control_stratumA.csv", dtype=str)[
        ["koy_id", "koy_lat", "koy_lon"]].drop_duplicates("koy_id")
    names = pd.read_csv("control_geocoded_stratumA.csv", dtype=str)[
        ["ctrl_koy_id", "ctrl_koy"]].rename(columns={"ctrl_koy_id": "koy_id"})
    ctrl = ctrl.merge(coords, on="koy_id", how="left").merge(names, on="koy_id", how="left")
    ctrl["koy_lat"] = ctrl.koy_lat.astype(float)
    ctrl["koy_lon"] = ctrl.koy_lon.astype(float)
    ctrl["dk"] = ctrl.k_il.map(norm) + "|" + ctrl.k_ilce.map(norm)
    ctrl["nk"] = ctrl.dk + "|" + ctrl.ctrl_koy.map(norm)

    ks = pd.read_csv("../../../cikti/tam/nisanyan_kurt.csv")
    ks = ks[(ks.ulke == "Türkiye") & (ks.kurt_sunni == 1)].copy()
    ks["lat"] = ks.lat.astype(float)
    ks["lon"] = ks.lon.astype(float)
    ks["dk"] = ks.il.map(norm) + "|" + ks.ilce.map(norm)
    ks["nk"] = ks.dk + "|" + ks.modern_ad.map(norm)
    ks_name = set(ks.nk)
    ksg = dict(tuple(ks.groupby("dk")))

    coord_hit, mindist = {}, {}
    for r in ctrl.itertuples():
        kk = ksg.get(r.dk)
        if kk is None or not np.isfinite(r.koy_lat):
            continue
        d = hav(r.koy_lat, r.koy_lon, kk.lat.values, kk.lon.values)
        m = float(d.min())
        mindist[r.koy_id] = m
        if m < COORD_THRESH_KM:
            coord_hit[r.koy_id] = True

    ctrl["coord_hit"] = ctrl.koy_id.map(lambda i: coord_hit.get(i, False))
    ctrl["name_hit"] = ctrl.nk.isin(ks_name)
    ctrl["mindist_km"] = ctrl.koy_id.map(mindist)

    # PRIMARY etiket: koordinat <1.5km (fiziksel ko-lokasyon).
    # İsim-eşleşip koord-uzak (>3km) olanları collision kabul edip dışla.
    far_name_collision = ctrl.name_hit & (ctrl.mindist_km > 3)
    ctrl["kurt_sunni"] = (ctrl.coord_hit & ~far_name_collision).astype(int)
    # STRICT varyant: koord ∩ isim
    ctrl["kurt_sunni_strict"] = (ctrl.coord_hit & ctrl.name_hit).astype(int)

    print("=== EŞLEME TEŞHİSİ ===")
    print(f"panel kontrol: {len(ctrl)} | koordinatı olan: {ctrl.koy_lat.notna().sum()}")
    print(f"coord<1.5km: {int(ctrl.coord_hit.sum())} | isim: {int(ctrl.name_hit.sum())} "
          f"| coord∩isim: {int((ctrl.coord_hit & ctrl.name_hit).sum())}")
    print(f"PRIMARY kurt_sunni=1: {int(ctrl.kurt_sunni.sum())} "
          f"| STRICT: {int(ctrl.kurt_sunni_strict.sum())}")
    d = ctrl.loc[ctrl.kurt_sunni == 1, "mindist_km"]
    print(f"eşleşme mesafesi (PRIMARY): medyan {d.median()*1000:.0f}m, %90 {d.quantile(.9):.2f}km")

    lab = ctrl[["koy_id", "kurt_sunni", "kurt_sunni_strict"]]
    panel = panel.merge(lab, on="koy_id", how="left")
    for c in ("kurt_sunni", "kurt_sunni_strict"):
        panel[c] = panel[c].fillna(0).astype(int)
        panel.loc[panel.alevi == 1, c] = 0  # treatment Alevi kalsın
    return panel


def _demean(M, codes, nfe):
    """Sütunları FE-grubu içinde ortalamadan arındır (within dönüşümü)."""
    M = M.astype(float).copy()
    cnt = np.bincount(codes, minlength=nfe)
    for j in range(M.shape[1]):
        s = np.bincount(codes, weights=M[:, j], minlength=nfe)
        M[:, j] -= (s / cnt)[codes]
    return M


def within_fe_cluster(df, x_cols, fe="ilce_key", cl="ilce_key", y="duration_s"):
    """İlçe-FE OLS (within) + ilçe-clustered SE. LSDV ile birebir katsayı.

    Döner: betas, ses, V (kovaryans), meta. Stata-tipi dof düzeltmesi:
    c = G/(G-1) * (N-1)/(N-K) ; K = kovaryat + absorbe FE sayısı. p = t(G-1).
    """
    cols = list(dict.fromkeys([y, fe, cl] + x_cols))  # tekilleştir (fe==cl olabilir)
    d = df[cols].dropna()
    yv = d[y].to_numpy(float)
    X = d[x_cols].to_numpy(float)
    fcodes = d[fe].astype("category").cat.codes.to_numpy()
    nfe = int(fcodes.max()) + 1
    yd = _demean(yv.reshape(-1, 1), fcodes, nfe).ravel()
    Xd = _demean(X, fcodes, nfe)

    XtX_inv = np.linalg.pinv(Xd.T @ Xd)
    beta = XtX_inv @ (Xd.T @ yd)
    resid = yd - Xd @ beta

    ccodes = d[cl].astype("category").cat.codes.to_numpy()
    G = int(ccodes.max()) + 1
    k, N = len(x_cols), len(yd)
    meat = np.zeros((k, k))
    for cg in range(G):
        m = ccodes == cg
        s = Xd[m].T @ resid[m]
        meat += np.outer(s, s)
    K_total = k + nfe
    c = (G / (G - 1)) * ((N - 1) / (N - K_total))
    V = c * (XtX_inv @ meat @ XtX_inv)
    se = np.sqrt(np.diag(V))
    return beta, se, V, {"N": N, "G": G, "nfe": nfe, "x_cols": x_cols, "df": G - 1}


def triple_districts(df):
    """Üç grubu da (alevi, kurt_sunni, baseline) içeren ilçeler."""
    base_any = ((df.alevi == 0) & (df.kurt_sunni == 0))
    g = df.assign(_b=base_any.astype(int)).groupby("ilce_key").agg(
        a=("alevi", "max"), ks=("kurt_sunni", "max"), base=("_b", "max"))
    keep = g[(g.a == 1) & (g.ks == 1) & (g.base == 1)].index
    return df[df.ilce_key.isin(keep)].copy(), list(keep)


def report(name, df, ks_col="kurt_sunni"):
    n_a = int(df.alevi.sum()); n_k = int(df[ks_col].sum())
    n_b = int(((df.alevi == 0) & (df[ks_col] == 0)).sum())
    if n_a < 5 or n_k < 5:
        print(f"\n[{name}] yetersiz (alevi={n_a}, {ks_col}={n_k}) — atlandı")
        return None
    xs = ["alevi", ks_col] + COVARS
    beta, se, V, meta = within_fe_cluster(df, xs)
    ia, ik = 0, 1
    ba, bk, sea, sek = beta[ia], beta[ik], se[ia], se[ik]
    pa, pk = _p2(ba / sea, meta["df"]), _p2(bk / sek, meta["df"])
    diff = ba - bk
    se_d = math.sqrt(V[ia, ia] + V[ik, ik] - 2 * V[ia, ik])
    pdiff = _p2(diff / se_d, meta["df"])
    print(f"\n[{name}] alevi={n_a} {ks_col}={n_k} baseline={n_b} "
          f"ilçe={df.ilce_key.nunique()} (G={meta['G']})")
    print(f"   β_Alevi      = {ba:+6.1f}s  SE={sea:5.1f}  p={pa:.3f}")
    print(f"   β_Kürt-Sünni = {bk:+6.1f}s  SE={sek:5.1f}  p={pk:.3f}")
    print(f"   fark (Alevi−KürtSünni) = {diff:+.1f}s  SE={se_d:.1f}  p={pdiff:.3f}  "
          f"→ {'AYIRT EDİLEBİLİR' if pdiff < 0.05 else 'ayırt edilemez (benzer)'}")
    return {"set": name, "n_alevi": n_a, "n_kurt_sunni": n_k, "n_base": n_b,
            "n_ilce": int(df.ilce_key.nunique()), "b_alevi": round(ba, 1),
            "p_alevi": round(pa, 4), "b_kurt_sunni": round(bk, 1),
            "p_kurt_sunni": round(pk, 4), "diff": round(diff, 1), "p_diff": round(pdiff, 4)}


def validate(panel):
    """Sağlama: binary Alevi within-FE, paper'ın +36.3/p=.008'ini üretmeli."""
    pe = panel[~panel.k_il.isin(MONOGENIC_EAST)]
    b, se, V, meta = within_fe_cluster(pe, ["alevi"] + COVARS)
    print(f"[VALIDATE] mono-hariç binary β_Alevi = {b[0]:+.1f}s  SE={se[0]:.1f}  "
          f"p={_p2(b[0]/se[0], meta['df']):.3f}  (paper: +36.3, p=.008)")


def main():
    panel = pd.read_parquet("allvillage_stratumA_panel.parquet")
    panel = label_kurt_sunni(panel)
    panel.to_parquet("kurt_placebo_panel.parquet", index=False)

    print("\n=== SAĞLAMA (within-FE numpy impl.) ===")
    validate(panel)

    rows = []
    rows.append(report("POOLED (tüm analitik)", panel))
    pe = panel[~panel.k_il.isin(MONOGENIC_EAST)]
    rows.append(report("monogenic-doğu HARİÇ (primary)", pe))

    trip, keys = triple_districts(panel)
    print(f"\n>>> ÜÇLÜ ilçe (alevi+kurt_sunni+baseline hepsi var): {len(keys)} ilçe, "
          f"{len(trip)} köy")
    rows.append(report("ÜÇLÜ-ilçe altörneklem", trip))
    tripe = trip[~trip.k_il.isin(MONOGENIC_EAST)]
    rows.append(report("ÜÇLÜ-ilçe, monogenic-doğu hariç", tripe))

    # STRICT etiket sağlaması (üçlü altörneklemde)
    print("\n--- STRICT etiket (koord∩isim) sağlaması, üçlü-ilçe ---")
    rows.append(report("ÜÇLÜ-ilçe [STRICT]", triple_districts(
        panel.assign(kurt_sunni=panel.kurt_sunni_strict))[0], "kurt_sunni"))

    res = pd.DataFrame([r for r in rows if r])
    res.to_csv("kurt_placebo_summary.csv", index=False)
    print("\nÇıktı: kurt_placebo_panel.parquet, kurt_placebo_summary.csv")


if __name__ == "__main__":
    raise SystemExit(main())
