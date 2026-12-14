#!/usr/bin/env python3
"""ll_ortak.py — log-log ana spesifikasyon: ortak yükleyici, kovaryat setleri, tahminci (2026-11-19).

Örneklem : teyitli Alevi (Kenanoğlu ∩ Nişanyan) + tüm kontroller, köy sitesi arazisi olan köyler
           (N=7.733; 1.804 Alevi; 159 ilçe). Çerçeve 16b_partizan_placebo.py'nin kurduğu `d` (46–48 ile aynı);
           üstüne kuş uçuşu mesafe, koridor engebesi, spur/trunk km, nüfus eklenir.
Ana spec : log(süre) ~ Alevi + log(km) + log(km)^2 + log(dolambaç) + tırmanış/km + en dik eğim + kıvrım + keskin viraj
                        + up + down + dem_slope + dem_tri + ilçe FE ;  SE ilçe-kümeli (CR1), normal yaklaşımlı p.
Referans : Alevi +1.83% (SE 0.47, ilçe-küme); il-küme SE 0.53; pace +1.39 sn/km (SE 0.36); ilçe-içi R^2 .961;
           nüfusu olan N=7.550 (Alevi 1.621): +1.84% -> log nüfusla +1.68%.
Kullanım : import sys; sys.path.insert(0, "<repo>/analysis"); from ll_ortak import *
           d = yukle("<repo>")     # ilk çağrı ~20 sn ve pyarrow ister (PYTHONPATH=/tmp/pylib); sonra /tmp önbelleği
           b, V = feV(d, ["alevi"] + LL, "ly")
Sınama   : PYTHONPATH=/tmp/pylib python3 ll_ortak.py <repo kökü>
Sütunlar : ly=log süre, pace=sn/km, lkm, lkm2, lcirc=log dolambaç (alttan 1'e kırpılı), gain_pk=tırmanış m/km,
           gc_km / lgc = kuş uçuşu km ve logu, corr_rough_m_per_km = koridor engebesi (OSRM paneli),
           spur_km, trunk_km, share = spur payı, pop / log_pop (ADNKS; 183 Alevi köyünde eksik),
           ksd = Kürt-Sünni kontrol kuklası, nK = ilçedeki kontrol köyü sayısı; oy sütunları 16b'den gelir.
"""
import os, sys, math, io, contextlib, runpy
import numpy as np, pandas as pd

SITE = ["up", "down", "dem_slope", "dem_tri"]
COV_SN = ["km", "km2", "circuity", "elev_gain_m", "max_grade_pct", "turn_deg_per_km", "sharp_per_km"]
COV_LL = ["lkm", "lkm2", "lcirc", "gain_pk", "max_grade_pct", "turn_deg_per_km", "sharp_per_km"]
SN = COV_SN + SITE          # saniye ana spec'i (karşılaştırma sütunu)
LL = COV_LL + SITE          # log-log ana spec
E3 = ["TUNCELI", "BINGOL", "MUS"]
GB = [(-1, 5, "<5"), (5, 10, "5–10"), (10, 20, "10–20"), (20, 1e9, "20+")]   # kuş uçuşu km dilimleri

def ncdf(z): return 0.5 * (1 + math.erf(z / math.sqrt(2)))
def pz(b, se): return 2 * (1 - ncdf(abs(b / se)))

def feV(D, cols, y, cl="ilce_key", fe="ilce_key"):
    """FE içi (fe) ortalamadan sapma ile OLS; CR1 kümelenmiş varyans (cl). Döner: (b, V)."""
    g = D.groupby(fe); ydm = (D[y] - g[y].transform("mean")).values
    X = np.column_stack([(D[c] - g[c].transform("mean")).values for c in cols])
    b = np.linalg.lstsq(X, ydm, rcond=None)[0]; u = ydm - X @ b; br = np.linalg.pinv(X.T @ X); M = np.zeros((len(cols),) * 2)
    for _, ix in D.groupby(cl).indices.items():
        s = X[ix].T @ u[ix]; M += np.outer(s, s)
    G = D[cl].nunique(); N = len(D); K = len(cols)
    return b, (G / (G - 1)) * ((N - 1) / (N - K)) * br @ M @ br

def yaz(b, V, i=0, k=100, birim="%"):
    se = math.sqrt(V[i, i]); return f"{k*b[i]:+.2f}{birim} (SE {k*se:.2f}, p={pz(b[i], se):.3f})"

def fark(b, V, i, j, k=100):
    c = b[i] - b[j]; se = math.sqrt(V[i, i] + V[j, j] - 2 * V[i, j]); return k * c, k * se, pz(c, se)

def yukle(repo, onbellek="/tmp/ll_ortak_panel_v2.pkl"):
    repo = os.path.abspath(os.path.expanduser(repo))
    if onbellek and os.path.exists(onbellek):
        try: return pd.read_pickle(onbellek)
        except Exception: pass
    HK = os.path.join(repo, "analysis"); AT = os.path.join(repo, "scripts/outcome/access_time")
    argv0, cwd0 = sys.argv[:], os.getcwd()
    sys.argv = ["x", repo, os.path.join(repo, "cikti/tam/koy_oy_2011_2023.csv"), os.path.join(repo, "cikti/tam/koy_terrain_panel_srtm.csv"), os.path.join(repo, "cikti/tam/nisanyan_only_alevi.csv")]
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            g = runpy.run_path(os.path.join(HK, "16b_partizan_placebo.py"))
    finally:
        sys.argv = argv0; os.chdir(cwd0)
    d = g["d"].copy(); d["koy_id"] = d.koy_id.astype(str)
    gc = pd.concat([pd.read_parquet(os.path.join(AT, f), columns=["koy_id", "gc_distance_m"]) for f in ["access_control_stratumA.parquet", "access_treatment_relaxed.parquet"]]).drop_duplicates("koy_id")
    gc["koy_id"] = gc.koy_id.astype(str); d = d.merge(gc, on="koy_id", how="left"); d["gc_km"] = d.gc_distance_m / 1000
    d["km2"] = d.km ** 2
    d = d.dropna(subset=SITE + COV_SN + ["gc_km", "duration_s"]).reset_index(drop=True)
    d["ly"] = np.log(d.duration_s); d["lkm"] = np.log(d.km); d["lkm2"] = d.lkm ** 2; d["pace"] = d.duration_s / d.km
    d["gain_pk"] = d.elev_gain_m / d.km; d["lcirc"] = np.log(d.circuity.clip(lower=1.0)); d["lgc"] = np.log(d.gc_km)
    if "corr_rough_m_per_km" not in d.columns:
        p2 = pd.read_parquet(os.path.join(AT, "osrm/osrm_headtohead_panel.parquet"))[["koy_id", "corr_rough_m_per_km"]]; p2["koy_id"] = p2.koy_id.astype(str)
        d = d.merge(p2.drop_duplicates("koy_id"), on="koy_id", how="left")
    m = pd.read_parquet(os.path.join(AT, "mechanism_spur_trunk_panel.parquet")); m["koy_id"] = m.koy_id.astype(str)
    yeni = [c for c in m.columns if ("spur" in c or "trunk" in c) and c not in d.columns]
    d = d.merge(m[["koy_id"] + yeni].drop_duplicates("koy_id"), on="koy_id", how="left"); d["share"] = d.spur_km / (d.spur_km + d.trunk_km).clip(lower=1e-6)
    lp = pd.read_parquet(os.path.join(AT, "allvillage_stratumA_logpop_panel.parquet"))[["koy_id", "pop", "log_pop"]]; lp["koy_id"] = lp.koy_id.astype(str)
    d = d.merge(lp.drop_duplicates("koy_id"), on="koy_id", how="left")
    ksc = "ks" if "ks" in d.columns else "kurt_sunni"
    d["ksd"] = ((d[ksc].fillna(0) == 1) & (d.alevi == 0)).astype(float)
    d["nK"] = d.ilce_key.map(d[d.alevi == 0].groupby("ilce_key").size()).fillna(0)
    d["gbin"] = np.select([(d.gc_km > lo) & (d.gc_km <= hi) for lo, hi, _ in GB], range(len(GB)))
    if onbellek:
        try: d.to_pickle(onbellek)
        except Exception: pass
    return d

if __name__ == "__main__":
    d = yukle(sys.argv[1], onbellek=None if "--taze" in sys.argv else "/tmp/ll_ortak_panel_v2.pkl")
    print(f"N={len(d)}  Alevi={int(d.alevi.sum())}  ilçe={d.ilce_key.nunique()}  il={d.k_il.nunique()}  Kürt-Sünni kontrol={int(d.ksd.sum())}  nüfusu olan={int(d.log_pop.notna().sum())}")
    b, V = feV(d, ["alevi"] + LL, "ly"); print("log-log, ilçe-küme :", yaz(b, V), "  [beklenen +1.83, SE 0.47]")
    b, V = feV(d, ["alevi"] + LL, "ly", cl="k_il"); print("log-log, il-küme   :", yaz(b, V), "  [beklenen SE 0.53]")
    b, V = feV(d, ["alevi"] + LL, "pace"); print("pace sn/km         :", yaz(b, V, k=1, birim=""), "  [beklenen +1.39, SE 0.36]")
    b, V = feV(d, ["alevi"] + SN, "duration_s"); print("saniye ana spec    :", yaz(b, V, k=1, birim=" sn"), "  [beklenen +30.39, SE 13.70]")
    b, V = feV(d, ["alevi", "ksd"] + LL, "ly"); c, s, p = fark(b, V, 0, 1); print(f"Alevi {yaz(b, V, 0)} | Kürt-Sünni {yaz(b, V, 1)} | fark {c:+.2f} (SE {s:.2f}, p={p:.3f})  [beklenen +2.09 / +1.37 / +0.72, p=.409]")
    e = d.dropna(subset=["log_pop"]); b, V = feV(e, ["alevi", "log_pop"] + LL, "ly"); print(f"+ log nüfus (N={len(e)}):", yaz(b, V), "  [beklenen +1.68]")
    print("sütunlar:", list(d.columns))


# --- Örneklem anahtarı (2026-11-19): LL_ORNEKLEM=A ortam değişkeniyle simetrik kural uygulanır:
# iki kaynak da Alevi diyorsa Alevi, hiçbiri demiyorsa karşılaştırma, yalnız biri diyorsa köy dışarıda.
# Yani 'suspect' işaretli 255 kontrol köyü (yalnız Nişanyan'a göre olası Alevi) örneklemden çıkar; nK yeniden hesaplanır.
# Değişken yoksa davranış eskisiyle aynıdır (N=7.733).
_yukle_tam = yukle
def yukle(repo, onbellek="/tmp/ll_ortak_panel_v2.pkl"):
    d = _yukle_tam(repo, onbellek)
    if os.environ.get("LL_ORNEKLEM") == "A":
        d = d[d.suspect == 0].copy().reset_index(drop=True)
        d["nK"] = d.ilce_key.map(d[d.alevi == 0].groupby("ilce_key").size()).fillna(0)
    return d
