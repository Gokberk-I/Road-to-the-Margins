#!/usr/bin/env python3
"""ll22_rota_envanter.py — rota tabanlı asfalt ölçüsü: köyün ilçe merkezine giden Google rotası üzerindeki envanter yolları (2026-11-19)

Neden: "en yakın köye yaz" kuralı (ll21) bir segmenti tek köye verir; Tokat'ta envanterin kendi köy beyanıyla km'nin yalnız
%14'ünde örtüşüyor. Köyün bağlantı yolunu doğrudan tanımlayan şey köyün rotasıdır. Bu betik her köyün rota çizgisini (Routes
API polyline) il özel idaresi envanterinin bağlantı yolu segmentleriyle çakıştırır.

Kural (dört ilde aynı, Alevi bilgisi kullanılmaz):
  1. Rota 50 m aralıkla noktalanır. Envanterin bağlantı yolu segmentleri (ll21'deki tanım: köy içi yollar hariç, yüzey kodu
     tanımlı, <=50 km) 25 m aralıkla noktalanır.
  2. Her rota noktası için en yakın envanter noktası bulunur; mesafe TOL metreyi aşmıyorsa rota parçası o segmentin yüzeyini alır.
  3. Köyün ölçüsü = rota üzerinde envanterle çakışan kaplamalı km / çakışan km x 100. Çakışan km EN_AZ_KM'den azsa ölçü yok.
Çıktı: cikti/tam/koy_asfalt_rota_4il.csv — koy_id, il, rota_km, tol başına env_km ve pct; ayrıca köye en yakın 5 km için.
Kullanım: PYTHONPATH=/tmp/pylib python3 ll22_rota_envanter.py <repo kökü> [--tani] > A/ll22_rota_envanter.txt
"""
import sys, os, math, runpy
import numpy as np, pandas as pd
REPO = os.path.abspath(sys.argv[1]); HK = os.path.join(REPO, "analysis"); AT = os.path.join(REPO, "scripts/outcome/access_time")
g = runpy.run_path(os.path.join(HK, "ll21_envanter_esleme.py"), run_name="ll21"); evren, noktala = g["evren"], g["noktala"]; OKU = {"TOKAT": g["tokat"], "SIVAS": g["sivas"], "ERZINCAN": g["erzincan"], "AMASYA": g["amasya"]}
TOLS = [0.05, 0.10, 0.15]; HUCRE = 0.15; EN_AZ_KM = 0.3; YAKIN_KM = 5.0
def coz(s):   # Google encoded polyline -> [(lat, lon)]
    out, i, lat, lon = [], 0, 0, 0
    while i < len(s):
        for k in range(2):
            sh, r = 0, 0
            while True:
                b = ord(s[i]) - 63; i += 1; r |= (b & 0x1f) << sh; sh += 5
                if b < 0x20: break
            dv = ~(r >> 1) if r & 1 else (r >> 1)
            if k == 0: lat += dv
            else: lon += dv
        out.append((lat / 1e5, lon / 1e5))
    return out
def yogunlastir(a, adim):   # a: (n,2) x,y km -> noktalar, ağırlık (km), baştan kümülatif km
    if len(a) < 2: return np.zeros((0, 2)), np.zeros(0), np.zeros(0)
    s = np.hypot(*(a[1:] - a[:-1]).T); P, W, C = [], [], []; c0 = 0.0
    for i in range(len(a) - 1):
        n = max(1, int(math.ceil(s[i] / adim))); t = (np.arange(n) + 0.5) / n; P.append(a[i] + t[:, None] * (a[i + 1] - a[i])); W.append(np.full(n, s[i] / n)); C.append(c0 + t * s[i]); c0 += s[i]
    return np.vstack(P), np.concatenate(W), np.concatenate(C)
class Izgara:
    def __init__(s, X, Y):
        s.X, s.Y = X, Y; key = np.floor(X / HUCRE).astype(np.int64) * 1000003 + np.floor(Y / HUCRE).astype(np.int64); s.o = np.argsort(key, kind="stable"); s.uk, s.st, s.ct = np.unique(key[s.o], return_index=True, return_counts=True)
    def yakin(s, qx, qy):
        best = np.full(len(qx), np.inf); bi = np.full(len(qx), -1); cx = np.floor(qx / HUCRE).astype(np.int64); cy = np.floor(qy / HUCRE).astype(np.int64)
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                q = (cx + dx) * 1000003 + (cy + dy); i = np.clip(np.searchsorted(s.uk, q), 0, len(s.uk) - 1); h = np.where(s.uk[i] == q)[0]
                if not len(h): continue
                st, ct = s.st[i[h]], s.ct[i[h]]
                for m in range(int(ct.max())):
                    ok = m < ct; hh = h[ok]; idx = s.o[st[ok] + m]; d = np.hypot(s.X[idx] - qx[hh], s.Y[idx] - qy[hh]); b = d < best[hh]; best[hh[b]] = d[b]; bi[hh[b]] = idx[b]
        return best, bi
def main():
    U = evren(); pol = pd.concat([pd.read_parquet(os.path.join(AT, f), columns=["koy_id", "polyline", "route_distance_m"]) for f in ["access_control_stratumA.parquet", "access_treatment_relaxed.parquet"]]); pol["koy_id"] = pol.koy_id.astype(str); pol = pol.dropna(subset=["polyline"]).drop_duplicates("koy_id").set_index("koy_id")
    rows = []; tani = []
    for il, oku in OKU.items():
        V = U[(U.il == il) & ~U.koy_id.str.startswith("EK_") & U.koy_id.isin(pol.index)].reset_index(drop=True); lat0 = V.lat.mean(); kx = math.cos(math.radians(lat0)) * 111.32; ky = 110.574
        SX, SY, SP = [], [], []
        for sg in oku():
            if sg["paved"] is None or sg["ici"]: continue
            P, L = noktala(sg["paths"])
            if not len(P) or not (0 < L <= 50): continue
            for pa in sg["paths"]:
                a = np.asarray(pa, float)[:, :2]; a = np.column_stack([a[:, 0] * kx, a[:, 1] * ky]); Q, _, _ = yogunlastir(a, 0.025)
                if len(Q): SX.append(Q[:, 0]); SY.append(Q[:, 1]); SP.append(np.full(len(Q), float(sg["paved"])))
        SX, SY, SP = np.concatenate(SX), np.concatenate(SY), np.concatenate(SP); G = Izgara(SX, SY)
        QX, QY, QW, QC, QV = [], [], [], [], []; bas = []
        for vi, r in enumerate(V.itertuples()):
            ll = np.array(coz(pol.polyline[r.koy_id]), float); a = np.column_stack([ll[:, 1] * kx, ll[:, 0] * ky]); d0 = math.hypot(a[0, 0] - r.lon * kx, a[0, 1] - r.lat * ky); d1 = math.hypot(a[-1, 0] - r.lon * kx, a[-1, 1] - r.lat * ky)
            if d1 < d0: a = a[::-1]; d0 = d1
            bas.append(d0); Q, W, C = yogunlastir(a, 0.05); QX.append(Q[:, 0]); QY.append(Q[:, 1]); QW.append(W); QC.append(C); QV.append(np.full(len(Q), vi))
        QX, QY, QW, QC, QV = map(np.concatenate, (QX, QY, QW, QC, QV)); D, BI = G.yakin(QX, QY); pav = np.where(BI >= 0, SP[BI.clip(min=0)], np.nan)
        yk = QC <= 2.0; hist = [float((D[yk] <= t).mean()) for t in (0.025, 0.05, 0.075, 0.10, 0.15)]
        print(f"\n=== {il} === köy {len(V)} | envanter noktası {len(SX)} | rota noktası {len(QX)} | rota başlangıcı köy noktasına medyan {np.median(bas)*1000:.0f} m")
        print(f"  köye en yakın 2 km'deki rota noktalarının envantere mesafesi: <=25 m %{100*hist[0]:.0f}, <=50 m %{100*hist[1]:.0f}, <=75 m %{100*hist[2]:.0f}, <=100 m %{100*hist[3]:.0f}, <=150 m %{100*hist[4]:.0f} | tüm rotada <=100 m %{100*(D<=0.10).mean():.0f}")
        R = pd.DataFrame({"koy_id": V.koy_id, "il": il}); R["rota_km"] = np.bincount(QV, QW, len(V))
        for t in TOLS:
            m = D <= t; ek = np.bincount(QV[m], QW[m], len(V)); pk = np.bincount(QV[m], QW[m] * pav[m], len(V)); tg = f"{int(t*1000)}"; R["env_km_" + tg] = ek; R["pct_" + tg] = np.where(ek >= EN_AZ_KM, 100 * pk / np.where(ek > 0, ek, 1), np.nan)
            m5 = m & (QC <= YAKIN_KM); ek5 = np.bincount(QV[m5], QW[m5], len(V)); pk5 = np.bincount(QV[m5], QW[m5] * pav[m5], len(V)); R["env5_km_" + tg] = ek5; R["pct5_" + tg] = np.where(ek5 >= EN_AZ_KM, 100 * pk5 / np.where(ek5 > 0, ek5, 1), np.nan)
            print(f"  tol {tg:>3s} m: ölçüsü olan köy {int(R['pct_'+tg].notna().sum())}/{len(V)} (%{100*R['pct_'+tg].notna().mean():.0f}) | rota km'sinin envanterle çakışan payı ort. %{100*(ek/R.rota_km).mean():.0f} | çakışan km medyan {np.median(ek[ek>=EN_AZ_KM]):.1f} | ortalama asfalt payı %{np.nanmean(R['pct_'+tg]):.0f}")
        rows.append(R)
    O = pd.concat(rows); O.to_csv(os.path.join(REPO, "cikti/tam/koy_asfalt_rota_4il.csv"), index=False, float_format="%.3f"); print(f"\nyazıldı: cikti/tam/koy_asfalt_rota_4il.csv ({len(O)} köy)")
    S = pd.read_csv(os.path.join(REPO, "cikti/tam/koy_asfalt_envanter_4il.csv"), dtype={"koy_id": str}).merge(O, on=["koy_id", "il"])
    print("\n=== ölçüler arası korelasyon (köy düzeyi) ===")
    for il, x in list(S.groupby("il")) + [("DÖRT İL", S)]:
        q = x.dropna(subset=["pct_100", "pct_paved_c"]); q2 = x.dropna(subset=["pct_100", "pct_paved_beyan"]); q3 = x.dropna(subset=["pct_100", "pct_50"]); q4 = x.dropna(subset=["pct_100", "pct5_100"])
        print(f"  {il:9s} rota(100 m) ~ en yakın köy kuralı r={q.pct_100.corr(q.pct_paved_c):.2f} (n={len(q)}) | ~ beyan/kimlik r={q2.pct_100.corr(q2.pct_paved_beyan) if len(q2) > 5 else float('nan'):.2f} (n={len(q2)}) | 50 m ile r={q3.pct_100.corr(q3.pct_50):.3f} | ilk 5 km ile r={q4.pct_100.corr(q4.pct5_100):.2f}")
if __name__ == "__main__":
    main()
