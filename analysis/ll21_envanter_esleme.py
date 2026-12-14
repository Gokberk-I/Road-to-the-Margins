#!/usr/bin/env python3
"""ll21_envanter_esleme.py — dört il özel idaresi yol envanterini köylere TEK KURALLA bağlar (2026-11-19)

Neden: makaledeki asfalt ölçüsü illere göre farklı kurulmuştu. Tokat adla eşlenmişti ve köy içi yolları içeriyordu; Sivas ve
Erzincan mekânsal eşlemede panel kontrollerinin bir kısmı köy evreninde yoktu (31_OKU.md); Amasya orta noktayla eşlenmişti ve
çıktısı 2011 oyu eşleşen köylerle sınırlıydı. Sonuç: envanter kapsamı iki grupta farklıydı (ll19, ll19b, ll20).

Kural (dört ilde aynı, Alevi bilgisi kullanılmaz):
  1. Yalnız bağlantı yolları. Tokat KOYDESYOLTIP=6 ve Amasya yoltip="Köy içi yol" hariç; Sivas katmanı zaten yalnız
     "Köy Bağlantı Yolu"; Erzincan L2 katmanında yol tipi alanı yok (hepsi alınır).
  2. Uzunluk geometriden. 50 km'den uzun ya da yüzey kodu boş/tanımsız segment atılır.
  3. Segment 100 m aralıkla noktalanır; ildeki her köyün segmente en kısa mesafesi hesaplanır; segment en yakın köye yazılır,
     bu mesafe 2.5 km'yi aşarsa atanmaz. Köy evreni: ildeki bütün köyler (Kenanoğlu listesinin coğrafi kodlu köyleri + iki
     kontrol dosyası), analiz örnekleminden çıkarılanlar dahil.
  4. Köy asfalt payı = köye yazılan kaplamalı km / köye yazılan km x 100. Kaplamalı = bitümlü ailesi + parke + beton.
Karşılaştırma ölçüleri: envanterin kendi köy beyanı (Tokat KOYADI, Amasya koyadi dolu olanlar), Erzincan köy kimlikli katman
(24b; farklı katman), köy içi yollar dahil sürüm (Tokat, Amasya).
Çıktı: cikti/tam/koy_asfalt_envanter_4il.csv — koy_id, il, n_seg, km_c, pct_paved_c, km_a, pct_paved_a, pct_paved_beyan.
        Alevi işareti ve koordinat içermez.
Kullanım: PYTHONPATH=/tmp/pylib python3 ll21_envanter_esleme.py <repo kökü> > A/ll21_envanter_esleme.txt
"""
import sys, os, json, math, re, unicodedata
import numpy as np, pandas as pd
REPO = os.path.abspath(sys.argv[1]); AT = os.path.join(REPO, "scripts/outcome/access_time"); J = lambda *a: os.path.join(REPO, *a)
ESIK_KM, MAKS_KM, ADIM_KM = 2.5, 50.0, 0.1
TR = str.maketrans({"İ": "I", "ı": "I", "i": "I", "Ş": "S", "ş": "S", "Ğ": "G", "ğ": "G", "Ü": "U", "ü": "U", "Ö": "O", "ö": "O", "Ç": "C", "ç": "C", "Â": "A", "â": "A", "Î": "I", "î": "I", "Û": "U", "û": "U"})
def nz(s):
    if s is None or (isinstance(s, float) and s != s): return ""
    s = unicodedata.normalize("NFKD", str(s).translate(TR).upper()); s = "".join(ch for ch in s if not unicodedata.combining(ch)); return re.sub(r"[^A-Z0-9]", "", s)
def nzk(s):  # köy adı: sondaki KOYU / KOY eki atılır
    s = nz(s); return re.sub(r"(KOYU|KOY)$", "", s) or s

# ------------------------------------------------------------------ köy evreni
def evren():
    tr = pd.read_csv(os.path.join(AT, "koyler_treatment_relaxed.csv"), dtype={"koy_id": str})[["koy_id", "koy_lat", "koy_lon", "ilce_id"]]
    tv = pd.read_csv(os.path.join(AT, "treatment_villages_relaxed.csv"), dtype=str)[["koy_id", "k_il", "k_ilce", "k_koy"]]
    a = tr.merge(tv, on="koy_id", how="left").rename(columns={"koy_lat": "lat", "koy_lon": "lon", "k_il": "il", "k_ilce": "ilce", "k_koy": "ad"}); a["il"] = a.il.fillna(a.ilce_id.str.split("_").str[0])
    cg = pd.read_csv(os.path.join(AT, "control_geocoded_stratumA.csv"), dtype=str); cg = cg[cg.keep != "0"]
    cr = pd.read_csv(os.path.join(AT, "control_reuse_coords_stratumA.csv"), dtype=str)
    c = pd.concat([cg, cr]).rename(columns={"ctrl_koy_id": "koy_id", "k_il": "il", "k_ilce": "ilce", "ctrl_koy": "ad", "koy_lat": "lat", "koy_lon": "lon"})
    U = pd.concat([a[["koy_id", "il", "ilce", "ad", "lat", "lon"]], c[["koy_id", "il", "ilce", "ad", "lat", "lon"]]]); U["lat"] = pd.to_numeric(U.lat, errors="coerce"); U["lon"] = pd.to_numeric(U.lon, errors="coerce")
    U = U.dropna(subset=["lat", "lon"]).drop_duplicates("koy_id"); U["il"] = U.il.map(nz)
    ad = pd.read_csv(J("cikti/tam/alevi_district_distance.csv"), usecols=["il", "ilce", "koy_norm", "nm_lat", "nm_lon"]).dropna(subset=["nm_lat", "nm_lon"]); ad["il"] = ad.il.map(nz); ek = []
    for il, g in ad.groupby("il"):
        u = U[U.il == il]
        if len(u) == 0: continue
        for r in g.itertuples():
            dk = np.hypot((u.lon.values - r.nm_lon) * math.cos(math.radians(r.nm_lat)) * 111.32, (u.lat.values - r.nm_lat) * 110.574).min()
            if dk > 0.1: ek.append(dict(koy_id=f"EK_{il}_{len(ek)}", il=il, ilce=r.ilce, ad=r.koy_norm, lat=r.nm_lat, lon=r.nm_lon))
    U = pd.concat([U, pd.DataFrame(ek)], ignore_index=True); U["k"] = U.ilce.map(nz) + "|" + U.ad.map(nzk); U["kn"] = U.ad.map(nzk)
    return U

# ------------------------------------------------------------------ segment okuyucular
def _segs(il):
    s = json.load(open(J("scripts/scope/cbs_surface/data", il, "segments.json"))); return s["segments"] if isinstance(s, dict) else s
def tokat():
    tip = {f["attributes"]["OBJECTID"]: f["attributes"].get("KOYDESYOLTIP") for f in json.load(open(J("cikti/ham/tokat_yol_cbs/tokat_yolkaplama_raw.json")))["features"]}
    PAV, UNP = {1, 3, 4, 7, 8, 9, 10}, {2, 5, 6}
    return [dict(oid=s["objectid"], paved=(s["code"] in PAV) if s["code"] in PAV | UNP else None, ici=tip.get(s["objectid"]) == 6, ilce_b=s.get("ilce"), koy_b=s.get("koy"), paths=s["paths"] or []) for s in _segs("tokat")]
def sivas():
    PAV, UNP = {1, 3, 4, 7, 8, 9}, {2, 5, 6}
    return [dict(oid=s["objectid"], paved=(s["code"] in PAV) if s["code"] in PAV | UNP else None, ici=False, ilce_b=None, koy_b=None, paths=s["paths"] or []) for s in _segs("sivas")]
def erzincan():
    PAV, UNP = {1, 2, 5, 7, 8, 9, 10}, {3, 4, 6}
    return [dict(oid=s["objectid"], paved=(s["code"] in PAV) if s["code"] in PAV | UNP else None, ici=False, ilce_b=s.get("ilce"), koy_b=None, paths=s["paths"] or []) for s in _segs("erzincan")]
def amasya():
    PAV, UNP = {1, 2, 5, 7, 8, 9, 10}, {3, 4, 6}; out = []
    for f in json.load(open(J("cikti/ham/amasya_yol_cbs/amasya_yolkaplama_raw.json")))["features"]:
        a = f["attributes"]; c = a.get("kplmtp")
        out.append(dict(oid=a["objectid"], paved=(c in PAV) if c in PAV | UNP else None, ici=a.get("yoltip") == "Köy içi yol", ilce_b=a.get("ilceadi"), koy_b=a.get("koyadi"), paths=(f.get("geometry") or {}).get("paths") or []))
    return out

# ------------------------------------------------------------------ geometri ve atama
def noktala(paths):
    P, L = [], 0.0
    for pa in paths:
        a = np.asarray(pa, float)
        if a.ndim != 2 or len(a) == 0: continue
        a = a[:, :2]
        if len(a) == 1: P.append(a); continue
        c = np.cos(np.radians((a[:-1, 1] + a[1:, 1]) / 2)); s = np.hypot((a[1:, 0] - a[:-1, 0]) * c * 111.32, (a[1:, 1] - a[:-1, 1]) * 110.574); L += float(s.sum())
        for i in range(len(a) - 1):
            n = max(1, int(math.ceil(s[i] / ADIM_KM))); t = np.linspace(0, 1, n, endpoint=False)[:, None]; P.append(a[i] + t * (a[i + 1] - a[i]))
        P.append(a[-1:])
    return (np.vstack(P) if P else np.zeros((0, 2))), L
def ata(S, V):
    vlat, vlon = V.lat.values, V.lon.values; rows = []
    for s in S:
        P, L = noktala(s["paths"]); j, dm = -1, np.nan
        if len(P) and 0 < L <= MAKS_KM and s["paved"] is not None:
            c = math.cos(math.radians(P[:, 1].mean())); dv = np.hypot((P[:, 0][:, None] - vlon[None, :]) * c * 111.32, (P[:, 1][:, None] - vlat[None, :]) * 110.574).min(0); j = int(dv.argmin()); dm = float(dv[j])
        rows.append(dict(oid=s["oid"], paved=s["paved"], ici=bool(s["ici"]), ilce_b=s["ilce_b"], koy_b=s["koy_b"], L=L, j=j, dm=dm))
    T = pd.DataFrame(rows); T["koy_id"] = np.where((T.j >= 0) & (T.dm <= ESIK_KM), V.koy_id.values[T.j.clip(lower=0)], None); return T
def koyluk(T, kol="koy_id"):
    T = T[T[kol].notna() & T.paved.notna()]
    if len(T) == 0: return pd.DataFrame(columns=["km", "pct", "n"])
    g = T.assign(kp=T.L * T.paved.astype(float)).groupby(kol); return pd.DataFrame({"km": g.L.sum(), "pct": 100 * g.kp.sum() / g.L.sum(), "n": g.size()})

def main():
    U = evren(); print(f"köy evreni: {len(U)} köy (koy_id'li {int((~U.koy_id.str.startswith('EK_')).sum())}, yalnız listeden eklenen {int(U.koy_id.str.startswith('EK_').sum())})")
    out = []
    for il, oku in [("TOKAT", tokat), ("SIVAS", sivas), ("ERZINCAN", erzincan), ("AMASYA", amasya)]:
        V = U[U.il == il].reset_index(drop=True); S = oku(); T = ata(S, V); ok = T[(T.L > 0) & (T.L <= MAKS_KM) & T.paved.notna()]
        print(f"\n=== {il} === evren {len(V)} köy | segment {len(S)}: geometrisiz/uzunluksuz {int((T.L <= 0).sum())}, >50 km {int((T.L > MAKS_KM).sum())}, yüzey kodu yok {int(T.paved.isna().sum())} | kullanılan {len(ok)} ({ok.L.sum():.0f} km; köy içi {int(ok.ici.sum())} segment, {ok[ok.ici].L.sum():.0f} km)")
        b = ok[~ok.ici]; print(f"  bağlantı yolu: {len(b)} segment, {b.L.sum():.0f} km, kaplamalı km payı %{100*(b.L*b.paved.astype(float)).sum()/b.L.sum():.0f} | <=2.5 km içinde atanan: segment %{100*b.koy_id.notna().mean():.1f}, km %{100*b[b.koy_id.notna()].L.sum()/b.L.sum():.1f} | en yakın köye mesafe medyan {b.dm.median():.2f} km, %90 {b.dm.quantile(.9):.2f} km")
        C = koyluk(b); A = koyluk(ok); R = V[["koy_id"]].merge(C.rename(columns={"km": "km_c", "pct": "pct_paved_c", "n": "n_seg"}), left_on="koy_id", right_index=True, how="left").merge(A[["km", "pct"]].rename(columns={"km": "km_a", "pct": "pct_paved_a"}), left_on="koy_id", right_index=True, how="left"); R["il"] = il; R["pct_paved_beyan"] = np.nan
        pk = V[~V.koy_id.str.startswith("EK_")]; print(f"  koy_id'li {len(pk)} köyden bağlantı yolu ölçüsü olan: {int(R[R.koy_id.isin(pk.koy_id)].pct_paved_c.notna().sum())} (%{100*R[R.koy_id.isin(pk.koy_id)].pct_paved_c.notna().mean():.0f})")
        if il in ("TOKAT", "AMASYA"):   # envanterin kendi köy beyanı
            bb = b.copy(); bb["kn"] = bb.koy_b.map(nzk); bb["k"] = bb.ilce_b.map(nz) + "|" + bb.kn
            tam = V.drop_duplicates("k", keep=False).set_index("k").koy_id; tek = V.drop_duplicates("kn", keep=False).set_index("kn").koy_id
            bb["beyan"] = bb.k.map(tam); bos = bb.beyan.isna() & (bb.ilce_b.map(nz) == ""); bb.loc[bos, "beyan"] = bb.loc[bos, "kn"].map(tek)
            x = bb[bb.beyan.notna()]; print(f"  köy beyanı: adı dolu segment %{100*(bb.kn != '').mean():.0f}; evrendeki bir köye bağlanan {len(x)} segment ({x.L.sum():.0f} km, bağlantı km'sinin %{100*x.L.sum()/bb.L.sum():.0f}'i)")
            if len(x):
                ay = (x.koy_id == x.beyan); print(f"  mekânsal kural = beyan edilen köy: segment %{100*ay.mean():.0f}, km %{100*x[ay].L.sum()/x.L.sum():.0f} | mekânsal atanmamış: km %{100*x[x.koy_id.isna()].L.sum()/x.L.sum():.0f} | başka köye: km %{100*x[x.koy_id.notna() & ~ay].L.sum()/x.L.sum():.0f}")
                B = koyluk(bb, "beyan"); R["pct_paved_beyan"] = R.koy_id.map(B.pct); q = R.dropna(subset=["pct_paved_c", "pct_paved_beyan"]); print(f"  köy düzeyi: beyanla ölçüsü olan {int(R.pct_paved_beyan.notna().sum())} köy | iki ölçüsü de olan {len(q)} köyde r={q.pct_paved_c.corr(q.pct_paved_beyan):.2f}, ort. mutlak fark {np.abs(q.pct_paved_c - q.pct_paved_beyan).mean():.1f} puan")
            q = R.dropna(subset=["pct_paved_c", "pct_paved_a"]); print(f"  köy içi dahil sürümle: r={q.pct_paved_c.corr(q.pct_paved_a):.2f} ({len(q)} köy)")
        if il == "ERZINCAN":
            E = pd.read_csv(J("cikti/ham/erzincan_ylkplm/erzincan_koyid_surface.csv"), dtype={"koy_id": str}).set_index("koy_id"); R["pct_paved_beyan"] = R.koy_id.map(E.pct_paved_k); q = R.dropna(subset=["pct_paved_c", "pct_paved_beyan"]); print(f"  köy kimlikli katman (24b, farklı katman): ölçüsü olan {int(R.pct_paved_beyan.notna().sum())} köy | ortak {len(q)} köyde r={q.pct_paved_c.corr(q.pct_paved_beyan):.2f}, ort. mutlak fark {np.abs(q.pct_paved_c - q.pct_paved_beyan).mean():.1f} puan")
        if il == "SIVAS":
            F = pd.read_csv(J("cikti/ham/sivas_yol_cbs/sivas_village_surface_fullctrl.csv")); F["tag"] = F.koy.str.split(r"\|\|").str[1]; V2 = V.assign(tag=V.lat.map(lambda x: f"{x:.5f}") + "," + V.lon.map(lambda x: f"{x:.5f}")); m = pd.concat([V2[["koy_id", "tag"]].merge(F[["tag", "pct_paved"]], on="tag")[["koy_id", "pct_paved"]], F.rename(columns={"tag": "koy_id"})[["koy_id", "pct_paved"]]]).drop_duplicates("koy_id").set_index("koy_id").pct_paved
            q = R.assign(e=R.koy_id.map(m)).dropna(subset=["pct_paved_c", "e"]); print(f"  31a (tam kontrol, köşe kuralı, alan uzunluğu) ile: ortak {len(q)} köyde r={q.pct_paved_c.corr(q.e):.3f}, ort. mutlak fark {np.abs(q.pct_paved_c - q.e).mean():.1f} puan")
        out.append(R[~R.koy_id.str.startswith("EK_")])
    O = pd.concat(out)[["koy_id", "il", "n_seg", "km_c", "pct_paved_c", "km_a", "pct_paved_a", "pct_paved_beyan"]]; O.to_csv(J("cikti/tam/koy_asfalt_envanter_4il.csv"), index=False, float_format="%.3f")
    print(f"\nyazıldı: cikti/tam/koy_asfalt_envanter_4il.csv ({len(O)} köy; bağlantı yolu ölçüsü olan {int(O.pct_paved_c.notna().sum())})")

if __name__ == "__main__":
    main()
