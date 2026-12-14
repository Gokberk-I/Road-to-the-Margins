#!/usr/bin/env python3
"""ll17_osrm_hiz_dilimi_cek.py — OSRM farkı hangi yol niteliğinden geliyor? Rotaları parça hızlarıyla yeniden çeker (2026-11-19)

Neden : ilk çekim annotations=false idi; yalnız toplam süre ve polyline var. OSRM süresi, her parçaya yol sınıfı ve yüzey
        etiketinden atanan hızın deterministik fonksiyonu. Parça hızları alınırsa rotanın kaç km'sinin hangi atanmış hızda
        geçtiği, dolayısıyla Alevi farkının hangi hız diliminden (yol sınıfı / yüzey) geldiği tam hesaplanır.
İstek : /route/v1/driving/{lon,lat;lon,lat}?overview=false&annotations=speed,distance,duration  (yerel sunucu; car.lua)
Çıktı : cikti/ham/osrm_hiz/osrm_hiz.jsonl  — köy başına {koy_id, km, sure_s, hiz_km: {"<km/s tamsayı>": km}, hiz_sn: {...}}
        Kaldığı yerden devam eder (önbellek). Koordinatlar ilk çekimle aynı dosyalardan: koyler_control_stratumA.csv,
        koyler_treatment_relaxed.csv.
Önce  : README_osrm.md Adım 0'daki gibi sunucuyu başlat (docker ... osrm-routed --algorithm mld /data/turkey-latest.osrm).
        İlk çekimle aynı OSM dökümünü kullan; farklıysa bunu not et (süreler ilk çekimle birebir tutmayabilir).
Kullanım: python3 ll17_osrm_hiz_dilimi_cek.py ~/Desktop/alevi-yol [--osrm-base http://localhost:5000] [--limit 20]
"""
import sys, os, json, time, argparse
import pandas as pd, requests

ap = argparse.ArgumentParser(); ap.add_argument("repo"); ap.add_argument("--osrm-base", default="http://localhost:5000"); ap.add_argument("--limit", type=int, default=0); ap.add_argument("--sleep", type=float, default=0.0)
a = ap.parse_args(); REPO = os.path.abspath(os.path.expanduser(a.repo)); AT = os.path.join(REPO, "scripts/outcome/access_time")
OUT = os.path.join(REPO, "cikti/ham/osrm_hiz"); os.makedirs(OUT, exist_ok=True); CF = os.path.join(OUT, "osrm_hiz.jsonl")
V = pd.concat([pd.read_csv(os.path.join(AT, f), dtype={"koy_id": str}) for f in ["koyler_control_stratumA.csv", "koyler_treatment_relaxed.csv"]]).drop_duplicates("koy_id")
V = V.dropna(subset=["koy_lat", "koy_lon", "ilce_center_lat", "ilce_center_lon"])
done = set()
if os.path.exists(CF):
    for l in open(CF):
        try:
            x = json.loads(l)
            if "err" not in x: done.add(x["koy_id"])
        except ValueError: pass
todo = V[~V.koy_id.isin(done)]
if a.limit: todo = todo.head(a.limit)
print(f"köy {len(V)}; önbellekte {len(done)}; çekilecek {len(todo)}", flush=True)

def cek(r):
    url = f"{a.osrm_base.rstrip('/')}/route/v1/driving/{r.koy_lon},{r.koy_lat};{r.ilce_center_lon},{r.ilce_center_lat}"
    for t in range(3):
        try: q = requests.get(url, params={"overview": "false", "annotations": "speed,distance,duration", "steps": "false", "alternatives": "false"}, timeout=30)
        except requests.RequestException as e: time.sleep(1 + t); err = str(e)[:120]; continue
        try: j = q.json()
        except ValueError: time.sleep(1); err = f"PARSE_HTTP{q.status_code}"; continue
        if j.get("code") != "Ok" or not j.get("routes"): return {"koy_id": r.koy_id, "err": j.get("code", "NoCode")}
        rt = j["routes"][0]; km = {}; sn = {}
        for leg in rt["legs"]:
            an = leg["annotation"]
            for v, m, s in zip(an["speed"], an["distance"], an["duration"]):
                k = str(int(round(v * 3.6))); km[k] = km.get(k, 0.0) + m / 1000.0; sn[k] = sn.get(k, 0.0) + s
        return {"koy_id": r.koy_id, "km": round(rt["distance"] / 1000.0, 3), "sure_s": rt["duration"], "parca_sure_s": round(sum(sn.values()), 1),
                "hiz_km": {k: round(x, 4) for k, x in km.items()}, "hiz_sn": {k: round(x, 2) for k, x in sn.items()}}
    return {"koy_id": r.koy_id, "err": err}

n = e = 0
with open(CF, "a") as fh:
    for r in todo.itertuples():
        x = cek(r); fh.write(json.dumps(x, ensure_ascii=False) + "\n"); n += 1; e += "err" in x
        if n % 500 == 0: fh.flush(); print(f"  {n}/{len(todo)} (hata {e})", flush=True)
        if a.sleep: time.sleep(a.sleep)
print(f"bitti: {n} istek, {e} hata -> {CF}")
if n and not a.limit:
    ok = [json.loads(l) for l in open(CF)]; ok = [x for x in ok if "err" not in x]; tot = {}
    for x in ok:
        for k, v in x["hiz_km"].items(): tot[k] = tot.get(k, 0.0) + v
    s = sum(tot.values()); print("atanmış hıza göre toplam km payı (ilk 12):", {k: f"%{100*v/s:.1f}" for k, v in sorted(tot.items(), key=lambda kv: -kv[1])[:12]})
