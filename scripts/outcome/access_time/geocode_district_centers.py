#!/usr/bin/env python3
"""Eksik ilçe merkezlerini Nominatim ile geocode et (center_coverage darboğazı).

Girdi: missing_centers.csv (k_il,k_ilce,il,ilce,n_koy). Çıktı:
ilce_merkezleri_genis.csv = orijinal 582 (beldeciler) + yeni geocode'lar.
MERKEZ ilçe → il merkezi (eyalet başkenti) sorgusu. Resume destekli.
"""
import os, time, unicodedata
import pandas as pd, requests
from pathlib import Path

def norm(s):
    if pd.isna(s): return ""
    s=str(s).strip().upper(); tr={"İ":"I","I":"I","Ş":"S","Ğ":"G","Ü":"U","Ö":"O","Ç":"C"}
    s="".join(tr.get(c,c) for c in s); return "".join(c for c in unicodedata.normalize("NFKD",s) if not unicodedata.combining(c))

HDR={"User-Agent":"alevi-yol-research/1.0 (academic)"}
OUT=Path("district_centers_geocoded.csv")

def geocode(q):
    try:
        j=requests.get("https://nominatim.openstreetmap.org/search",
            params={"q":q,"format":"json","limit":1,"countrycodes":"tr"},headers=HDR,timeout=20).json()
        if j: return float(j[0]["lat"]),float(j[0]["lon"]),j[0].get("class"),"OK"
    except Exception as e: return None,None,None,f"ERR:{type(e).__name__}"
    return None,None,None,"NO_RESULT"

def main():
    M=pd.read_csv("missing_centers.csv")
    done=set(); rows=[]
    if OUT.exists():
        prev=pd.read_csv(OUT); rows=prev.to_dict("records")
        done={(r["k_il"],r["k_ilce"]) for r in rows if r.get("status")=="OK"}
        rows=[r for r in rows if (r["k_il"],r["k_ilce"]) in done]
        print(f"Resume: {len(done)} merkez geocoded.")
    total=len(M); new=0
    for i,r in enumerate(M.itertuples(index=False),1):
        if (r.k_il,r.k_ilce) in done: continue
        # MERKEZ ilçe → il merkezi; değilse ilçe adı
        if r.k_ilce=="MERKEZ":
            q=f"{r.il}, Türkiye"
        else:
            q=f"{r.ilce}, {r.il}, Türkiye"
        lat,lon,cls,st=geocode(q)
        rows.append({"k_il":r.k_il,"k_ilce":r.k_ilce,"IL":r.il,"ILCE":r.ilce,
                     "ilce_lat":lat,"ilce_lon":lon,"nm_class":cls,"status":st,"n_koy":r.n_koy})
        print(f"[{i}/{total}] {r.il}/{r.ilce}: {st} {cls or ''}",flush=True)
        new+=1
        if new%30==0: pd.DataFrame(rows).to_csv(OUT,index=False)
        time.sleep(1.1)
    G=pd.DataFrame(rows); G.to_csv(OUT,index=False)
    ok=(G.status=="OK").sum()
    print(f"\nGeocode: {len(G)} | OK {ok} | başarısız {len(G)-ok}")

    # Genişletilmiş ilce_merkezleri (orijinal + yeni)
    orig=pd.read_csv(os.environ.get("ILCE_MERKEZLERI_CSV", "data/ilce_merkezleri.csv"))
    orig["k_il"]=orig.IL.map(norm); orig["k_ilce"]=orig.ILCE.map(norm); orig["source"]="beldeciler"
    new_ok=G[G.status=="OK"][["k_il","k_ilce","IL","ILCE","ilce_lat","ilce_lon"]].copy()
    new_ok["source"]="nominatim_2026-05-25"
    comb=pd.concat([orig[["k_il","k_ilce","IL","ILCE","ilce_lat","ilce_lon","source"]],new_ok],ignore_index=True)
    comb=comb.drop_duplicates(["k_il","k_ilce"])
    comb.to_csv("ilce_merkezleri_genis.csv",index=False)
    print(f"ilce_merkezleri_genis.csv: {len(comb)} ilçe (orijinal {len(orig)} + yeni {len(new_ok)})")
    return 0

if __name__=="__main__": raise SystemExit(main())
