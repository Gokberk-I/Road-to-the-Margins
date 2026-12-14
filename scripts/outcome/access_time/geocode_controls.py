#!/usr/bin/env python3
"""Full-run kontrol köylerini Nominatim ile geocode et (resumable).

Girdi: treatment_pairs_full.csv (benzersiz kontrol = k_il,k_ilce,ctrl_koy +
ilçe merkez). Çıktı: control_geocoded_full.csv. Resume: geo_status OK olanlar
atlanır. Nominatim politika: 1.1 sn/istek, User-Agent zorunlu.
"""
import sys, time, unicodedata
import pandas as pd, requests
from pathlib import Path

def norm(s):
    s=str(s).strip().upper(); tr={"İ":"I","I":"I","Ş":"S","Ğ":"G","Ü":"U","Ö":"O","Ç":"C"}
    s="".join(tr.get(c,c) for c in s); return "".join(c for c in unicodedata.normalize("NFKD",s) if not unicodedata.combining(c))

HDR={"User-Agent":"alevi-yol-research/1.0 (academic)"}
OUT=Path("control_geocoded_full.csv")

def main():
    P=pd.read_csv("treatment_pairs_full.csv")
    u=P[["k_il","k_ilce","ctrl_koy","ilce_center_lat","ilce_center_lon"]].drop_duplicates(["k_il","k_ilce","ctrl_koy"]).reset_index(drop=True)
    # display (Türkçe) il/ilçe adları
    dd=pd.read_csv("../../../cikti/tam/alevi_district_distance.csv",usecols=["il","ilce"])
    dd["k_il"]=dd.il.map(norm); dd["k_ilce"]=dd.ilce.map(norm)
    disp={(r.k_il,r.k_ilce):(r.il,r.ilce) for r in dd.drop_duplicates(["k_il","k_ilce"]).itertuples()}

    done=set(); rows=[]
    if OUT.exists():
        prev=pd.read_csv(OUT)
        rows=prev.to_dict("records")
        done={(r["k_il"],r["k_ilce"],r["ctrl_koy"]) for r in rows if r.get("geo_status")=="OK"}
        rows=[r for r in rows if (r["k_il"],r["k_ilce"],r["ctrl_koy"]) in done]
        print(f"Resume: {len(done)} kontrol geocoded.")
    total=len(u); new=0
    for i,r in enumerate(u.itertuples(index=False),1):
        key=(r.k_il,r.k_ilce,r.ctrl_koy)
        if key in done: continue
        il_d,ilce_d=disp.get((r.k_il,r.k_ilce),(r.k_il,r.k_ilce))
        q=f"{r.ctrl_koy}, {ilce_d}, {il_d}, Türkiye"
        lat=lon=None; st="NO_RESULT"; cls=None
        try:
            j=requests.get("https://nominatim.openstreetmap.org/search",
                params={"q":q,"format":"json","limit":1,"countrycodes":"tr"},headers=HDR,timeout=20).json()
            if j: lat,lon,st,cls=float(j[0]["lat"]),float(j[0]["lon"]),"OK",j[0].get("class")
        except Exception as e: st=f"ERR:{type(e).__name__}"
        rows.append({"k_il":r.k_il,"k_ilce":r.k_ilce,"ctrl_koy":r.ctrl_koy,
            "ctrl_koy_id":f"CT_{r.k_il}_{r.k_ilce}_{r.ctrl_koy}",
            "koy_lat":lat,"koy_lon":lon,"nm_class":cls,"geo_status":st,
            "ilce_center_lat":r.ilce_center_lat,"ilce_center_lon":r.ilce_center_lon})
        new+=1
        if new%50==0:
            pd.DataFrame(rows).to_csv(OUT,index=False); print(f"[{i}/{total}] checkpoint",flush=True)
        time.sleep(1.1)
    pd.DataFrame(rows).to_csv(OUT,index=False)
    G=pd.DataFrame(rows)
    print(f"Tamam: {len(G)} | OK {(G.geo_status=='OK').sum()} | NO_RESULT {(G.geo_status=='NO_RESULT').sum()}")
    return 0

if __name__=="__main__": raise SystemExit(main())
